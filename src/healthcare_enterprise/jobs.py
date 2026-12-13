"""Durable domain event outbox, idempotent consumer, bounded retries, DLQ, and async jobs (F15)."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from typing import Any

from healthcare_enterprise.errors import NotFoundError
from healthcare_enterprise.identity import Actor, enforce_tenant_match
from healthcare_enterprise.store import PlatformStore

# Standard Kafka domain topics (opaque references only — never clinical text)
DOMAIN_TOPICS = (
    "healthcare.events.ingested",
    "ai.embeddings.requested",
    "ai.evaluation.completed",
    "ai.models.registered",
    "ai.safety.flagged",
    "ai.review.requested",
    "ai.audit.events",
    "ai.dead-letter",
)


class EventAndJobProcessor:
    """Transactional outbox + async job runner (local Celery/Kafka parity)."""

    def __init__(self, store: PlatformStore, max_retries: int = 3) -> None:
        self.store = store
        self.max_retries = max_retries

    def submit_job(
        self,
        *,
        actor: Actor,
        job_type: str,
        input_ref: str,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Submit a tenant-scoped async job with opaque input reference."""
        job_id = f"job-{uuid.uuid4().hex[:12]}"
        self.store.save_job(
            job_id=job_id,
            tenant_id=actor.tenant_id,
            actor_id=actor.user_id,
            job_type=job_type,
            status="queued",
            input_ref=input_ref,
            idempotency_key=idempotency_key,
            attempts=0,
        )
        self.store.enqueue_outbox_event(
            event_id=f"evt-job-{uuid.uuid4().hex[:12]}",
            topic="ai.embeddings.requested" if job_type == "embed" else "ai.audit.events",
            tenant_id=actor.tenant_id,
            event_key=job_id,
            payload={"job_id": job_id, "job_type": job_type, "input_ref": input_ref},
        )
        job = self.store.get_job(job_id)
        assert job is not None
        return job

    def get_scoped_job(self, *, actor: Actor, job_id: str) -> dict[str, Any]:
        job = self.store.get_job(job_id)
        if job is None:
            raise NotFoundError("job_not_found", "job not found")
        enforce_tenant_match(actor, job["tenant_id"])
        return job

    def execute_job(self, job_id: str, worker_fn: Callable[[dict[str, Any]], dict[str, Any]]) -> dict[str, Any]:
        """Execute a queued job with bounded retry accounting."""
        job = self.store.get_job(job_id)
        if job is None:
            raise NotFoundError("job_not_found", "job not found")
        attempts = int(job["attempts"]) + 1
        try:
            result = worker_fn(job)
            self.store.save_job(
                job_id=job_id,
                tenant_id=job["tenant_id"],
                actor_id=job["actor_id"],
                job_type=job["job_type"],
                status="completed",
                input_ref=job["input_ref"],
                idempotency_key=job["idempotency_key"],
                result=result,
                attempts=attempts,
            )
        except Exception as exc:
            status = "dead_letter" if attempts >= self.max_retries else "failed"
            self.store.save_job(
                job_id=job_id,
                tenant_id=job["tenant_id"],
                actor_id=job["actor_id"],
                job_type=job["job_type"],
                status=status,
                input_ref=job["input_ref"],
                idempotency_key=job["idempotency_key"],
                error_code=type(exc).__name__,
                attempts=attempts,
            )
        updated = self.store.get_job(job_id)
        assert updated is not None
        return updated

    def consume_outbox(
        self,
        *,
        consumer_group: str,
        handler: Callable[[dict[str, Any]], None],
        topic: str | None = None,
    ) -> dict[str, int]:
        """Drain pending outbox events with idempotency, bounded retries, and DLQ routing."""
        pending = self.store.fetch_pending_events(topic=topic)
        processed = 0
        duplicates = 0
        dead_lettered = 0
        failed = 0

        for evt in pending:
            try:
                handler(evt)
                if self.store.mark_event_processed(consumer_group, evt["event_id"]):
                    processed += 1
                else:
                    duplicates += 1
            except Exception as exc:
                moved_dlq = self.store.record_event_failure(
                    evt["event_id"], self.max_retries, str(exc)[:120]
                )
                if moved_dlq:
                    dead_lettered += 1
                else:
                    failed += 1

        return {
            "processed": processed,
            "duplicates": duplicates,
            "failed": failed,
            "dead_lettered": dead_lettered,
        }
