"""Real Kafka producer/consumer, Celery+Redis async worker, and Redis distributed quotas (Phase 2 & Phase 7)."""

from __future__ import annotations

import json
import time
from typing import Any

from healthcare_enterprise.errors import QuotaExceededError


class KafkaEventBridge:
    """Actual Kafka producer/consumer bridge using aiokafka; fails explicitly if unavailable."""

    def __init__(self, bootstrap_servers: str) -> None:
        if not bootstrap_servers:
            raise ValueError("bootstrap_servers is required for KafkaEventBridge")
        self.bootstrap_servers = bootstrap_servers

    async def publish(self, topic: str, key: str, payload: dict[str, Any]) -> None:
        try:
            from aiokafka import AIOKafkaProducer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("KafkaEventBridge requires 'aiokafka'. Install with: pip install -e '.[mlops]'") from exc

        producer = AIOKafkaProducer(bootstrap_servers=self.bootstrap_servers)
        await producer.start()
        try:
            await producer.send_and_wait(
                topic,
                key=key.encode("utf-8"),
                value=json.dumps(payload, sort_keys=True).encode("utf-8"),
            )
        finally:
            await producer.stop()

    async def consume_batch(self, topic: str, group_id: str, max_records: int = 10, timeout_ms: int = 2000) -> list[dict[str, Any]]:
        try:
            from aiokafka import AIOKafkaConsumer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("KafkaEventBridge requires 'aiokafka'. Install with: pip install -e '.[mlops]'") from exc

        consumer = AIOKafkaConsumer(
            topic,
            bootstrap_servers=self.bootstrap_servers,
            group_id=group_id,
            auto_offset_reset="earliest",
            enable_auto_commit=False,
        )
        await consumer.start()
        try:
            batch = await consumer.getmany(timeout_ms=timeout_ms, max_records=max_records)
            records: list[dict[str, Any]] = []
            for msgs in batch.values():
                for msg in msgs:
                    records.append(json.loads(msg.value.decode("utf-8")))
            await consumer.commit()
            return records
        finally:
            await consumer.stop()


class RedisQuotaLimiter:
    """Redis-backed distributed sliding-window tenant quota limiter (Phase 7: item 59)."""

    def __init__(self, redis_url: str, limit_per_minute: int = 120) -> None:
        try:
            import redis  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("RedisQuotaLimiter requires 'redis'. Install with: pip install -e '.[mlops]'") from exc

        self.limit_per_minute = limit_per_minute
        self._client = redis.from_url(redis_url, decode_responses=True)
        self._client.ping()

    def check(self, tenant_id: str) -> None:
        now = time.time()
        window_start = now - 60.0
        key = f"healthcare:quota:{tenant_id}"
        pipe = self._client.pipeline()
        pipe.zremrangebyscore(key, 0, window_start)
        pipe.zcard(key)
        pipe.zadd(key, {f"{now:.6f}": now})
        pipe.expire(key, 65)
        _, current_count, _, _ = pipe.execute()
        if int(current_count) >= self.limit_per_minute:
            raise QuotaExceededError("distributed tenant rate limit exceeded")


def create_celery_app(broker_url: str = "redis://localhost:6379/0", result_backend: str = "redis://localhost:6379/1") -> Any:
    """Create a Celery application backed by Redis for asynchronous jobs (Phase 2: item 18)."""
    try:
        from celery import Celery  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("Celery worker requires 'celery' and 'redis'. Install with: pip install -e '.[mlops]'") from exc

    app = Celery("healthcare_enterprise", broker=broker_url, backend=result_backend)
    app.conf.update(
        task_serializer="json",
        result_serializer="json",
        accept_content=["json"],
        task_acks_late=True,
        worker_prefetch_multiplier=1,
    )

    @app.task(name="healthcare.jobs.execute_outbox", bind=True, max_retries=3)
    def execute_outbox_task(self: Any, database_url: str, topic: str | None = None) -> dict[str, int]:
        from healthcare_enterprise.jobs import EventAndJobProcessor
        from healthcare_enterprise.store import PlatformStore

        store = PlatformStore(database_url)
        try:
            proc = EventAndJobProcessor(store)
            return proc.consume_outbox(consumer_group="celery-worker", handler=lambda evt: None, topic=topic)
        finally:
            store.close()

    return app
