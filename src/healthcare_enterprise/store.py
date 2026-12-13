"""Thread-safe SQLite persistence layer with atomic transactions, tenant-aware model registry, and strict backend boundaries.

Silent PostgreSQL-to-SQLite fallback is prohibited: PostgreSQL URLs must use PostgresPlatformStore.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from healthcare_enterprise.errors import ConflictError

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS fhir_resources (
    resource_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    resource_type TEXT NOT NULL,
    patient_id TEXT,
    consent_status TEXT NOT NULL DEFAULT 'provided',
    data_use TEXT NOT NULL DEFAULT 'treatment',
    dedup_hash TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    provenance_json TEXT NOT NULL DEFAULT '{}',
    retention_days INTEGER NOT NULL DEFAULT 365,
    deleted_at REAL,
    created_at REAL NOT NULL,
    PRIMARY KEY (tenant_id, resource_id)
);
CREATE INDEX IF NOT EXISTS ix_fhir_tenant_type ON fhir_resources(tenant_id, resource_type);
CREATE INDEX IF NOT EXISTS ix_fhir_dedup ON fhir_resources(tenant_id, dedup_hash);

CREATE TABLE IF NOT EXISTS fhir_quarantine (
    quarantine_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    bundle_id TEXT NOT NULL,
    errors_json TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    replayed INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS rag_chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    doc_version TEXT NOT NULL DEFAULT 'v1',
    tenant_id TEXT NOT NULL,
    patient_id TEXT,
    resource_type TEXT NOT NULL DEFAULT 'DocumentReference',
    consent_status TEXT NOT NULL DEFAULT 'provided',
    acl_roles_json TEXT NOT NULL DEFAULT '["clinician","researcher","developer","admin"]',
    chunk_index INTEGER NOT NULL DEFAULT 0,
    text TEXT NOT NULL,
    embedding_json TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    deleted_at REAL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_rag_chunks_tenant ON rag_chunks(tenant_id, doc_id);

CREATE TABLE IF NOT EXISTS audit_log (
    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
    correlation_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    actor_id TEXT NOT NULL,
    actor_role TEXT NOT NULL,
    action TEXT NOT NULL,
    subject TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    phi_detected INTEGER NOT NULL DEFAULT 0,
    pii_detected INTEGER NOT NULL DEFAULT 0,
    detail_json TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_audit_tenant_action ON audit_log(tenant_id, action);

CREATE TABLE IF NOT EXISTS traces (
    trace_id TEXT PRIMARY KEY,
    correlation_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    status_code INTEGER NOT NULL,
    latency_ms REAL NOT NULL,
    spans_json TEXT NOT NULL,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS human_reviews (
    review_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    correlation_id TEXT NOT NULL,
    status TEXT NOT NULL,
    reason TEXT NOT NULL,
    risk_level TEXT NOT NULL,
    model_version TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    assigned_to TEXT,
    reviewer_id TEXT,
    decision_notes TEXT,
    sanitized_summary TEXT NOT NULL,
    citations_json TEXT NOT NULL DEFAULT '[]',
    expires_at REAL NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_reviews_tenant_status ON human_reviews(tenant_id, status);

CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    actor_id TEXT NOT NULL,
    job_type TEXT NOT NULL,
    status TEXT NOT NULL,
    idempotency_key TEXT,
    input_ref TEXT NOT NULL,
    result_json TEXT,
    error_code TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_jobs_tenant ON jobs(tenant_id, status);

CREATE TABLE IF NOT EXISTS outbox_events (
    event_id TEXT PRIMARY KEY,
    topic TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    event_key TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    attempts INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    processed_at REAL
);
CREATE INDEX IF NOT EXISTS ix_outbox_topic_status ON outbox_events(topic, status);

CREATE TABLE IF NOT EXISTS processed_events (
    consumer_group TEXT NOT NULL,
    event_id TEXT NOT NULL,
    processed_at REAL NOT NULL,
    PRIMARY KEY (consumer_group, event_id)
);

CREATE TABLE IF NOT EXISTS dead_letters (
    dlq_id TEXT PRIMARY KEY,
    original_event_id TEXT NOT NULL,
    topic TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    error_reason TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS evaluation_evidence (
    evaluation_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    model_id TEXT NOT NULL DEFAULT '',
    model_version TEXT NOT NULL DEFAULT '',
    artifact_checksum TEXT NOT NULL DEFAULT '',
    code_commit TEXT NOT NULL DEFAULT '',
    dataset_version TEXT NOT NULL,
    dataset_checksum TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    gate_passed INTEGER NOT NULL,
    evidence_checksum TEXT NOT NULL,
    created_by TEXT NOT NULL,
    expires_at REAL NOT NULL DEFAULT 0,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS model_registry (
    tenant_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    version TEXT NOT NULL,
    model_type TEXT NOT NULL,
    stage TEXT NOT NULL,
    provider TEXT NOT NULL DEFAULT 'local',
    dataset_hash TEXT NOT NULL,
    code_commit TEXT NOT NULL,
    evaluation_id TEXT NOT NULL,
    metrics_json TEXT NOT NULL DEFAULT '{}',
    gate_passed INTEGER NOT NULL DEFAULT 0,
    registered_by TEXT NOT NULL,
    approved_by TEXT,
    artifact_path TEXT NOT NULL DEFAULT '',
    artifact_checksum TEXT NOT NULL DEFAULT '',
    disabled INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    PRIMARY KEY (tenant_id, model_id, version)
);
CREATE INDEX IF NOT EXISTS ix_model_registry_tenant_stage ON model_registry(tenant_id, stage);

CREATE TABLE IF NOT EXISTS prompt_registry (
    prompt_id TEXT NOT NULL,
    version TEXT NOT NULL,
    template TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    approved INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    PRIMARY KEY (prompt_id, version)
);

CREATE TABLE IF NOT EXISTS dataset_lineage (
    dataset_id TEXT NOT NULL,
    version TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    schema_version TEXT NOT NULL,
    checksum TEXT NOT NULL,
    record_count INTEGER NOT NULL,
    consent_metadata_json TEXT NOT NULL,
    parent_versions_json TEXT NOT NULL DEFAULT '[]',
    manifest_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL,
    PRIMARY KEY (dataset_id, version)
);

CREATE TABLE IF NOT EXISTS usage_ledger (
    usage_id INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id TEXT NOT NULL,
    actor_id TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    model_id TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0.0,
    latency_ms REAL NOT NULL DEFAULT 0.0,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_usage_tenant ON usage_ledger(tenant_id, created_at);

CREATE TABLE IF NOT EXISTS idempotency_keys (
    tenant_id TEXT NOT NULL,
    actor_id TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    request_fingerprint TEXT NOT NULL,
    response_json TEXT NOT NULL,
    status_code INTEGER NOT NULL,
    created_at REAL NOT NULL,
    PRIMARY KEY (tenant_id, actor_id, endpoint, idempotency_key)
);

CREATE TABLE IF NOT EXISTS control_plane_flags (
    scope_type TEXT NOT NULL,
    scope_id TEXT NOT NULL,
    disabled INTEGER NOT NULL DEFAULT 0,
    reason TEXT NOT NULL DEFAULT '',
    updated_by TEXT NOT NULL,
    updated_at REAL NOT NULL,
    PRIMARY KEY (scope_type, scope_id)
);
"""


def compute_request_fingerprint(payload: Any) -> str:
    """Compute a deterministic SHA-256 fingerprint of a request payload for idempotency binding."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


class PlatformStore:
    """Thread-safe SQLite store for local CPU core; fails explicitly on non-SQLite URLs."""

    def __init__(self, database_url: str = "sqlite:///:memory:") -> None:
        self.database_url = database_url
        self._lock = threading.RLock()
        self._db_path = self._resolve_sqlite_path(database_url)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(SCHEMA_SQL)

    @staticmethod
    def _resolve_sqlite_path(database_url: str) -> str:
        if database_url.startswith(("postgresql://", "postgres://")):
            raise RuntimeError(
                "Silent PostgreSQL-to-SQLite fallback is disabled. "
                "Use PostgresPlatformStore from healthcare_enterprise.postgres_store for PostgreSQL URLs."
            )
        if database_url in ("sqlite://", "sqlite:///:memory:", ":memory:"):
            return ":memory:"
        if database_url.startswith("sqlite:///"):
            return database_url[len("sqlite:///") :]
        return database_url

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def health_check(self) -> bool:
        try:
            with self._lock:
                cur = self._conn.execute("SELECT 1")
                return cur.fetchone() is not None
        except Exception:
            return False

    # ── FHIR Resources & Quarantine ─────────────────────────────────────────

    def upsert_fhir_resource(
        self,
        *,
        tenant_id: str,
        resource_id: str,
        resource_type: str,
        patient_id: str | None,
        consent_status: str,
        data_use: str,
        dedup_hash: str,
        payload: dict[str, Any],
        provenance: dict[str, Any],
        retention_days: int = 365,
    ) -> bool:
        now = time.time()
        with self._lock:
            existing = self._conn.execute(
                "SELECT resource_id FROM fhir_resources WHERE tenant_id = ? AND dedup_hash = ? AND deleted_at IS NULL",
                (tenant_id, dedup_hash),
            ).fetchone()
            if existing is not None:
                return False
            self._conn.execute(
                """
                INSERT OR REPLACE INTO fhir_resources
                (resource_id, tenant_id, resource_type, patient_id, consent_status, data_use,
                 dedup_hash, payload_json, provenance_json, retention_days, deleted_at, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
                """,
                (
                    resource_id,
                    tenant_id,
                    resource_type,
                    patient_id,
                    consent_status,
                    data_use,
                    dedup_hash,
                    json.dumps(payload, sort_keys=True),
                    json.dumps(provenance, sort_keys=True),
                    retention_days,
                    now,
                ),
            )
            return True

    def list_fhir_resources(
        self,
        tenant_id: str,
        resource_type: str | None = None,
        include_deleted: bool = False,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM fhir_resources WHERE tenant_id = ?"
        params: list[Any] = [tenant_id]
        if not include_deleted:
            query += " AND deleted_at IS NULL"
        if resource_type:
            query += " AND resource_type = ?"
            params.append(resource_type)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        return [
            {
                "resource_id": row["resource_id"],
                "tenant_id": row["tenant_id"],
                "resource_type": row["resource_type"],
                "patient_id": row["patient_id"],
                "consent_status": row["consent_status"],
                "data_use": row["data_use"],
                "dedup_hash": row["dedup_hash"],
                "payload": json.loads(row["payload_json"]),
                "provenance": json.loads(row["provenance_json"]),
                "retention_days": row["retention_days"],
                "deleted_at": row["deleted_at"],
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def soft_delete_patient_data(self, tenant_id: str, patient_id: str) -> int:
        now = time.time()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cur1 = self._conn.execute(
                    "UPDATE fhir_resources SET deleted_at = ? WHERE tenant_id = ? AND patient_id = ? AND deleted_at IS NULL",
                    (now, tenant_id, patient_id),
                )
                cur2 = self._conn.execute(
                    "UPDATE rag_chunks SET deleted_at = ? WHERE tenant_id = ? AND patient_id = ? AND deleted_at IS NULL",
                    (now, tenant_id, patient_id),
                )
                self._conn.execute("COMMIT")
                return cur1.rowcount + cur2.rowcount
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def quarantine_bundle(
        self,
        *,
        quarantine_id: str,
        tenant_id: str,
        bundle_id: str,
        errors: list[str],
        payload: dict[str, Any],
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO fhir_quarantine
                (quarantine_id, tenant_id, bundle_id, errors_json, payload_json, replayed, created_at)
                VALUES (?, ?, ?, ?, ?, 0, ?)
                """,
                (quarantine_id, tenant_id, bundle_id, json.dumps(errors), json.dumps(payload), time.time()),
            )

    def get_quarantined_bundles(self, tenant_id: str, only_unreplayed: bool = True) -> list[dict[str, Any]]:
        query = "SELECT * FROM fhir_quarantine WHERE tenant_id = ?"
        if only_unreplayed:
            query += " AND replayed = 0"
        with self._lock:
            rows = self._conn.execute(query, (tenant_id,)).fetchall()
        return [
            {
                "quarantine_id": r["quarantine_id"],
                "tenant_id": r["tenant_id"],
                "bundle_id": r["bundle_id"],
                "errors": json.loads(r["errors_json"]),
                "payload": json.loads(r["payload_json"]),
                "replayed": bool(r["replayed"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def mark_quarantine_replayed(self, quarantine_id: str) -> None:
        with self._lock:
            self._conn.execute("UPDATE fhir_quarantine SET replayed = 1 WHERE quarantine_id = ?", (quarantine_id,))

    # ── RAG Chunks ──────────────────────────────────────────────────────────

    def upsert_rag_chunk(
        self,
        *,
        chunk_id: str,
        doc_id: str,
        doc_version: str,
        tenant_id: str,
        patient_id: str | None,
        resource_type: str,
        consent_status: str,
        acl_roles: list[str],
        chunk_index: int,
        text: str,
        embedding: list[float],
        metadata: dict[str, Any],
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO rag_chunks
                (chunk_id, doc_id, doc_version, tenant_id, patient_id, resource_type,
                 consent_status, acl_roles_json, chunk_index, text, embedding_json,
                 metadata_json, deleted_at, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
                """,
                (
                    chunk_id,
                    doc_id,
                    doc_version,
                    tenant_id,
                    patient_id,
                    resource_type,
                    consent_status,
                    json.dumps(acl_roles),
                    chunk_index,
                    text,
                    json.dumps(embedding),
                    json.dumps(metadata),
                    time.time(),
                ),
            )

    def list_rag_chunks(
        self,
        *,
        tenant_id: str,
        actor_role: str | None = None,
        require_consent: bool = True,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM rag_chunks WHERE tenant_id = ? AND deleted_at IS NULL"
        params: list[Any] = [tenant_id]
        if require_consent:
            query += " AND consent_status = 'provided'"
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        chunks: list[dict[str, Any]] = []
        for r in rows:
            roles = json.loads(r["acl_roles_json"])
            if actor_role and actor_role not in roles and "admin" != actor_role:
                continue
            chunks.append(
                {
                    "chunk_id": r["chunk_id"],
                    "doc_id": r["doc_id"],
                    "doc_version": r["doc_version"],
                    "tenant_id": r["tenant_id"],
                    "patient_id": r["patient_id"],
                    "resource_type": r["resource_type"],
                    "consent_status": r["consent_status"],
                    "acl_roles": roles,
                    "chunk_index": r["chunk_index"],
                    "text": r["text"],
                    "embedding": json.loads(r["embedding_json"]),
                    "metadata": json.loads(r["metadata_json"]),
                }
            )
        return chunks

    # ── Audit & Traces ──────────────────────────────────────────────────────

    def add_audit(
        self,
        *,
        correlation_id: str,
        tenant_id: str,
        actor_id: str,
        actor_role: str,
        action: str,
        subject: str,
        policy_version: str,
        detail: dict[str, Any],
        phi_detected: bool = False,
        pii_detected: bool = False,
    ) -> int:
        from healthcare_enterprise.privacy import redact_value

        sanitized_detail = redact_value(detail)
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO audit_log
                (correlation_id, tenant_id, actor_id, actor_role, action, subject,
                 policy_version, phi_detected, pii_detected, detail_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    correlation_id,
                    tenant_id,
                    actor_id,
                    actor_role,
                    action,
                    subject,
                    policy_version,
                    int(phi_detected),
                    int(pii_detected),
                    json.dumps(sanitized_detail, sort_keys=True),
                    time.time(),
                ),
            )
            return int(cur.lastrowid or 0)

    def list_audit_logs(
        self,
        tenant_id: str | None = None,
        action: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM audit_log WHERE 1=1"
        params: list[Any] = []
        if tenant_id:
            query += " AND tenant_id = ?"
            params.append(tenant_id)
        if action:
            query += " AND action = ?"
            params.append(action)
        query += " ORDER BY audit_id DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        return [
            {
                "audit_id": r["audit_id"],
                "correlation_id": r["correlation_id"],
                "tenant_id": r["tenant_id"],
                "actor_id": r["actor_id"],
                "actor_role": r["actor_role"],
                "action": r["action"],
                "subject": r["subject"],
                "policy_version": r["policy_version"],
                "phi_detected": bool(r["phi_detected"]),
                "pii_detected": bool(r["pii_detected"]),
                "detail": json.loads(r["detail_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def add_trace(
        self,
        *,
        trace_id: str,
        correlation_id: str,
        tenant_id: str,
        endpoint: str,
        status_code: int,
        latency_ms: float,
        spans: list[dict[str, Any]],
    ) -> None:
        from healthcare_enterprise.privacy import redact_value

        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO traces
                (trace_id, correlation_id, tenant_id, endpoint, status_code, latency_ms, spans_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace_id,
                    correlation_id,
                    tenant_id,
                    endpoint,
                    status_code,
                    latency_ms,
                    json.dumps(redact_value(spans)),
                    time.time(),
                ),
            )

    def list_traces(self, tenant_id: str, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM traces WHERE tenant_id = ? ORDER BY created_at DESC LIMIT ?",
                (tenant_id, limit),
            ).fetchall()
        return [
            {
                "trace_id": r["trace_id"],
                "correlation_id": r["correlation_id"],
                "tenant_id": r["tenant_id"],
                "endpoint": r["endpoint"],
                "status_code": r["status_code"],
                "latency_ms": r["latency_ms"],
                "spans": json.loads(r["spans_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    # ── Human Review Queue ──────────────────────────────────────────────────

    def create_review(
        self,
        *,
        review_id: str,
        tenant_id: str,
        correlation_id: str,
        reason: str,
        risk_level: str,
        model_version: str,
        policy_version: str,
        sanitized_summary: str,
        citations: list[dict[str, Any]],
        ttl_seconds: int = 3600,
    ) -> dict[str, Any]:
        now = time.time()
        expires_at = now + ttl_seconds
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO human_reviews
                (review_id, tenant_id, correlation_id, status, reason, risk_level,
                 model_version, policy_version, assigned_to, reviewer_id, decision_notes,
                 sanitized_summary, citations_json, expires_at, created_at, updated_at)
                VALUES (?, ?, ?, 'pending', ?, ?, ?, ?, NULL, NULL, NULL, ?, ?, ?, ?, ?)
                """,
                (
                    review_id,
                    tenant_id,
                    correlation_id,
                    reason,
                    risk_level,
                    model_version,
                    policy_version,
                    sanitized_summary,
                    json.dumps(citations),
                    expires_at,
                    now,
                    now,
                ),
            )
        return self.get_review(review_id)  # type: ignore[return-value]

    def get_review(self, review_id: str) -> dict[str, Any] | None:
        with self._lock:
            r = self._conn.execute("SELECT * FROM human_reviews WHERE review_id = ?", (review_id,)).fetchone()
            if r is None:
                return None
            status = r["status"]
            if status in ("pending", "assigned") and time.time() > r["expires_at"]:
                status = "expired"
                self._conn.execute(
                    "UPDATE human_reviews SET status = 'expired', updated_at = ? WHERE review_id = ?",
                    (time.time(), review_id),
                )
            return {
                "review_id": r["review_id"],
                "tenant_id": r["tenant_id"],
                "correlation_id": r["correlation_id"],
                "status": status,
                "reason": r["reason"],
                "risk_level": r["risk_level"],
                "model_version": r["model_version"],
                "policy_version": r["policy_version"],
                "assigned_to": r["assigned_to"],
                "reviewer_id": r["reviewer_id"],
                "decision_notes": r["decision_notes"],
                "sanitized_summary": r["sanitized_summary"],
                "citations": json.loads(r["citations_json"]),
                "expires_at": r["expires_at"],
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
            }

    def list_reviews(self, tenant_id: str, status: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        query = "SELECT review_id FROM human_reviews WHERE tenant_id = ?"
        params: list[Any] = [tenant_id]
        if status:
            query += " AND status = ?"
            params.append(status)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        items: list[dict[str, Any]] = []
        for row in rows:
            item = self.get_review(row["review_id"])
            if item is not None:
                items.append(item)
        return items

    def update_review_state(
        self,
        *,
        review_id: str,
        status: str,
        assigned_to: str | None = None,
        reviewer_id: str | None = None,
        decision_notes: str | None = None,
    ) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                UPDATE human_reviews
                SET status = ?, assigned_to = COALESCE(?, assigned_to),
                    reviewer_id = COALESCE(?, reviewer_id),
                    decision_notes = COALESCE(?, decision_notes),
                    updated_at = ?
                WHERE review_id = ?
                """,
                (status, assigned_to, reviewer_id, decision_notes, now, review_id),
            )
        review = self.get_review(review_id)
        assert review is not None
        return review

    # ── Async Jobs & Outbox Events ──────────────────────────────────────────

    def save_job(
        self,
        *,
        job_id: str,
        tenant_id: str,
        actor_id: str,
        job_type: str,
        status: str,
        input_ref: str,
        idempotency_key: str | None = None,
        result: dict[str, Any] | None = None,
        error_code: str | None = None,
        attempts: int = 0,
    ) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO jobs
                (job_id, tenant_id, actor_id, job_type, status, idempotency_key,
                 input_ref, result_json, error_code, attempts, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, COALESCE((SELECT created_at FROM jobs WHERE job_id = ?), ?), ?)
                """,
                (
                    job_id,
                    tenant_id,
                    actor_id,
                    job_type,
                    status,
                    idempotency_key,
                    input_ref,
                    json.dumps(result) if result is not None else None,
                    error_code,
                    attempts,
                    job_id,
                    now,
                    now,
                ),
            )

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            r = self._conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if r is None:
            return None
        return {
            "job_id": r["job_id"],
            "tenant_id": r["tenant_id"],
            "actor_id": r["actor_id"],
            "job_type": r["job_type"],
            "status": r["status"],
            "idempotency_key": r["idempotency_key"],
            "input_ref": r["input_ref"],
            "result": json.loads(r["result_json"]) if r["result_json"] else None,
            "error_code": r["error_code"],
            "attempts": r["attempts"],
            "created_at": r["created_at"],
            "updated_at": r["updated_at"],
        }

    def enqueue_outbox_event(
        self, *, event_id: str, topic: str, tenant_id: str, event_key: str, payload: dict[str, Any]
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO outbox_events
                (event_id, topic, tenant_id, event_key, payload_json, status, attempts, created_at)
                VALUES (?, ?, ?, ?, ?, 'pending', 0, ?)
                """,
                (event_id, topic, tenant_id, event_key, json.dumps(payload, sort_keys=True), time.time()),
            )

    def fetch_pending_events(self, topic: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        query = "SELECT * FROM outbox_events WHERE status = 'pending'"
        params: list[Any] = []
        if topic:
            query += " AND topic = ?"
            params.append(topic)
        query += " ORDER BY created_at ASC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        return [
            {
                "event_id": r["event_id"],
                "topic": r["topic"],
                "tenant_id": r["tenant_id"],
                "event_key": r["event_key"],
                "payload": json.loads(r["payload_json"]),
                "status": r["status"],
                "attempts": r["attempts"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def mark_event_processed(self, consumer_group: str, event_id: str) -> bool:
        now = time.time()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT 1 FROM processed_events WHERE consumer_group = ? AND event_id = ?",
                    (consumer_group, event_id),
                ).fetchone()
                if existing is not None:
                    self._conn.execute("COMMIT")
                    return False
                self._conn.execute(
                    "INSERT INTO processed_events (consumer_group, event_id, processed_at) VALUES (?, ?, ?)",
                    (consumer_group, event_id, now),
                )
                self._conn.execute(
                    "UPDATE outbox_events SET status = 'processed', processed_at = ? WHERE event_id = ?",
                    (now, event_id),
                )
                self._conn.execute("COMMIT")
                return True
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def record_event_failure(self, event_id: str, max_retries: int, error_reason: str) -> bool:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT * FROM outbox_events WHERE event_id = ?", (event_id,)
                ).fetchone()
                if row is None:
                    self._conn.execute("COMMIT")
                    return False
                attempts = int(row["attempts"]) + 1
                if attempts >= max_retries:
                    self._conn.execute(
                        "UPDATE outbox_events SET status = 'dead_letter', attempts = ? WHERE event_id = ?",
                        (attempts, event_id),
                    )
                    self._conn.execute(
                        """
                        INSERT OR REPLACE INTO dead_letters
                        (dlq_id, original_event_id, topic, tenant_id, error_reason, payload_json, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            f"dlq-{event_id}",
                            event_id,
                            row["topic"],
                            row["tenant_id"],
                            error_reason,
                            row["payload_json"],
                            time.time(),
                        ),
                    )
                    self._conn.execute("COMMIT")
                    return True
                self._conn.execute(
                    "UPDATE outbox_events SET attempts = ? WHERE event_id = ?",
                    (attempts, event_id),
                )
                self._conn.execute("COMMIT")
                return False
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def list_dead_letters(self, tenant_id: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM dead_letters"
        params: list[Any] = []
        if tenant_id:
            query += " WHERE tenant_id = ?"
            params.append(tenant_id)
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        return [
            {
                "dlq_id": r["dlq_id"],
                "original_event_id": r["original_event_id"],
                "topic": r["topic"],
                "tenant_id": r["tenant_id"],
                "error_reason": r["error_reason"],
                "payload": json.loads(r["payload_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    # ── Immutable Evaluation Evidence & Tenant-Aware Model Registry ─────────

    def record_evaluation_evidence(
        self,
        *,
        evaluation_id: str,
        tenant_id: str,
        dataset_version: str,
        dataset_checksum: str,
        metrics: dict[str, Any],
        gate_passed: bool,
        created_by: str,
        model_id: str = "",
        model_version: str = "",
        artifact_checksum: str = "",
        code_commit: str = "",
        ttl_seconds: int = 86400 * 7,
    ) -> dict[str, Any]:
        """Persist immutable versioned evaluation evidence bound to model version, artifact SHA-256, commit, and TTL."""
        now = time.time()
        expires_at = now + ttl_seconds
        canonical = json.dumps(
            {
                "evaluation_id": evaluation_id,
                "tenant_id": tenant_id,
                "model_id": model_id,
                "model_version": model_version,
                "artifact_checksum": artifact_checksum,
                "code_commit": code_commit,
                "dataset_version": dataset_version,
                "dataset_checksum": dataset_checksum,
                "metrics": metrics,
                "gate_passed": gate_passed,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        evidence_checksum = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        with self._lock:
            existing = self._conn.execute(
                "SELECT evaluation_id FROM evaluation_evidence WHERE evaluation_id = ?", (evaluation_id,)
            ).fetchone()
            if existing is not None:
                raise ConflictError("immutable_evaluation_exists", f"evaluation evidence '{evaluation_id}' is immutable")
            self._conn.execute(
                """
                INSERT INTO evaluation_evidence
                (evaluation_id, tenant_id, model_id, model_version, artifact_checksum, code_commit,
                 dataset_version, dataset_checksum, metrics_json, gate_passed, evidence_checksum,
                 created_by, expires_at, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    evaluation_id,
                    tenant_id,
                    model_id,
                    model_version,
                    artifact_checksum,
                    code_commit,
                    dataset_version,
                    dataset_checksum,
                    json.dumps(metrics, sort_keys=True),
                    int(gate_passed),
                    evidence_checksum,
                    created_by,
                    expires_at,
                    now,
                ),
            )
        ev = self.get_evaluation_evidence(evaluation_id)
        assert ev is not None
        return ev

    def get_evaluation_evidence(self, evaluation_id: str) -> dict[str, Any] | None:
        with self._lock:
            r = self._conn.execute(
                "SELECT * FROM evaluation_evidence WHERE evaluation_id = ?", (evaluation_id,)
            ).fetchone()
        if r is None:
            return None
        return {
            "evaluation_id": r["evaluation_id"],
            "tenant_id": r["tenant_id"],
            "model_id": r["model_id"],
            "model_version": r["model_version"],
            "artifact_checksum": r["artifact_checksum"],
            "code_commit": r["code_commit"],
            "dataset_version": r["dataset_version"],
            "dataset_checksum": r["dataset_checksum"],
            "metrics": json.loads(r["metrics_json"]),
            "gate_passed": bool(r["gate_passed"]),
            "evidence_checksum": r["evidence_checksum"],
            "created_by": r["created_by"],
            "expires_at": r["expires_at"],
            "created_at": r["created_at"],
        }

    def list_evaluation_evidence(self, tenant_id: str, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM evaluation_evidence WHERE tenant_id = ? ORDER BY created_at DESC LIMIT ?",
                (tenant_id, limit),
            ).fetchall()
        return [
            {
                "evaluation_id": r["evaluation_id"],
                "tenant_id": r["tenant_id"],
                "dataset_version": r["dataset_version"],
                "dataset_checksum": r["dataset_checksum"],
                "metrics": json.loads(r["metrics_json"]),
                "gate_passed": bool(r["gate_passed"]),
                "evidence_checksum": r["evidence_checksum"],
                "created_by": r["created_by"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def register_model(
        self,
        *,
        tenant_id: str,
        model_id: str,
        version: str,
        model_type: str,
        stage: str,
        provider: str,
        dataset_hash: str,
        code_commit: str,
        evaluation_id: str,
        metrics: dict[str, Any],
        gate_passed: bool,
        registered_by: str,
        approved_by: str | None = None,
        artifact_path: str = "",
        artifact_checksum: str = "",
    ) -> None:
        """Atomically register an immutable model candidate (rejects duplicate version overwrite)."""
        now = time.time()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT 1 FROM model_registry WHERE tenant_id = ? AND model_id = ? AND version = ?",
                    (tenant_id, model_id, version),
                ).fetchone()
                if existing is not None:
                    raise ConflictError(
                        "model_version_immutable",
                        f"model version '{model_id}:{version}' already exists for tenant",
                    )
                self._conn.execute(
                    """
                    INSERT INTO model_registry
                    (tenant_id, model_id, version, model_type, stage, provider, dataset_hash, code_commit,
                     evaluation_id, metrics_json, gate_passed, registered_by, approved_by,
                     artifact_path, artifact_checksum, disabled, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                    """,
                    (
                        tenant_id,
                        model_id,
                        version,
                        model_type,
                        stage,
                        provider,
                        dataset_hash,
                        code_commit,
                        evaluation_id,
                        json.dumps(metrics, sort_keys=True),
                        int(gate_passed),
                        registered_by,
                        approved_by,
                        artifact_path,
                        artifact_checksum,
                        now,
                        now,
                    ),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def list_models(self, tenant_id: str | None = None, stage: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM model_registry WHERE 1=1"
        params: list[Any] = []
        if tenant_id:
            query += " AND tenant_id = ?"
            params.append(tenant_id)
        if stage:
            query += " AND stage = ?"
            params.append(stage)
        query += " ORDER BY updated_at DESC"
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        return [self._row_to_model(r) for r in rows]

    def get_model(self, tenant_id: str, model_id: str, version: str) -> dict[str, Any] | None:
        with self._lock:
            r = self._conn.execute(
                "SELECT * FROM model_registry WHERE tenant_id = ? AND model_id = ? AND version = ?",
                (tenant_id, model_id, version),
            ).fetchone()
        return self._row_to_model(r) if r is not None else None

    def get_active_model(self, tenant_id: str, model_id: str) -> dict[str, Any] | None:
        with self._lock:
            r = self._conn.execute(
                "SELECT * FROM model_registry WHERE tenant_id = ? AND model_id = ? AND stage = 'active' AND disabled = 0",
                (tenant_id, model_id),
            ).fetchone()
        return self._row_to_model(r) if r is not None else None

    def transition_model_stage_atomic(
        self,
        *,
        tenant_id: str,
        model_id: str,
        version: str,
        new_stage: str,
        demote_active_to: str | None,
        approved_by: str,
    ) -> dict[str, Any]:
        """Atomically transition model lifecycle stages within a single IMMEDIATE transaction."""
        now = time.time()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if demote_active_to is not None:
                    self._conn.execute(
                        """
                        UPDATE model_registry
                        SET stage = ?, updated_at = ?
                        WHERE tenant_id = ? AND model_id = ? AND stage = 'active' AND version != ?
                        """,
                        (demote_active_to, now, tenant_id, model_id, version),
                    )
                self._conn.execute(
                    """
                    UPDATE model_registry
                    SET stage = ?, approved_by = ?, updated_at = ?
                    WHERE tenant_id = ? AND model_id = ? AND version = ?
                    """,
                    (new_stage, approved_by, now, tenant_id, model_id, version),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        updated = self.get_model(tenant_id, model_id, version)
        assert updated is not None
        return updated

    @staticmethod
    def _row_to_model(r: sqlite3.Row) -> dict[str, Any]:
        return {
            "tenant_id": r["tenant_id"],
            "model_id": r["model_id"],
            "version": r["version"],
            "model_type": r["model_type"],
            "stage": r["stage"],
            "provider": r["provider"],
            "dataset_hash": r["dataset_hash"],
            "code_commit": r["code_commit"],
            "evaluation_id": r["evaluation_id"],
            "metrics": json.loads(r["metrics_json"]),
            "gate_passed": bool(r["gate_passed"]),
            "registered_by": r["registered_by"],
            "approved_by": r["approved_by"],
            "artifact_path": r["artifact_path"],
            "artifact_checksum": r["artifact_checksum"],
            "disabled": bool(r["disabled"]),
            "created_at": r["created_at"],
            "updated_at": r["updated_at"],
        }

    def register_prompt(
        self, *, prompt_id: str, version: str, template: str, policy_version: str, approved: bool = True
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO prompt_registry
                (prompt_id, version, template, policy_version, approved, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (prompt_id, version, template, policy_version, int(approved), time.time()),
            )

    def record_dataset_lineage(
        self,
        *,
        dataset_id: str,
        version: str,
        tenant_id: str,
        schema_version: str,
        checksum: str,
        record_count: int,
        consent_metadata: dict[str, Any],
        parent_versions: list[str] | None = None,
        manifest: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO dataset_lineage
                (dataset_id, version, tenant_id, schema_version, checksum, record_count,
                 consent_metadata_json, parent_versions_json, manifest_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dataset_id,
                    version,
                    tenant_id,
                    schema_version,
                    checksum,
                    record_count,
                    json.dumps(consent_metadata, sort_keys=True),
                    json.dumps(parent_versions or []),
                    json.dumps(manifest or {}, sort_keys=True),
                    time.time(),
                ),
            )

    def list_dataset_lineage(self, tenant_id: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM dataset_lineage"
        params: list[Any] = []
        if tenant_id:
            query += " WHERE tenant_id = ?"
            params.append(tenant_id)
        query += " ORDER BY created_at DESC"
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        return [
            {
                "dataset_id": r["dataset_id"],
                "version": r["version"],
                "tenant_id": r["tenant_id"],
                "schema_version": r["schema_version"],
                "checksum": r["checksum"],
                "record_count": r["record_count"],
                "consent_metadata": json.loads(r["consent_metadata_json"]),
                "parent_versions": json.loads(r["parent_versions_json"]),
                "manifest": json.loads(r["manifest_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    # ── Usage, Actor-Bound Idempotency & Control Plane Kill-Switches ────────

    def record_usage(
        self,
        *,
        tenant_id: str,
        actor_id: str,
        endpoint: str,
        model_id: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float,
        latency_ms: float,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO usage_ledger
                (tenant_id, actor_id, endpoint, model_id, prompt_tokens, completion_tokens,
                 cost_usd, latency_ms, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tenant_id,
                    actor_id,
                    endpoint,
                    model_id,
                    prompt_tokens,
                    completion_tokens,
                    cost_usd,
                    latency_ms,
                    time.time(),
                ),
            )

    def get_tenant_usage(self, tenant_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT COUNT(*) AS requests,
                       COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                       COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                       COALESCE(SUM(cost_usd), 0.0) AS total_cost_usd,
                       COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms
                FROM usage_ledger
                WHERE tenant_id = ?
                """,
                (tenant_id,),
            ).fetchone()
        assert row is not None
        return {
            "tenant_id": tenant_id,
            "requests": int(row["requests"]),
            "prompt_tokens": int(row["prompt_tokens"]),
            "completion_tokens": int(row["completion_tokens"]),
            "total_cost_usd": round(float(row["total_cost_usd"]), 6),
            "avg_latency_ms": round(float(row["avg_latency_ms"]), 2),
        }

    def get_idempotent_response(
        self,
        *,
        tenant_id: str,
        actor_id: str,
        endpoint: str,
        idempotency_key: str,
        request_fingerprint: str,
    ) -> tuple[int, dict[str, Any]] | None:
        """Retrieve cached idempotent response bound to (tenant, actor, endpoint, key, request_fingerprint)."""
        with self._lock:
            r = self._conn.execute(
                """
                SELECT status_code, response_json, request_fingerprint FROM idempotency_keys
                WHERE tenant_id = ? AND actor_id = ? AND endpoint = ? AND idempotency_key = ?
                """,
                (tenant_id, actor_id, endpoint, idempotency_key),
            ).fetchone()
        if r is None:
            return None
        if r["request_fingerprint"] != request_fingerprint:
            raise ConflictError(
                "idempotency_key_conflict",
                "Idempotency-Key was already used with a different request payload",
            )
        return int(r["status_code"]), json.loads(r["response_json"])

    def save_idempotent_response(
        self,
        *,
        tenant_id: str,
        actor_id: str,
        endpoint: str,
        idempotency_key: str,
        request_fingerprint: str,
        status_code: int,
        response: dict[str, Any],
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO idempotency_keys
                (tenant_id, actor_id, endpoint, idempotency_key, request_fingerprint, response_json, status_code, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tenant_id,
                    actor_id,
                    endpoint,
                    idempotency_key,
                    request_fingerprint,
                    json.dumps(response),
                    status_code,
                    time.time(),
                ),
            )

    def set_emergency_disable(
        self, scope_type: str, scope_id: str, disabled: bool, reason: str, updated_by: str
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO control_plane_flags
                (scope_type, scope_id, disabled, reason, updated_by, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (scope_type, scope_id, int(disabled), reason, updated_by, time.time()),
            )

    def is_disabled(self, scope_type: str, scope_id: str) -> bool:
        with self._lock:
            r = self._conn.execute(
                "SELECT disabled FROM control_plane_flags WHERE scope_type = ? AND scope_id = ?",
                (scope_type, scope_id),
            ).fetchone()
        return bool(r["disabled"]) if r is not None else False


Store = PlatformStore


def create_store(database_url: str) -> Any:
    """Unified persistence factory supporting SQLite and PostgreSQL+pgvector without silent fallback."""
    if database_url.startswith(("postgresql://", "postgres://")):
        from healthcare_enterprise.postgres_store import PostgresPlatformStore

        return PostgresPlatformStore(database_url)
    return PlatformStore(database_url)
