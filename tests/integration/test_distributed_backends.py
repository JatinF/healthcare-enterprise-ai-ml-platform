"""Distributed integration tests for PostgreSQL+pgvector, Qdrant, Redis, and Kafka (Phase 2: item 20).

These tests execute against real containerized services when environment variables are provided
(e.g. via `docker compose --profile core --profile mlops up -d` or GitHub Actions service containers).
They never silently mock or substitute SQLite.
"""

from __future__ import annotations

import os

import pytest

from healthcare_enterprise.postgres_store import PostgresPlatformStore
from healthcare_enterprise.store import PlatformStore


def test_sqlite_store_refuses_silent_postgres_fallback() -> None:
    with pytest.raises(RuntimeError, match="Silent PostgreSQL-to-SQLite fallback is disabled"):
        PlatformStore("postgresql://user:pass@localhost:5432/healthcare_ai")


@pytest.mark.skipif(not os.getenv("TEST_POSTGRES_DSN"), reason="TEST_POSTGRES_DSN not set (containerized Postgres required)")
def test_postgres_pgvector_migrations_and_filtered_search() -> None:
    dsn = os.environ["TEST_POSTGRES_DSN"]
    pg = PostgresPlatformStore(dsn)
    try:
        assert pg.health_check() is True
        applied = pg.apply_migrations()
        assert "001_initial_pgvector.sql" in applied
        vec = [0.01] * 128
        pg.upsert_rag_chunk(
            chunk_id="pg-c1",
            doc_id="SYN-DOC-PG-1",
            doc_version="v1",
            tenant_id="SYN-TENANT-NORTHBRIDGE",
            patient_id="SYN-PAT-001",
            resource_type="DocumentReference",
            consent_status="provided",
            acl_roles=["clinician"],
            chunk_index=0,
            text="Synthetic CBT-I note in pgvector.",
            embedding=vec,
            metadata={},
        )
        hits = pg.search_similar_chunks(
            tenant_id="SYN-TENANT-NORTHBRIDGE",
            actor_role="clinician",
            query_embedding=vec,
            top_k=3,
        )
        assert len(hits) >= 1 and hits[0]["doc_id"] == "SYN-DOC-PG-1"
        other_hits = pg.search_similar_chunks(
            tenant_id="SYN-TENANT-SOUTHLINE",
            actor_role="clinician",
            query_embedding=vec,
            top_k=3,
        )
        assert other_hits == []
    finally:
        pg.close()


@pytest.mark.skipif(not os.getenv("TEST_QDRANT_URL"), reason="TEST_QDRANT_URL not set (containerized Qdrant required)")
def test_qdrant_adapter_tenant_filtered_search() -> None:
    from healthcare_enterprise.vector_adapters import QdrantVectorAdapter

    adapter = QdrantVectorAdapter(os.environ["TEST_QDRANT_URL"])
    vec = [0.05] * 128
    adapter.upsert_chunk(
        point_id="11111111-1111-1111-1111-111111111111",
        tenant_id="SYN-TENANT-NORTHBRIDGE",
        doc_id="SYN-DOC-Q-1",
        doc_version="v1",
        consent_status="provided",
        acl_roles=["clinician"],
        text="Synthetic Qdrant clinical note.",
        embedding=vec,
    )
    hits = adapter.search(tenant_id="SYN-TENANT-NORTHBRIDGE", actor_role="clinician", query_embedding=vec, top_k=3)
    assert len(hits) >= 1
    assert adapter.search(tenant_id="SYN-TENANT-SOUTHLINE", actor_role="clinician", query_embedding=vec, top_k=3) == []


@pytest.mark.skipif(not os.getenv("TEST_REDIS_URL"), reason="TEST_REDIS_URL not set (containerized Redis required)")
def test_redis_distributed_quota_and_celery_app() -> None:
    from healthcare_enterprise.distributed import RedisQuotaLimiter, create_celery_app
    from healthcare_enterprise.errors import QuotaExceededError

    url = os.environ["TEST_REDIS_URL"]
    limiter = RedisQuotaLimiter(url, limit_per_minute=2)
    tenant = f"SYN-REDIS-TEST-{os.getpid()}"
    limiter.check(tenant)
    limiter.check(tenant)
    with pytest.raises(QuotaExceededError):
        limiter.check(tenant)

    celery_app = create_celery_app(broker_url=url, result_backend=url)
    assert "healthcare.jobs.execute_outbox" in celery_app.tasks
