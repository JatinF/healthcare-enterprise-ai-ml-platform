"""Genuine PostgreSQL + pgvector persistence adapter using psycopg v3 (Phase 2: items 13-15).

Never silently falls back to SQLite. Fails explicitly if PostgreSQL or pgvector is unavailable.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import psycopg


class PostgresPlatformStore:
    """PostgreSQL + pgvector store with migrations and tenant-filtered cosine similarity search."""

    def __init__(self, dsn: str, migrations_dir: str | Path = "migrations") -> None:
        if not dsn.startswith(("postgresql://", "postgres://")):
            raise ValueError("PostgresPlatformStore requires a postgresql:// DSN")
        self.dsn = dsn
        self.migrations_dir = Path(migrations_dir)
        # Fail fast if PostgreSQL is unreachable
        try:
            self._conn = psycopg.connect(self.dsn, autocommit=False, connect_timeout=3)
        except Exception as exc:
            raise ConnectionError(f"Failed to connect to PostgreSQL backend: {exc}") from exc

    def close(self) -> None:
        self._conn.close()

    def health_check(self) -> bool:
        try:
            with self._conn.cursor() as cur:
                cur.execute("SELECT 1")
                return cur.fetchone() is not None
        except Exception:
            return False

    def apply_migrations(self) -> list[str]:
        """Apply SQL migration files in lexical order within explicit transactions."""
        applied: list[str] = []
        if not self.migrations_dir.exists():
            return applied
        for sql_file in sorted(self.migrations_dir.glob("*.sql")):
            sql = sql_file.read_text(encoding="utf-8")
            with self._conn.cursor() as cur:
                cur.execute(sql)
            self._conn.commit()
            applied.append(sql_file.name)
        return applied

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
        vector_literal = "[" + ",".join(f"{v:.6f}" for v in embedding) + "]"
        with self._conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO rag_chunks
                (chunk_id, doc_id, doc_version, tenant_id, patient_id, resource_type,
                 consent_status, acl_roles_json, chunk_index, text, embedding, metadata_json, deleted_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s::vector, %s::jsonb, NULL)
                ON CONFLICT (chunk_id) DO UPDATE SET
                    text = EXCLUDED.text,
                    embedding = EXCLUDED.embedding,
                    consent_status = EXCLUDED.consent_status,
                    acl_roles_json = EXCLUDED.acl_roles_json,
                    metadata_json = EXCLUDED.metadata_json,
                    deleted_at = NULL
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
                    vector_literal,
                    json.dumps(metadata),
                ),
            )
        self._conn.commit()

    def search_similar_chunks(
        self,
        *,
        tenant_id: str,
        actor_role: str,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Pre-filtered pgvector cosine similarity search enforcing tenant, consent, deletion, and RBAC."""
        vector_literal = "[" + ",".join(f"{v:.6f}" for v in query_embedding) + "]"
        with self._conn.cursor() as cur:
            cur.execute(
                """
                SELECT chunk_id, doc_id, doc_version, tenant_id, resource_type, text,
                       1 - (embedding <=> %s::vector) AS cosine_similarity
                FROM rag_chunks
                WHERE tenant_id = %s
                  AND deleted_at IS NULL
                  AND consent_status = 'provided'
                  AND (%s = 'admin' OR acl_roles_json ? %s)
                ORDER BY embedding <=> %s::vector ASC
                LIMIT %s
                """,
                (vector_literal, tenant_id, actor_role, actor_role, vector_literal, top_k),
            )
            rows = cur.fetchall()
        return [
            {
                "chunk_id": r[0],
                "doc_id": r[1],
                "doc_version": r[2],
                "tenant_id": r[3],
                "resource_type": r[4],
                "text": r[5],
                "dense_score": round(float(r[6]), 6),
            }
            for r in rows
        ]
