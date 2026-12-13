-- PostgreSQL 16 + pgvector initial migration for Healthcare Enterprise AI/ML Platform
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS fhir_resources (
    resource_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    resource_type TEXT NOT NULL,
    patient_id TEXT,
    consent_status TEXT NOT NULL DEFAULT 'provided',
    data_use TEXT NOT NULL DEFAULT 'treatment',
    dedup_hash TEXT NOT NULL,
    payload_json JSONB NOT NULL,
    provenance_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    retention_days INTEGER NOT NULL DEFAULT 365,
    deleted_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tenant_id, resource_id)
);

CREATE TABLE IF NOT EXISTS rag_chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    doc_version TEXT NOT NULL DEFAULT 'v1',
    tenant_id TEXT NOT NULL,
    patient_id TEXT,
    resource_type TEXT NOT NULL DEFAULT 'DocumentReference',
    consent_status TEXT NOT NULL DEFAULT 'provided',
    acl_roles_json JSONB NOT NULL DEFAULT '["clinician","researcher","developer","admin"]'::jsonb,
    chunk_index INTEGER NOT NULL DEFAULT 0,
    text TEXT NOT NULL,
    embedding vector(128) NOT NULL,
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    deleted_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS ix_rag_chunks_tenant ON rag_chunks (tenant_id);
CREATE INDEX IF NOT EXISTS ix_rag_chunks_embedding ON rag_chunks USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
