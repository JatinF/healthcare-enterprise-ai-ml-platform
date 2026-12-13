# Architecture — Healthcare Enterprise AI/ML Platform

## Overview

The platform implements a centralized, multi-tenant healthcare AI/ML control and execution plane operating exclusively on synthetic FHIR R4 and fictional behavioral-health records.

```mermaid
flowchart TD
    SDK[Python SDK & CLI] --> GW[AI Gateway FastAPI REST / Protobuf]
    GW --> AUTH[OAuth2/OIDC Claims, RBAC & OPA Policy]
    AUTH --> PRIV[PHI/PII Redaction & Provider Policy]
    PRIV --> RAG[Centralized Hybrid RAG: Dense + BM25 + RRF + Rerank]
    PRIV --> RTR[Model Router & Failover]
    PRIV --> ML[ONNX Runtime Traditional ML]
    PRIV --> JOBS[Outbox Events & Async Jobs]
    RAG --> DB[(SQLite Core / PostgreSQL + pgvector)]
    RAG --> SAFE[Clinical Safety Guardrails & Abstention]
    SAFE --> REV[Human Review Queue: pending -> assigned -> approved/rejected/expired]
    FHIR[Synthetic FHIR R4 Generator] --> ING[FHIR Validation, Consent, Dedup, Quarantine]
    ING --> DB
    ING --> LIN[Dataset Lineage & Checksums]
    LIN --> TRN[ONNX Training & PyTorch LoRA Smoke]
    TRN --> REG[Model Registry, Release Gates & Rollback]
    GW --> OBS[Sanitized Audit Log, Traces & Prometheus Metrics]
```

## Security & Privacy Boundaries

1. **Tenant Derivation:** Tenant identity is extracted exclusively from verified Bearer/JWT claims. Request body `tenant_id` fields are validated against claims and rejected with HTTP `403` on mismatch.
2. **Pre-Retrieval Authorization:** RAG chunks are filtered by `tenant_id`, `consent_status == 'provided'`, `deleted_at IS NULL`, and actor RBAC role *before* vector or lexical scoring.
3. **Fail-Closed External Transfer:** Any input containing synthetic PHI/PII (`SYN-PHI-*`, SSN, MRN, email, phone) is blocked (`403`) from reaching external model providers.
4. **Sanitized Telemetry:** Raw prompts, tokens, and synthetic PHI are stripped/redacted before persistence to `audit_log`, `traces`, and `outbox_events`.
