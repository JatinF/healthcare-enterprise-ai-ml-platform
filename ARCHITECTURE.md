# Architecture — Healthcare Enterprise AI/ML Platform

A centralized, multi-tenant healthcare AI/ML control and execution plane for clinical RAG, synthetic FHIR R4 ingestion, MLOps, automated evaluation, governed inference, and fail-closed AI safety.

> **Data & Scope Boundary:** Operates exclusively on synthetic FHIR R4 records and fictional behavioral-health documents (`SYN-*` / `SYN-PHI-*`). Not a medical device, clinical service, or autonomous diagnosis/treatment system.

---

## 1. High-Level System Architecture

```mermaid
flowchart TD
    subgraph CLIENTS["1. Clients and Internal Developer Platform"]
        SDK["Python Developer SDK and CLI"]
        PORTAL["Clinician and Admin Portals"]
        JAVA_WF["Java 21 Spring Boot FHIR Workflow Service"]
    end

    subgraph EDGE["2. AI Gateway and Policy Control Plane"]
        GW["AI Gateway - FastAPI REST and gRPC Protobuf"]
        AUTH["OAuth2 / OIDC Claims, RBAC and OPA Policy"]
        QUOTA["Per-Tenant Rate Quotas, Idempotency and Kill-Switch"]
        PRIV["PHI / PII Detection, Redaction and Provider Policy"]
    end

    subgraph EXEC["3. Execution, Retrieval and Inference Plane"]
        RAG["Centralized Hybrid RAG - Dense + BM25 + RRF + Rerank"]
        RTR["Governed Model Router - Local Adapters and Failover"]
        ML["Traditional ML Serving - ONNX Runtime / PyTorch CPU"]
        SAFE["Clinical Safety Guardrails, Citation Check and Abstention"]
        REV["Human Review Queue - pending, assigned, approved, rejected, expired"]
    end

    subgraph DATA["4. Healthcare Data, Storage and Event Backbone"]
        FHIR["Synthetic FHIR R4 Generator - 12 Resource Types"]
        ING["FHIR Validator, Consent Filter, Dedup and Quarantine"]
        DB[("SQLite Core / PostgreSQL + pgvector")]
        OUTBOX["Transactional Outbox, Kafka Topics and DLQ"]
        JOBS["Async Job Workers - Celery / Redis"]
    end

    subgraph MLOPS["5. MLOps, Evaluation and Observability Plane"]
        LIN["Dataset Lineage and SHA-256 Checksums"]
        TRN["Training and PyTorch LoRA / QLoRA Fine-Tuning"]
        EVAL["Golden RAG Evaluation and Defensive Red-Team Gates"]
        REG["Model and Prompt Registry - Promotion and Rollback"]
        OBS["Sanitized Audit Log, Traces, Prometheus and Grafana"]
    end

    SDK --> GW
    PORTAL --> GW
    JAVA_WF --> GW

    GW --> AUTH
    AUTH --> QUOTA
    QUOTA --> PRIV

    PRIV --> RAG
    PRIV --> RTR
    PRIV --> ML
    PRIV --> JOBS

    RAG --> DB
    RAG --> SAFE
    RTR --> SAFE
    SAFE -->|"Verified and Grounded"| GW
    SAFE -->|"Unsafe, Crisis or Ungrounded"| REV

    FHIR --> ING
    ING --> DB
    ING --> LIN
    ING --> OUTBOX
    JOBS --> OUTBOX

    LIN --> TRN
    TRN --> REG
    REG --> EVAL
    EVAL -->|"Release Gate Passed + Approver Sign-Off"| RTR
    EVAL -->|"Release Gate Passed + Approver Sign-Off"| ML

    GW --> OBS
    SAFE --> OBS
    REG --> OBS
```

---

## 2. Governed RAG & Fail-Closed Safety Sequence

Every clinical retrieval request enforces tenant isolation and consent **before** retrieval scoring, verifies every citation against the retrieved allowlist, and fails closed to human review on any policy or grounding violation.

```mermaid
sequenceDiagram
    autonumber
    actor Clinician as Authorized Clinician
    participant GW as AI Gateway
    participant Policy as Auth, RBAC and Privacy
    participant RAG as Hybrid RAG Engine
    participant Store as Tenant-Scoped Store
    participant Safety as Clinical Safety Guardrails
    participant Review as Human Review Queue
    participant Audit as Sanitized Audit Log

    Clinician->>GW: POST /v1/rag/query with Bearer JWT
    GW->>Policy: Verify JWT claims, derive tenant_id, check quota and kill-switch
    Policy->>Policy: Scan and redact synthetic PHI/PII from query
    Policy->>RAG: Forward sanitized query with claim-derived tenant_id and role
    RAG->>Store: Pre-retrieval filter (tenant_id, consent=provided, ACL role, not deleted)
    Store-->>RAG: Authorized chunks only
    RAG->>RAG: Dense cosine + BM25 -> RRF -> Rerank -> strip prompt injections
    RAG->>Safety: Verify groundedness, citation doc IDs, and clinical safety rules
    alt Safe and Grounded
        Safety-->>GW: Approved response with verified citations
        GW->>Audit: Record sanitized audit event and trace
        GW-->>Clinician: 200 OK (status=approved, citations, correlation_id)
    else Unsafe, Crisis, Injection, or Ungrounded
        Safety->>Review: Enqueue fail-closed review item (TTL-bounded)
        Safety-->>GW: Abstention response with review_id and review_state=pending
        GW->>Audit: Record safety abstention and review request
        GW-->>Clinician: 200 OK (status=abstained, review_state=pending, correlation_id)
    end
```

---

## 3. Security, Privacy & Multi-Tenant Isolation Boundaries

| Boundary | Enforcement Mechanism | Failure Mode |
|---|---|---|
| **Identity & Tenancy** | `tenant_id` is derived strictly from verified Bearer/JWT claims (`identity.py`). Any request body specifying a different `tenant_id` is rejected. | Fail-closed (`401` / `403`) |
| **Pre-Retrieval Authorization** | RAG queries filter by `tenant_id`, `consent_status = 'provided'`, `deleted_at IS NULL`, and actor RBAC role *before* scoring (`store.py`, `rag.py`). | Zero chunks returned -> abstention |
| **External Provider PHI Gate** | Model router scans inputs for `SYN-PHI-*`, SSN, MRN, email, and phone patterns (`privacy.py`, `model_router.py`). Protected data cannot leave local providers. | Fail-closed (`403 policy_blocked`) |
| **Untrusted Context Defense** | Retrieved chunks are scanned for prompt-injection/override directives and stripped before synthesis (`safety.py`, `rag.py`). | Chunk excluded / request abstained |
| **Human Review Timeout** | Review states follow `pending -> assigned -> approved | rejected | expired`. Expired items cannot be approved. | Fail-closed (`409 review_expired`) |
| **Sanitized Telemetry** | Raw prompts, bearer tokens, and synthetic PHI are redacted or omitted prior to writing `audit_log`, `traces`, and `outbox_events`. | Zero PHI in logs |

---

## 4. Event-Driven Outbox & Async Processing Topology

All domain events use a transactional outbox pattern (`outbox_events` + `processed_events` + `dead_letters`) carrying **scoped opaque references only** — never raw clinical text or PHI:

- `healthcare.events.ingested` — Emitted after validated FHIR bundle ingestion with dataset version and resource IDs.
- `ai.embeddings.requested` — Triggers asynchronous chunk embedding/re-indexing.
- `ai.evaluation.completed` — Emitted after golden evaluation runs.
- `ai.models.registered` — Emitted when a candidate model version enters the registry.
- `ai.safety.flagged` & `ai.review.requested` — Emitted when clinical safety guardrails route an output to human review.
- `ai.audit.events` — Durable compliance audit stream.
- `ai.dead-letter` — Terminal queue after bounded retries are exhausted (`max_retries = 3`).

---

## 5. Failure Modes, Resilience & Blast-Radius Controls

1. **Model Adapter Health Failover:** When the primary local model adapter is unhealthy, `ModelRouter` automatically fails over to an approved healthy local fallback (`local-clinical-fallback-v1`) and flags `failover_used: true` in telemetry.
2. **Emergency Kill-Switch:** `POST /v1/control/disable` (restricted to `release_approver` / `admin`) immediately disables a compromised model or tenant, returning HTTP `503 service_disabled` across the gateway.
3. **Role-Separated Promotion & Instant Rollback:** `ml_engineer` registers candidates; `release_approver` promotes only candidates where `gate_passed == true` (groundedness >= 0.90, citation accuracy >= 0.95, 0 privacy/safety failures) and can roll back to any prior known-good version in one audited call.
4. **FHIR Quarantine & Replay:** Malformed FHIR bundles are isolated into `fhir_quarantine` without halting valid traffic and can be repaired and replayed via `replay_quarantine()`.

---

## 6. Deployment Profiles & Production Evolution

| Profile | Stack | Purpose |
|---|---|---|
| **`core` (default)** | FastAPI, SQLite / PostgreSQL+pgvector, Redis, PyTorch CPU, ONNX Runtime | Zero-cost local development, full CI verification, deterministic E2E demo |
| **`mlops`** | + Kafka, Celery, MLflow, Airflow, DVC, OpenLineage | Distributed async pipelines, experiment tracking, dataset lineage |
| **`observability`** | + Prometheus, Grafana, OpenTelemetry | Production metrics, dashboards, latency/safety alerting |
| **`gpu`** | + CUDA 12.4, vLLM, PEFT QLoRA | High-throughput LLM serving and quantized clinical fine-tuning on NVIDIA GPUs |
| **`k8s` / `aws`** | Kind, Helm, Argo CD, Terraform AWS EKS, KMS, ECR, S3, RDS | Multi-AZ enterprise deployment with workload identity and encryption at rest |
