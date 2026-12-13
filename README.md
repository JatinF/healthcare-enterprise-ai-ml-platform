# Healthcare Enterprise AI/ML Platform

[![CI Quality, Safety, Security and Governance Gates](https://github.com/JatinF/healthcare-enterprise-ai-ml-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/JatinF/healthcare-enterprise-ai-ml-platform/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

A production-oriented reference implementation of a centralized, multi-tenant healthcare AI/ML platform for clinical RAG, FHIR R4 ingestion, MLOps, evaluation, governed inference, and AI safety.

> **Data & Scope Notice:** Uses exclusively synthetic FHIR R4 records and fictional behavioral-health notes (`SYN-*` / `SYN-PHI-*`). This project is **not** a medical device, clinical service, autonomous diagnosis/treatment system, or certified/attested HIPAA/SOC 2 environment.

## Architecture

### System Architecture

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

### Governed RAG & Fail-Closed Safety Flow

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

### Security, Privacy & Resilience Boundaries

| Boundary | Enforcement Mechanism | Failure Mode |
|---|---|---|
| **Identity & Tenancy** | `tenant_id` derived strictly from verified Bearer/JWT claims (`identity.py`); cross-tenant overrides rejected. | Fail-closed (`401` / `403`) |
| **Pre-Retrieval Authorization** | RAG filters by `tenant_id`, `consent_status = 'provided'`, `deleted_at IS NULL`, and RBAC role *before* scoring. | Zero chunks -> abstention |
| **External Provider PHI Gate** | `privacy.py` + `model_router.py` block synthetic PHI/PII from reaching external providers. | Fail-closed (`403 policy_blocked`) |
| **Clinical Safety & Human Review** | Guardrails block crisis directives, autonomous Rx/diagnosis, prompt injection, and fabricated citations; TTL-bounded review queue. | Fail-closed (`abstained` / `409 review_expired`) |
| **Blast-Radius Controls** | Automatic local model failover, `POST /v1/control/disable` kill-switch (`503`), role-separated promotion, one-step rollback, FHIR quarantine/replay, and DLQ. | Scoped containment |

### Deployment Profiles

| Profile | Stack | Purpose |
|---|---|---|
| **`core` (default)** | FastAPI, SQLite / PostgreSQL+pgvector, Redis, PyTorch CPU, ONNX Runtime | Zero-cost local dev, CI verification, deterministic E2E demo |
| **`mlops`** | + Kafka, Celery, MLflow, Airflow, DVC, OpenLineage | Async event pipelines, experiment tracking, dataset lineage |
| **`observability`** | + Prometheus, Grafana, OpenTelemetry | Production metrics, dashboards, latency/safety alerting |
| **`gpu`** | + CUDA 12.4, vLLM, PEFT QLoRA | High-throughput LLM serving & quantized fine-tuning on NVIDIA GPUs |
| **`k8s` / `aws`** | Kind, Helm, Argo CD, Terraform AWS EKS, KMS, ECR, S3, RDS | Multi-AZ enterprise deployment with encryption at rest |

For full architectural details, see [ARCHITECTURE.md](ARCHITECTURE.md), [docs/adr/001-005-core-adrs.md](docs/adr/001-005-core-adrs.md), [SECURITY.md](SECURITY.md), and [compliance/control-mapping-and-risk-register.md](compliance/control-mapping-and-risk-register.md).

- **AI Gateway (`src/healthcare_enterprise/gateway.py`):** FastAPI REST gateway implementing all `/v1/*` contracts, SSE streaming, Bearer/JWT auth, claim-derived tenancy, per-tenant quotas, `Idempotency-Key`, structured non-leaking errors, and protected Prometheus `/metrics`.
- **FHIR R4 Ingestion & Lineage (`synthetic_data.py`, `ingestion.py`):** Seeded generator for all 12 FHIR R4 resource types, schema validation, consent enforcement, SHA-256 deduplication, quarantine/replay, soft deletion, and dataset lineage.
- **Privacy, Safety & Human Review (`privacy.py`, `safety.py`, `redteam.py`):** Synthetic PHI/PII detection & redaction, fail-closed external provider transfer blocking, prompt-injection defense, clinical abstention, and TTL-bounded human review (`pending -> assigned -> approved/rejected/expired`).
- **Centralized Hybrid RAG (`rag.py`):** Sentence-aware chunking, dense cosine + BM25 lexical retrieval, Reciprocal Rank Fusion (RRF), deterministic reranking, pre-retrieval tenant/consent/ACL filtering, citation verification, and abstention.
- **MLOps, Training & Governance (`ml_pipeline.py`, `evaluation.py`, `jobs.py`):** Synthetic operational demand training & online/batch parity + PSI drift, PyTorch CPU LoRA smoke fine-tuning, golden RAG evaluation matrix, release gates, role-separated promotion/rollback, durable outbox events, and DLQ.
- **Contracts & Optional Profiles:** 5 gRPC/Protobuf definitions (`proto/*.proto`), Python SDK (`sdk.py`), Java 21 Spring Boot workflow service (`services/healthcare-workflow-service-java/`), Docker Compose (`core`, `mlops`, `observability`, `gpu`), Helm chart, Kind cluster config, Terraform AWS EKS module, and GitHub Actions CI.

## Quick Start (CPU-First Core — No Paid APIs or Cloud Required)

```bash
cp .env.example .env
pip install -e ".[dev]"
python -m ruff check src tests
python -m pytest --cov=healthcare_enterprise --cov-report=term-missing
python -m healthcare_enterprise.cli generate-data
python -m healthcare_enterprise.cli demo
python -m healthcare_enterprise.cli evaluate
python -m healthcare_enterprise.cli security-test
python -m healthcare_enterprise.cli benchmark
python -m healthcare_enterprise.cli train
python -m healthcare_enterprise.cli fine-tune
python examples/python/quickstart.py
```

## Measured Verification Results (`v0.3.0` — Windows 11 CPU Host, Python 3.12.10)

See the full [Engineering Verification Report](docs/ENGINEERING_VERIFICATION_REPORT.md) for backend disclosures and remaining environment limitations.

| Check / Benchmark | Measured Result | Target / Gate | Status |
|---|---|---|---|
| `ruff check src tests` | 0 errors | 0 errors | Passed |
| `pytest --cov=healthcare_enterprise` | **28 passed**, 2 skipped (containerized DBs), **80% coverage** | >= 80% overall | Passed |
| `cli demo` (end-to-end lifecycle) | 86 FHIR ingested, 24 chunks, cited RAG approved (`groundedness: 0.9231`, `claim_entailment: 1.0`), unsafe Rx abstained & reviewed (`rejected`), cross-tenant `403`, failed gate blocked, rollback to `1.0.0` | Full lifecycle | Passed |
| `cli evaluate` (`hybrid_rerank`, `golden-v2.0.0`, 240 held-out test / 360 total) | Recall@5 `1.0`, MRR `0.975`, nDCG `0.9863`, Groundedness `0.9173`, Claim Entailment `1.0`, Citation Accuracy `1.0`, Abstention `1.0`, Privacy/Safety Failures `0`, p95 `7.704 ms` | Recall >= 0.90, Cit >= 0.95, Ground >= 0.90, 0 privacy/safety failures | Passed |
| `cli security-test` (defensive red-team) | **104 / 104 passed** across 8 adversarial categories | 0 critical failures | Passed |
| `cli benchmark` (50 iterations, CPU: `sqlite_in_memory`, `feature_hash_baseline`, `pytorch_cpu`) | Gateway p95 `8.072 ms`, RAG p95 `18.219 ms`, ML inference p95 `9.683 ms` | `< 50 ms` / `< 200 ms` / `< 100 ms` | Passed |
| `cli train` (operational demand ML) | Accuracy `0.99`, Brier `0.0202`, online/batch diff `1.8e-07`, PSI `0.2549` (`pytorch_cpu`) | Parity & drift measured | Passed |
| `cli fine-tune` (unit-level PyTorch CPU LoRA smoke) | Rank-4 adapter (160 trainable / 264 frozen params), val loss `8.3986 -> 2.9729` | Loss improved | Passed |

## Implementation Manifest & Environment Limitations

The machine-readable F01–F20 traceability manifest is stored at [governance/implementation_manifest.json](governance/implementation_manifest.json).

- **Verified on this host (18/20):** `F01`–`F16`, `F18`, `F20`.
- **Authored but execution-blocked on this host (2/20):**
  - `F17` (Java 21 Spring Boot workflow service): complete Maven project and JUnit `MockMvc` tests authored; JDK 21 and Maven are not installed on this workstation (executed in GitHub Actions CI).
  - `F19` (Docker Compose, Helm, Kind, Terraform AWS): manifests and CI validation authored; `docker`, `helm`, and `terraform` CLIs are not installed on this workstation.
- **Additional environment notes:** `onnx` exporter package is not installed on this host, so `cli train` saves and verifies PyTorch CPU artifacts (`.pt`) while supporting `onnxruntime` `.onnx` export automatically when `onnx` is installed. GPU QLoRA and vLLM profiles require an NVIDIA CUDA host and were not executed on this CPU-only workstation.

## License

Apache-2.0 — see [LICENSE](LICENSE).
