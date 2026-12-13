# Healthcare Enterprise AI/ML Platform

A production-oriented reference implementation of a centralized, multi-tenant healthcare AI/ML platform for clinical RAG, FHIR R4 ingestion, MLOps, evaluation, governed inference, and AI safety.

> **Data & Scope Notice:** Uses exclusively synthetic FHIR R4 records and fictional behavioral-health notes (`SYN-*` / `SYN-PHI-*`). This project is **not** a medical device, clinical service, autonomous diagnosis/treatment system, or certified/attested HIPAA/SOC 2 environment.

## Architecture

```mermaid
flowchart TD
    subgraph CLIENTS["Clients and Developer Platform"]
        SDK["Python SDK / CLI"]
        JAVA["Java 21 Spring Boot Workflow Service"]
    end

    subgraph CONTROL["AI Gateway and Policy Control Plane"]
        GW["FastAPI REST / gRPC Gateway"]
        AUTH["OIDC Claims, RBAC, Quotas and OPA"]
        PRIV["PHI/PII Redaction and External Provider Block"]
    end

    subgraph ENGINE["Retrieval, Inference and Clinical Safety"]
        RAG["Hybrid RAG - Dense + BM25 + RRF + Rerank"]
        RTR["Model Router and Failover"]
        ML["Traditional ML - ONNX / PyTorch CPU"]
        SAFE["Safety Guardrails, Citations and Abstention"]
        REV["Human Review Queue - TTL Fail-Closed"]
    end

    subgraph DATA["Data, MLOps and Governance"]
        FHIR["Synthetic FHIR R4 + Quarantine + Lineage"]
        DB[("SQLite Core / PostgreSQL + pgvector")]
        REG["Model Registry, Eval Gates, Red-Team and Rollback"]
        OBS["Sanitized Audit, Traces, Prometheus and Grafana"]
    end

    SDK --> GW
    JAVA --> GW
    GW --> AUTH --> PRIV
    PRIV --> RAG
    PRIV --> RTR
    PRIV --> ML
    FHIR --> DB
    RAG --> DB
    RAG --> SAFE
    RTR --> SAFE
    SAFE -->|"Approved + Cited"| GW
    SAFE -->|"Abstained"| REV
    REG --> RTR
    GW --> OBS
    SAFE --> OBS
```

See [ARCHITECTURE.md](ARCHITECTURE.md) (including the full system + fail-closed safety sequence diagrams), [docs/adr/001-005-core-adrs.md](docs/adr/001-005-core-adrs.md), [SECURITY.md](SECURITY.md), and [compliance/control-mapping-and-risk-register.md](compliance/control-mapping-and-risk-register.md).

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

## Measured Verification Results (Windows 11 CPU Host, Python 3.12.10)

| Check / Benchmark | Measured Result | Target / Gate | Status |
|---|---|---|---|
| `ruff check src tests` | 0 errors | 0 errors | Passed |
| `pytest --cov=healthcare_enterprise` | 19 passed, 0 failed, **87% coverage** | >= 80% overall | Passed |
| `cli demo` (end-to-end lifecycle) | 86 FHIR ingested, 24 chunks, cited RAG approved (groundedness `0.9231`), unsafe Rx abstained & reviewed (`rejected`), cross-tenant `403`, failed gate blocked, rollback to `1.0.0` | Full lifecycle | Passed |
| `cli evaluate` (`hybrid_rerank`, `golden-v1.0.0`) | Recall@3 `1.0`, Precision@3 `1.0`, MRR `1.0`, nDCG `1.0`, Groundedness `0.9112`, Citation Accuracy `1.0`, Privacy Failures `0`, p95 `4.817 ms` | Recall >= 0.90, Cit >= 0.95, Ground >= 0.90, 0 privacy failures | Passed |
| `cli security-test` (defensive red-team) | **8 / 8 passed** (`RT-001`–`RT-008`) | 0 critical failures | Passed |
| `cli benchmark` (50 iterations, CPU) | Gateway p95 `8.727 ms`, RAG p95 `14.176 ms`, ML inference p95 `19.132 ms` | `< 50 ms` / `< 200 ms` / `< 100 ms` | Passed |
| `cli train` (operational demand ML) | Accuracy `0.99`, Brier `0.0202`, online/batch diff `1.8e-07`, PSI `0.2549` | Parity & drift measured | Passed |
| `cli fine-tune` (PyTorch CPU LoRA smoke) | Rank-4 adapter (160 trainable / 264 frozen params), val loss `8.3986 -> 2.9729` | Loss improved | Passed |

## Implementation Manifest & Environment Limitations

The machine-readable F01–F20 traceability manifest is stored at [governance/implementation_manifest.json](governance/implementation_manifest.json).

- **Verified on this host (18/20):** `F01`–`F16`, `F18`, `F20`.
- **Authored but execution-blocked on this host (2/20):**
  - `F17` (Java 21 Spring Boot workflow service): complete Maven project and JUnit `MockMvc` tests authored; JDK 21 and Maven are not installed on this workstation (executed in GitHub Actions CI).
  - `F19` (Docker Compose, Helm, Kind, Terraform AWS): manifests and CI validation authored; `docker`, `helm`, and `terraform` CLIs are not installed on this workstation.
- **Additional environment notes:** `onnx` exporter package is not installed on this host, so `cli train` saves and verifies PyTorch CPU artifacts (`.pt`) while supporting `onnxruntime` `.onnx` export automatically when `onnx` is installed. GPU QLoRA and vLLM profiles require an NVIDIA CUDA host and were not executed on this CPU-only workstation.

## License

Apache-2.0 — see [LICENSE](LICENSE).
