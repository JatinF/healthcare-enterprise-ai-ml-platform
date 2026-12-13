# Architecture Decision Records (ADRs)

## ADR-001: Centralized Platform vs. Per-Team Deployment
- **Context:** Multiple clinical research and ML teams need RAG, inference, privacy filtering, and audit logging.
- **Alternatives:** Per-team independent gateways; shared library only; centralized platform gateway.
- **Decision:** Centralized AI gateway + shared RAG + control plane with multi-tenant isolation.
- **Consequences:** Uniform privacy/safety enforcement and audit evidence; requires strict tenant isolation and per-tenant quotas to prevent noisy-neighbor impact.

## ADR-002: CPU-First Vertical Slice with Optional Profiles
- **Context:** Enterprise stacks often fail local verification when GPU/cloud infrastructure is unavailable.
- **Alternatives:** Require cloud/GPU for all runs; mock everything; CPU-first executable core with separate `mlops`, `gpu`, `k8s`, and `aws` profiles.
- **Decision:** Ship a 100% executable CPU-first core (`SQLite` + `FastAPI` + `PyTorch CPU` + `ONNX Runtime`) with schema parity for PostgreSQL/pgvector, Docker Compose, Helm, and Terraform.
- **Consequences:** Every core control is tested on CPU CI; GPU QLoRA and AWS EKS remain cleanly isolated and honestly marked when unexecuted.

## ADR-003: Pre-Retrieval Authorization & Hybrid RAG (Dense + BM25 + RRF + Rerank)
- **Context:** Post-retrieval filtering risks leaking document existence and wasting top-K slots; single-mode retrieval misses exact clinical codes or paraphrases.
- **Alternatives:** Dense-only; BM25-only; hybrid with RRF + reranking.
- **Decision:** Filter by tenant, consent, deletion, and RBAC *before* scoring; fuse dense cosine and BM25 via RRF and apply deterministic reranking plus citation verification.
- **Consequences:** Zero cross-tenant leakage in retrieval; strong recall and citation accuracy on synthetic clinical fixtures.

## ADR-004: Fail-Closed Clinical Safety & Human Review State Machine
- **Context:** Generative models can hallucinate citations or generate unsafe clinical/crisis directives.
- **Alternatives:** Best-effort disclaimers; autonomous answers with post-hoc logging; fail-closed abstention + TTL-bounded human review queue.
- **Decision:** Block autonomous diagnosis, prescribing, crisis directives, prompt injection, and ungrounded answers; route to `pending -> assigned -> approved/rejected/expired` human review.
- **Consequences:** Eliminates autonomous clinical actions; requires reviewer SLA monitoring to prevent excessive expirations.

## ADR-005: Model Governance, Role Separation & Rollback
- **Context:** Unreviewed model promotions can introduce privacy or safety regressions.
- **Alternatives:** Self-service promotion by training engineer; automated promotion only; evaluation gate + role-separated `release_approver` promotion + instant rollback.
- **Decision:** Require `gate_passed == true` (groundedness >= 0.90, citation accuracy >= 0.95, 0 privacy/safety failures) and distinct `release_approver` role for promotion; support one-step rollback and emergency kill-switches.
- **Consequences:** Strong auditability and blast-radius control; minor operational overhead for approvals.
