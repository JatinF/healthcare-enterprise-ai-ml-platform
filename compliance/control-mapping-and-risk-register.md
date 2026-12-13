# Compliance Control Mapping & NIST AI RMF Alignment

> **Important:** These mappings document architectural alignment using synthetic data only. They do **not** constitute HIPAA certification, SOC 2 attestation, or clinical validation.

## HIPAA Security Rule-Aligned Controls

| Safeguard | Control Objective | Platform Implementation |
|---|---|---|
| Access Control (§164.312(a)(1)) | Unique user ID, least privilege, tenant isolation | `identity.py` RBAC scopes, claim-derived `tenant_id`, OPA `platform.rego` |
| Audit Controls (§164.312(b)) | Record and examine activity in systems handling PHI | `store.py` `audit_log` with correlation IDs and sanitized payloads |
| Integrity (§164.312(c)(1)) | Protect ePHI from improper alteration | FHIR validation, SHA-256 dataset checksums, quarantine/replay |
| Transmission Security (§164.312(e)(1)) | Prevent unauthorized external transmission | Fail-closed external provider PHI block (`model_router.py`), KMS/TLS in Terraform/Helm |

## SOC 2 Trust Services Criteria-Aligned Controls

| Criteria | Platform Control | Evidence |
|---|---|---|
| CC6.1 (Logical Access) | Authenticated endpoints, RBAC, protected `/metrics` | `tests/test_gateway.py` |
| CC7.2 (System Monitoring) | Prometheus metrics, alert rules, Grafana dashboard, traces | `observability/` |
| CC8.1 (Change Management) | CI quality/safety gates, role-separated model promotion, rollback | `.github/workflows/ci.yml`, `ml_pipeline.py` |

## NIST AI RMF-Aligned Risk Register

| Risk ID | Function | Risk Description | Mitigation | Residual Status |
|---|---|---|---|---|
| AIR-01 | GOVERN | Unapproved model deployed with safety regression | Mandatory eval gate + `release_approver` role + rollback | Mitigated in CI/runtime |
| AIR-02 | MAP | Synthetic PHI sent to disallowed external LLM | Pre-routing privacy scan + fail-closed `403` block | Mitigated in `model_router.py` |
| AIR-03 | MEASURE | Hallucinated citations or ungrounded clinical claims | Citation doc-ID verification + groundedness threshold + abstention | Mitigated in `rag.py` & `safety.py` |
| AIR-04 | MANAGE | Autonomous crisis/prescribing advice | Pattern guardrails + fail-closed human review queue with TTL | Mitigated in `safety.py` |
