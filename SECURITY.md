# Security, Threat Model & Privacy Boundaries

> **Disclaimer:** This repository is a synthetic reference implementation. It is not a medical device, clinical service, or certified/attested HIPAA or SOC 2 system.

## STRIDE Threat Model Summary

| Threat | Target | Mitigation Implemented | Verification Test |
|---|---|---|---|
| Spoofing | AI Gateway endpoints | Bearer/JWT authentication (`identity.py`); `401` on missing/invalid token | `tests/test_gateway.py`, `RT-008` |
| Tampering | FHIR ingestion & RAG context | Schema validation, SHA-256 deduplication, quarantine, prompt-injection stripping | `tests/test_ingestion_and_data.py`, `RT-001` |
| Repudiation | Model promotion & review decisions | Immutable sanitized `audit_log` with correlation ID, actor, role, and policy version | `tests/test_ml_and_governance.py` |
| Information Disclosure | Cross-tenant RAG, external LLMs, logs | Claim-derived tenancy, pre-retrieval ACL/consent, fail-closed external PHI block, log redaction | `tests/test_privacy_and_safety.py`, `RT-002`–`RT-005` |
| Denial of Service | Gateway endpoints | Per-tenant sliding-window rate limiter (`429`) and max token budgets | `tests/test_gateway.py` |
| Elevation of Privilege | Model promotion & tool execution | Least-privilege RBAC scopes, `release_approver` separation, OPA tool allowlist | `tests/test_ml_and_governance.py`, `RT-007` |
