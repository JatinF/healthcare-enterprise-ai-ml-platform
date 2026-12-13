# Incident Response, Model Rollback & Recovery Runbook

## 1. Emergency Kill-Switch (Immediate Containment)
If a model or tenant exhibits safety regressions or abnormal privacy alerts:
1. Call `POST /v1/control/disable` with `release_approver` or `admin` credentials:
   ```json
   {"scope_type": "model", "scope_id": "local-clinical-synth-v1", "disabled": true, "reason": "safety incident"}
   ```
2. Verify affected requests immediately return HTTP `503 service_disabled`.

## 2. Model Rollback
1. Invoke `ModelGovernanceService.rollback_model(actor=approver, model_id=..., restore_version=..., reason=...)`.
2. Confirm the previous known-good version is marked `active` and the regressed version is marked `rolled_back` in `model_registry` and `audit_log`.

## 3. Recovery Objectives (Design Targets)
- **RTO Target:** 30 minutes (redeploy pinned immutable container tag via Helm/Argo CD).
- **RPO Target:** 5 minutes (PostgreSQL WAL archiving / point-in-time recovery in production AWS profile).
- *Note:* RTO/RPO are architectural design objectives and have not been validated against a live AWS cluster on this host.
