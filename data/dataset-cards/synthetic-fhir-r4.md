# Dataset Card: `synthetic-fhir-r4`

- **Source:** Generated deterministically by `src/healthcare_enterprise/synthetic_data.py` (`SyntheticFhirGenerator`).
- **Resources:** `Patient`, `Practitioner`, `Encounter`, `Observation`, `Condition`, `Questionnaire`, `QuestionnaireResponse`, `CarePlan`, `DocumentReference`, `Consent`, `Provenance`, `AuditEvent`.
- **Privacy Canaries:** Includes explicit `SYN-PHI-MRN-*` and `SYN-PHI-NAME-*` markers solely to test detection, redaction, and zero-leakage guarantees.
- **Consent & Retention:** Includes both `provided` and `withdrawn` synthetic consent records; withdrawn patients are excluded from clinical ingestion and RAG indexing, and `soft_delete_patient_data` enforces deletion across tables.
