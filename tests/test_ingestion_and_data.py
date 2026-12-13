"""Tests for synthetic FHIR R4 generator, validation, consent, dedup, quarantine/replay, and lineage (F02, F03, F16)."""

from __future__ import annotations

from healthcare_enterprise.identity import TENANT_NORTHBRIDGE
from healthcare_enterprise.ingestion import FhirIngestionService, validate_fhir_bundle
from healthcare_enterprise.store import PlatformStore
from healthcare_enterprise.synthetic_data import (
    DEFAULT_PROFILE,
    SUPPORTED_FHIR_TYPES,
    SyntheticFhirGenerator,
)


def test_synthetic_generator_repeatable_checksum_and_all_12_resource_types() -> None:
    b1 = SyntheticFhirGenerator(TENANT_NORTHBRIDGE, seed=123).generate_bundle(DEFAULT_PROFILE)
    b2 = SyntheticFhirGenerator(TENANT_NORTHBRIDGE, seed=123).generate_bundle(DEFAULT_PROFILE)
    assert b1["meta"]["checksum"] == b2["meta"]["checksum"]
    assert validate_fhir_bundle(b1) == []

    present_types = {entry["resource"]["resourceType"] for entry in b1["entry"]}
    assert present_types == SUPPORTED_FHIR_TYPES


def test_ingestion_consent_dedup_lineage_and_deletion() -> None:
    store = PlatformStore("sqlite:///:memory:")
    svc = FhirIngestionService(store)
    bundle = SyntheticFhirGenerator(TENANT_NORTHBRIDGE, seed=42).generate_bundle(DEFAULT_PROFILE)

    r1 = svc.ingest_bundle(
        tenant_id=TENANT_NORTHBRIDGE, actor_id="SYN-MLE-001", actor_role="ml_engineer", bundle=bundle
    )
    assert r1.accepted > 0
    assert r1.quarantined == 0
    assert r1.consent_blocked > 0  # withdrawn synthetic patients are blocked

    # Second ingestion of identical bundle is deduplicated
    r2 = svc.ingest_bundle(
        tenant_id=TENANT_NORTHBRIDGE, actor_id="SYN-MLE-001", actor_role="ml_engineer", bundle=bundle
    )
    assert r2.accepted == 0
    assert r2.duplicates == r1.accepted

    lineage = store.list_dataset_lineage(TENANT_NORTHBRIDGE)
    assert len(lineage) >= 1
    assert lineage[0]["checksum"] == r1.checksum

    # Soft delete a patient and verify removal
    patients = store.list_fhir_resources(TENANT_NORTHBRIDGE, resource_type="Patient")
    assert len(patients) > 0
    deleted = store.soft_delete_patient_data(TENANT_NORTHBRIDGE, patients[0]["patient_id"])
    assert deleted > 0
    store.close()


def test_invalid_bundle_quarantine_and_replay() -> None:
    store = PlatformStore("sqlite:///:memory:")
    svc = FhirIngestionService(store)

    invalid_bundle = {
        "resourceType": "Bundle",
        "id": "SYN-BAD-001",
        "entry": [{"resource": {"resourceType": "Patient", "id": "BAD-ID"}}],
    }
    bad_report = svc.ingest_bundle(
        tenant_id=TENANT_NORTHBRIDGE, actor_id="SYN-MLE-001", actor_role="ml_engineer", bundle=invalid_bundle
    )
    assert bad_report.quarantined == 1
    assert len(bad_report.errors) >= 1

    quarantined = store.get_quarantined_bundles(TENANT_NORTHBRIDGE)
    assert len(quarantined) == 1

    valid_bundle = SyntheticFhirGenerator(TENANT_NORTHBRIDGE, seed=99).generate_bundle(DEFAULT_PROFILE)
    replayed = svc.replay_quarantine(
        tenant_id=TENANT_NORTHBRIDGE,
        actor_id="SYN-MLE-001",
        actor_role="ml_engineer",
        quarantine_id=quarantined[0]["quarantine_id"],
        repaired_bundle=valid_bundle,
    )
    assert replayed.quarantined == 0
    assert replayed.accepted > 0
    assert store.get_quarantined_bundles(TENANT_NORTHBRIDGE, only_unreplayed=True) == []
    store.close()
