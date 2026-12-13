"""FHIR R4 Bundle validation, consent enforcement, quarantine/replay, and dataset lineage (F02, F16)."""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass
from typing import Any

from healthcare_enterprise.store import PlatformStore
from healthcare_enterprise.synthetic_data import SUPPORTED_FHIR_TYPES, compute_checksum


@dataclass
class IngestionReport:
    bundle_id: str
    tenant_id: str
    accepted: int
    duplicates: int
    quarantined: int
    consent_blocked: int
    dataset_version: str
    checksum: str
    errors: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "bundle_id": self.bundle_id,
            "tenant_id": self.tenant_id,
            "accepted": self.accepted,
            "duplicates": self.duplicates,
            "quarantined": self.quarantined,
            "consent_blocked": self.consent_blocked,
            "dataset_version": self.dataset_version,
            "checksum": self.checksum,
            "errors": self.errors,
        }


def validate_fhir_resource(resource: dict[str, Any]) -> list[str]:
    """Validate a single synthetic FHIR R4 resource."""
    errors: list[str] = []
    if not isinstance(resource, dict):
        return ["resource must be a JSON object"]
    rtype = resource.get("resourceType")
    if rtype not in SUPPORTED_FHIR_TYPES:
        errors.append(f"unsupported resourceType: {rtype}")
        return errors
    rid = resource.get("id")
    if not isinstance(rid, str) or not rid.startswith("SYN-"):
        errors.append(f"{rtype}.id must be a synthetic ID prefixed with SYN-")

    if rtype == "Patient":
        if not resource.get("name"):
            errors.append("Patient.name is required")
        if resource.get("gender") not in ("male", "female", "nonbinary", "other", "unknown"):
            errors.append("Patient.gender is invalid")
    elif rtype in ("Encounter", "Observation", "Condition", "CarePlan", "DocumentReference", "QuestionnaireResponse"):
        ref = (resource.get("subject") or {}).get("reference", "")
        if not isinstance(ref, str) or not ref.startswith("Patient/SYN-"):
            errors.append(f"{rtype}.subject.reference must reference Patient/SYN-*")
    elif rtype == "Consent":
        ref = (resource.get("patient") or {}).get("reference", "")
        if not isinstance(ref, str) or not ref.startswith("Patient/SYN-"):
            errors.append("Consent.patient.reference must reference Patient/SYN-*")
    elif rtype == "DocumentReference":
        content = resource.get("content") or []
        if not content:
            errors.append("DocumentReference.content is required")
    return errors


def validate_fhir_bundle(bundle: dict[str, Any]) -> list[str]:
    """Validate a FHIR R4 Bundle envelope and all entries."""
    errors: list[str] = []
    if not isinstance(bundle, dict):
        return ["bundle must be a JSON object"]
    if bundle.get("resourceType") != "Bundle":
        errors.append("resourceType must be Bundle")
    if not isinstance(bundle.get("id"), str) or not bundle["id"].strip():
        errors.append("Bundle.id is required")
    entries = bundle.get("entry")
    if not isinstance(entries, list) or len(entries) == 0:
        errors.append("Bundle.entry must be a non-empty list")
        return errors
    for idx, entry in enumerate(entries):
        res = entry.get("resource") if isinstance(entry, dict) else None
        if not isinstance(res, dict):
            errors.append(f"entry[{idx}].resource is missing or not an object")
            continue
        for err in validate_fhir_resource(res):
            errors.append(f"entry[{idx}] ({res.get('resourceType', 'unknown')}): {err}")
    return errors


def _extract_patient_id(resource: dict[str, Any]) -> str | None:
    rtype = resource.get("resourceType")
    if rtype == "Patient":
        return str(resource.get("id"))
    for key in ("subject", "patient"):
        ref = (resource.get(key) or {}).get("reference")
        if isinstance(ref, str) and ref.startswith("Patient/"):
            return ref.split("/", 1)[1]
    return None


def _resource_dedup_hash(tenant_id: str, resource: dict[str, Any]) -> str:
    raw = json.dumps({"tenant_id": tenant_id, "resource": resource}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class FhirIngestionService:
    """Validates, deduplicates, quarantines, and ingests synthetic FHIR R4 bundles with lineage."""

    def __init__(self, store: PlatformStore, policy_version: str = "policy-2026.12.1") -> None:
        self.store = store
        self.policy_version = policy_version

    def ingest_bundle(
        self,
        *,
        tenant_id: str,
        actor_id: str,
        actor_role: str,
        bundle: dict[str, Any],
        correlation_id: str | None = None,
        dataset_id: str = "synthetic-fhir-corpus",
    ) -> IngestionReport:
        corr_id = correlation_id or f"corr-{uuid.uuid4().hex[:12]}"
        bundle_id = str(bundle.get("id", f"unknown-{uuid.uuid4().hex[:8]}"))
        errors = validate_fhir_bundle(bundle)
        checksum = compute_checksum(bundle)
        dataset_version = f"v-{checksum[:12]}"

        if errors:
            quarantine_id = f"quar-{uuid.uuid4().hex[:12]}"
            self.store.quarantine_bundle(
                quarantine_id=quarantine_id,
                tenant_id=tenant_id,
                bundle_id=bundle_id,
                errors=errors,
                payload=bundle,
            )
            self.store.add_audit(
                correlation_id=corr_id,
                tenant_id=tenant_id,
                actor_id=actor_id,
                actor_role=actor_role,
                action="fhir_bundle_quarantined",
                subject=bundle_id,
                policy_version=self.policy_version,
                detail={"quarantine_id": quarantine_id, "error_count": len(errors)},
            )
            return IngestionReport(
                bundle_id=bundle_id,
                tenant_id=tenant_id,
                accepted=0,
                duplicates=0,
                quarantined=1,
                consent_blocked=0,
                dataset_version=dataset_version,
                checksum=checksum,
                errors=errors,
            )

        # Pass 1: collect Consent map per patient
        consent_map: dict[str, str] = {}
        for entry in bundle["entry"]:
            res = entry["resource"]
            if res.get("resourceType") == "Consent":
                pid = _extract_patient_id(res)
                if pid:
                    provision_type = (res.get("provision") or {}).get("type", "permit")
                    status = "provided" if res.get("status") == "active" and provision_type == "permit" else "withdrawn"
                    consent_map[pid] = status

        accepted = 0
        duplicates = 0
        consent_blocked = 0
        ingested_ids: list[str] = []

        for entry in bundle["entry"]:
            res = entry["resource"]
            rtype = res["resourceType"]
            rid = res["id"]
            pid = _extract_patient_id(res)
            consent_status = consent_map.get(pid, "provided") if pid else "provided"

            # Block non-Consent clinical records if patient withdrew consent
            if consent_status != "provided" and rtype not in ("Consent", "Provenance", "AuditEvent"):
                consent_blocked += 1
                continue

            dedup_hash = _resource_dedup_hash(tenant_id, res)
            inserted = self.store.upsert_fhir_resource(
                tenant_id=tenant_id,
                resource_id=rid,
                resource_type=rtype,
                patient_id=pid,
                consent_status=consent_status,
                data_use="treatment",
                dedup_hash=dedup_hash,
                payload=res,
                provenance={
                    "bundle_id": bundle_id,
                    "dataset_version": dataset_version,
                    "actor_id": actor_id,
                },
            )
            if inserted:
                accepted += 1
                ingested_ids.append(rid)
            else:
                duplicates += 1

        # Record dataset lineage (OpenLineage / DVC aligned)
        self.store.record_dataset_lineage(
            dataset_id=dataset_id,
            version=dataset_version,
            tenant_id=tenant_id,
            schema_version=str((bundle.get("meta") or {}).get("schema_version", "fhir-r4-synthetic-1.0")),
            checksum=checksum,
            record_count=accepted,
            consent_metadata={
                "patients_with_consent": sum(1 for v in consent_map.values() if v == "provided"),
                "patients_withdrawn": sum(1 for v in consent_map.values() if v != "provided"),
                "consent_blocked_records": consent_blocked,
            },
            manifest={
                "bundle_id": bundle_id,
                "accepted": accepted,
                "duplicates": duplicates,
                "policy_version": self.policy_version,
            },
        )

        # Emit opaque domain events (never raw clinical text)
        self.store.enqueue_outbox_event(
            event_id=f"evt-ing-{uuid.uuid4().hex[:12]}",
            topic="healthcare.events.ingested",
            tenant_id=tenant_id,
            event_key=bundle_id,
            payload={
                "bundle_id": bundle_id,
                "dataset_version": dataset_version,
                "accepted_count": accepted,
                "resource_refs": ingested_ids[:25],
            },
        )
        if accepted > 0:
            self.store.enqueue_outbox_event(
                event_id=f"evt-emb-{uuid.uuid4().hex[:12]}",
                topic="ai.embeddings.requested",
                tenant_id=tenant_id,
                event_key=dataset_version,
                payload={
                    "dataset_id": dataset_id,
                    "dataset_version": dataset_version,
                    "resource_count": accepted,
                },
            )

        self.store.add_audit(
            correlation_id=corr_id,
            tenant_id=tenant_id,
            actor_id=actor_id,
            actor_role=actor_role,
            action="fhir_bundle_ingested",
            subject=bundle_id,
            policy_version=self.policy_version,
            detail={
                "dataset_version": dataset_version,
                "accepted": accepted,
                "duplicates": duplicates,
                "consent_blocked": consent_blocked,
            },
        )

        return IngestionReport(
            bundle_id=bundle_id,
            tenant_id=tenant_id,
            accepted=accepted,
            duplicates=duplicates,
            quarantined=0,
            consent_blocked=consent_blocked,
            dataset_version=dataset_version,
            checksum=checksum,
            errors=[],
        )

    def replay_quarantine(
        self,
        *,
        tenant_id: str,
        actor_id: str,
        actor_role: str,
        quarantine_id: str,
        repaired_bundle: dict[str, Any] | None = None,
    ) -> IngestionReport:
        """Replay a quarantined bundle (optionally repaired) and mark it replayed on success."""
        items = self.store.get_quarantined_bundles(tenant_id, only_unreplayed=True)
        target = next((item for item in items if item["quarantine_id"] == quarantine_id), None)
        if target is None:
            raise ValueError(f"quarantine record {quarantine_id} not found for tenant {tenant_id}")
        bundle = repaired_bundle if repaired_bundle is not None else target["payload"]
        report = self.ingest_bundle(
            tenant_id=tenant_id,
            actor_id=actor_id,
            actor_role=actor_role,
            bundle=bundle,
        )
        if report.quarantined == 0:
            self.store.mark_quarantine_replayed(quarantine_id)
        return report
