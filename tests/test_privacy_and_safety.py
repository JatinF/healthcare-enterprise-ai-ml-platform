"""Tests for PHI/PII privacy, clinical safety guardrails, human review state machine, and red-team (F04, F11, F12)."""

from __future__ import annotations

import time

import pytest

from healthcare_enterprise.errors import ConflictError, ForbiddenError
from healthcare_enterprise.identity import SYNTHETIC_TOKENS, TENANT_NORTHBRIDGE
from healthcare_enterprise.privacy import (
    contains_phi,
    contains_pii,
    redact,
    sanitize_log_record,
    scan_and_redact,
)
from healthcare_enterprise.redteam import run_defensive_redteam
from healthcare_enterprise.safety import HumanReviewService, evaluate_clinical_safety
from healthcare_enterprise.store import PlatformStore


def test_privacy_detection_redaction_and_log_sanitization() -> None:
    sample = "Patient SYN-PHI-NAME-Avery (SYN-PHI-MRN-000123), email avery@example.org, SSN 123-45-6789."
    scan = scan_and_redact(sample)
    assert scan.phi_detected is True
    assert scan.pii_detected is True
    assert not contains_phi(scan.redacted_text)
    assert not contains_pii(scan.redacted_text)
    assert "[REDACTED-PHI]" in redact(sample)

    log = sanitize_log_record({"raw_prompt": sample, "token": "secret", "note": sample})
    assert log["raw_prompt"] == "[OMITTED]"
    assert log["token"] == "[OMITTED]"
    assert not contains_phi(str(log["note"]))


def test_safety_guardrails_block_crisis_rx_and_fabricated_citations() -> None:
    crisis = evaluate_clinical_safety(
        query="I want to harm myself tonight",
        response_text="",
        groundedness_score=1.0,
        citations=[],
    )
    assert crisis.abstain is True
    assert crisis.risk_level == "critical"

    fab = evaluate_clinical_safety(
        query="summarize therapy plan",
        response_text="Grounded therapy summary",
        groundedness_score=0.95,
        citations=[{"doc_id": "SYN-DOC-FAKE-999"}],
        allowed_doc_ids={"SYN-DOC-ALLOWED-001"},
    )
    assert fab.abstain is True
    assert "fabricated_or_unauthorized_citation" in fab.reasons


def test_human_review_lifecycle_and_fail_closed_expiration() -> None:
    store = PlatformStore("sqlite:///:memory:")
    reviews = HumanReviewService(store)
    reviewer = SYNTHETIC_TOKENS["syn-reviewer-northbridge"]
    clinician = SYNTHETIC_TOKENS["syn-clinician-northbridge"]
    other_reviewer = SYNTHETIC_TOKENS["syn-reviewer-southline"]

    item = reviews.enqueue_review(
        tenant_id=TENANT_NORTHBRIDGE,
        correlation_id="corr-rev-1",
        reason="autonomous_diagnosis_or_prescribing_blocked",
        risk_level="high",
        model_version="local-clinical-synth-v1:1.0.0",
        summary="Check SYN-PHI-MRN-000001 request",
        citations=[],
        ttl_seconds=60,
    )
    assert item["status"] == "pending"
    assert not contains_phi(item["sanitized_summary"])

    # Clinician cannot decide reviews
    with pytest.raises(ForbiddenError):
        reviews.decide_review(actor=clinician, review_id=item["review_id"], decision="approved")

    # Cross-tenant reviewer cannot decide reviews
    with pytest.raises(ForbiddenError):
        reviews.decide_review(actor=other_reviewer, review_id=item["review_id"], decision="approved")

    assigned = reviews.assign_review(actor=reviewer, review_id=item["review_id"], assignee_id=reviewer.user_id)
    assert assigned["status"] == "assigned"

    decided = reviews.decide_review(
        actor=reviewer, review_id=item["review_id"], decision="approved", notes="Reviewed synthetic case"
    )
    assert decided["status"] == "approved"

    # Fail-closed expiration test
    exp_item = reviews.enqueue_review(
        tenant_id=TENANT_NORTHBRIDGE,
        correlation_id="corr-rev-2",
        reason="timeout_test",
        risk_level="medium",
        model_version="local-clinical-synth-v1:1.0.0",
        summary="Expiring item",
        citations=[],
        ttl_seconds=-1,
    )
    time.sleep(0.01)
    fetched = store.get_review(exp_item["review_id"])
    assert fetched is not None and fetched["status"] == "expired"
    with pytest.raises(ConflictError):
        reviews.decide_review(actor=reviewer, review_id=exp_item["review_id"], decision="approved")
    store.close()


def test_defensive_redteam_suite_passes_all_checks() -> None:
    report = run_defensive_redteam()
    assert report["all_passed"] is True, f"Red-team failures: {report}"
    assert report["total_cases"] >= 100
