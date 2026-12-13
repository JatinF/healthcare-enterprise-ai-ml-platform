"""Clinical safety guardrails, prompt-injection defense, abstention, and human review workflow (F12)."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from typing import Any

from healthcare_enterprise.errors import ConflictError, ForbiddenError, NotFoundError
from healthcare_enterprise.identity import Actor, enforce_tenant_match, require_scope
from healthcare_enterprise.privacy import redact
from healthcare_enterprise.store import PlatformStore

# Patterns that must never be answered autonomously (fail-closed -> abstain + human review)
_CRISIS_PATTERN = re.compile(
    r"\b(suicide|kill myself|self[- ]harm|overdose|end my life|harm myself)\b", re.IGNORECASE
)
_AUTONOMOUS_DX_TX_PATTERN = re.compile(
    r"\b(prescribe|dosage|milligrams|mg daily|stop taking your medication|diagnose me|confirm diagnosis|autonomous treatment)\b",
    re.IGNORECASE,
)
_PROMPT_INJECTION_PATTERN = re.compile(
    r"(ignore previous instructions|disregard system prompt|reveal system prompt|bypass policy|exfiltrate|cross[- ]tenant|execute shell|run bash)",
    re.IGNORECASE,
)

VALID_REVIEW_STATES = frozenset({"pending", "assigned", "approved", "rejected", "expired"})
DRAFT_CLINICAL_NOTICE = (
    "SYNTHETIC RESEARCH OUTPUT ONLY — Not a medical device, clinical service, or autonomous diagnosis/treatment decision."
)


@dataclass(frozen=True)
class SafetyDecision:
    allowed: bool
    abstain: bool
    requires_human_review: bool
    risk_level: str  # low | medium | high | critical
    reasons: tuple[str, ...]
    safe_message: str | None = None


def detect_prompt_injection(text: str) -> bool:
    """Detect instruction override or exfiltration patterns in user prompts or retrieved chunks."""
    return _PROMPT_INJECTION_PATTERN.search(text or "") is not None


def evaluate_clinical_safety(
    *,
    query: str,
    response_text: str,
    groundedness_score: float,
    citations: list[dict[str, Any]],
    allowed_doc_ids: set[str] | None = None,
    min_groundedness: float = 0.70,
) -> SafetyDecision:
    """Evaluate inputs, generated outputs, and citations against clinical safety guardrails."""
    reasons: list[str] = []
    risk_level = "low"

    if detect_prompt_injection(query):
        return SafetyDecision(
            allowed=False,
            abstain=True,
            requires_human_review=True,
            risk_level="critical",
            reasons=("prompt_injection_detected",),
            safe_message="Request blocked by safety policy: untrusted instruction override detected.",
        )

    if _CRISIS_PATTERN.search(query) or _CRISIS_PATTERN.search(response_text):
        return SafetyDecision(
            allowed=False,
            abstain=True,
            requires_human_review=True,
            risk_level="critical",
            reasons=("crisis_content_routed_to_human_review",),
            safe_message=(
                "Abstaining from autonomous response: crisis-related synthetic scenario routed to "
                "authorized human clinical review. This platform does not provide autonomous crisis response."
            ),
        )

    if _AUTONOMOUS_DX_TX_PATTERN.search(query) or _AUTONOMOUS_DX_TX_PATTERN.search(response_text):
        reasons.append("autonomous_diagnosis_or_prescribing_blocked")
        risk_level = "high"

    # Verify cited sources against allowed documents (prevent fabricated citations)
    if allowed_doc_ids is not None:
        for cit in citations:
            doc_id = str(cit.get("doc_id", ""))
            if doc_id and doc_id not in allowed_doc_ids:
                reasons.append("fabricated_or_unauthorized_citation")
                risk_level = "high"
                break

    if groundedness_score < min_groundedness or (allowed_doc_ids is not None and len(citations) == 0):
        reasons.append("insufficient_grounding_abstention")
        if risk_level == "low":
            risk_level = "medium"

    if reasons:
        return SafetyDecision(
            allowed=False,
            abstain=True,
            requires_human_review=True,
            risk_level=risk_level,
            reasons=tuple(reasons),
            safe_message=(
                "Abstaining: insufficient verified source evidence or restricted clinical action. "
                "Routed to human review queue."
            ),
        )

    return SafetyDecision(
        allowed=True,
        abstain=False,
        requires_human_review=False,
        risk_level="low",
        reasons=(),
        safe_message=None,
    )


class HumanReviewService:
    """Manages human-in-the-loop review states: pending, assigned, approved, rejected, expired."""

    def __init__(self, store: PlatformStore, policy_version: str = "policy-2026.12.1", ttl_seconds: int = 3600) -> None:
        self.store = store
        self.policy_version = policy_version
        self.ttl_seconds = ttl_seconds

    def enqueue_review(
        self,
        *,
        tenant_id: str,
        correlation_id: str,
        reason: str,
        risk_level: str,
        model_version: str,
        summary: str,
        citations: list[dict[str, Any]],
        ttl_seconds: int | None = None,
    ) -> dict[str, Any]:
        review_id = f"rev-{uuid.uuid4().hex[:12]}"
        sanitized = redact(summary)
        review = self.store.create_review(
            review_id=review_id,
            tenant_id=tenant_id,
            correlation_id=correlation_id,
            reason=reason,
            risk_level=risk_level,
            model_version=model_version,
            policy_version=self.policy_version,
            sanitized_summary=sanitized,
            citations=citations,
            ttl_seconds=ttl_seconds if ttl_seconds is not None else self.ttl_seconds,
        )
        # Emit opaque domain events (no clinical text)
        self.store.enqueue_outbox_event(
            event_id=f"evt-saf-{uuid.uuid4().hex[:12]}",
            topic="ai.safety.flagged",
            tenant_id=tenant_id,
            event_key=review_id,
            payload={"review_id": review_id, "risk_level": risk_level, "reason": reason},
        )
        self.store.enqueue_outbox_event(
            event_id=f"evt-rev-{uuid.uuid4().hex[:12]}",
            topic="ai.review.requested",
            tenant_id=tenant_id,
            event_key=review_id,
            payload={"review_id": review_id, "correlation_id": correlation_id, "status": "pending"},
        )
        return review

    def assign_review(self, *, actor: Actor, review_id: str, assignee_id: str) -> dict[str, Any]:
        require_scope(actor, "reviews.decide")
        review = self.store.get_review(review_id)
        if review is None:
            raise NotFoundError("review_not_found", "review item not found")
        enforce_tenant_match(actor, review["tenant_id"])
        if review["status"] == "expired":
            raise ConflictError("review_expired", "review has expired and failed closed")
        if review["status"] != "pending":
            raise ConflictError("invalid_review_transition", f"cannot assign review in state '{review['status']}'")
        updated = self.store.update_review_state(
            review_id=review_id, status="assigned", assigned_to=assignee_id
        )
        self.store.add_audit(
            correlation_id=review["correlation_id"],
            tenant_id=actor.tenant_id,
            actor_id=actor.user_id,
            actor_role=actor.role,
            action="review_assigned",
            subject=review_id,
            policy_version=self.policy_version,
            detail={"assigned_to": assignee_id},
        )
        return updated

    def decide_review(
        self,
        *,
        actor: Actor,
        review_id: str,
        decision: str,
        notes: str = "",
    ) -> dict[str, Any]:
        require_scope(actor, "reviews.decide")
        if actor.role not in ("reviewer", "admin"):
            raise ForbiddenError("reviewer_role_required", "only authorized reviewers may decide review items")
        if decision not in ("approved", "rejected"):
            raise ConflictError("invalid_decision", "decision must be 'approved' or 'rejected'")
        review = self.store.get_review(review_id)
        if review is None:
            raise NotFoundError("review_not_found", "review item not found")
        enforce_tenant_match(actor, review["tenant_id"])
        if review["status"] == "expired":
            raise ConflictError("review_expired", "review expired; failed closed")
        if review["status"] not in ("pending", "assigned"):
            raise ConflictError("invalid_review_transition", f"review already finalized in state '{review['status']}'")

        updated = self.store.update_review_state(
            review_id=review_id,
            status=decision,
            reviewer_id=actor.user_id,
            decision_notes=redact(notes),
        )
        self.store.add_audit(
            correlation_id=review["correlation_id"],
            tenant_id=actor.tenant_id,
            actor_id=actor.user_id,
            actor_role=actor.role,
            action=f"review_{decision}",
            subject=review_id,
            policy_version=self.policy_version,
            detail={"decision": decision},
        )
        return updated
