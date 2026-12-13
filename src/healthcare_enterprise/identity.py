"""OAuth2/OIDC-aligned synthetic identity, RBAC, tenant isolation, and OPA policy checks (F01, F18)."""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from typing import Any

import jwt

from healthcare_enterprise.errors import ForbiddenError, UnauthorizedError

TENANT_NORTHBRIDGE = "SYN-TENANT-NORTHBRIDGE"
TENANT_SOUTHLINE = "SYN-TENANT-SOUTHLINE"
# Backward-compatible aliases
TENANT = TENANT_NORTHBRIDGE
OTHER_TENANT = TENANT_SOUTHLINE

# Local synthetic signing secret for OIDC test JWTs only (never used for real secrets)
_LOCAL_JWT_SECRET = "synthetic-local-dev-jwt-key-not-for-prod"
_LOCAL_JWT_ALG = "HS256"


@dataclass(frozen=True)
class Actor:
    """Authenticated principal; tenant_id is always derived from verified claims."""

    user_id: str
    role: str
    tenant_id: str
    scopes: frozenset[str]


# Role-to-scope matrix (least privilege, clear separation of duties)
ROLE_SCOPES: dict[str, frozenset[str]] = {
    "clinician": frozenset({
        "chat.invoke",
        "rag.query",
        "documents.summarize",
        "models.read",
        "usage.read",
        "jobs.write",
        "jobs.read",
    }),
    "reviewer": frozenset({
        "reviews.read",
        "reviews.decide",
        "models.read",
        "audit.read",
    }),
    "ml_engineer": frozenset({
        "chat.invoke",
        "embeddings.create",
        "rag.query",
        "inference.predict",
        "models.read",
        "models.register",
        "eval.run",
        "jobs.write",
        "jobs.read",
        "usage.read",
        "fhir.ingest",
    }),
    "release_approver": frozenset({
        "models.read",
        "models.promote",
        "models.rollback",
        "control.disable",
        "audit.read",
    }),
    "admin": frozenset({
        "chat.invoke",
        "embeddings.create",
        "rag.query",
        "inference.predict",
        "documents.summarize",
        "jobs.write",
        "jobs.read",
        "models.read",
        "models.register",
        "models.promote",
        "models.rollback",
        "usage.read",
        "reviews.read",
        "reviews.decide",
        "fhir.ingest",
        "eval.run",
        "control.disable",
        "audit.read",
    }),
}

# Synthetic bearer tokens for deterministic local testing and demos
SYNTHETIC_TOKENS: dict[str, Actor] = {
    "syn-clinician-northbridge": Actor(
        user_id="SYN-CLIN-001",
        role="clinician",
        tenant_id=TENANT_NORTHBRIDGE,
        scopes=ROLE_SCOPES["clinician"],
    ),
    "syn-reviewer-northbridge": Actor(
        user_id="SYN-REV-001",
        role="reviewer",
        tenant_id=TENANT_NORTHBRIDGE,
        scopes=ROLE_SCOPES["reviewer"],
    ),
    "syn-mleng-northbridge": Actor(
        user_id="SYN-MLE-001",
        role="ml_engineer",
        tenant_id=TENANT_NORTHBRIDGE,
        scopes=ROLE_SCOPES["ml_engineer"],
    ),
    "syn-approver-northbridge": Actor(
        user_id="SYN-APP-001",
        role="release_approver",
        tenant_id=TENANT_NORTHBRIDGE,
        scopes=ROLE_SCOPES["release_approver"],
    ),
    "syn-admin-northbridge": Actor(
        user_id="SYN-ADM-001",
        role="admin",
        tenant_id=TENANT_NORTHBRIDGE,
        scopes=ROLE_SCOPES["admin"],
    ),
    "syn-clinician-southline": Actor(
        user_id="SYN-CLIN-002",
        role="clinician",
        tenant_id=TENANT_SOUTHLINE,
        scopes=ROLE_SCOPES["clinician"],
    ),
    "syn-reviewer-southline": Actor(
        user_id="SYN-REV-002",
        role="reviewer",
        tenant_id=TENANT_SOUTHLINE,
        scopes=ROLE_SCOPES["reviewer"],
    ),
}


def issue_synthetic_jwt(actor: Actor) -> str:
    """Issue a signed synthetic OIDC-style JWT for testing JWT auth flows."""
    payload = {
        "sub": actor.user_id,
        "role": actor.role,
        "tenant_id": actor.tenant_id,
        "scopes": sorted(actor.scopes),
    }
    return str(jwt.encode(payload, _LOCAL_JWT_SECRET, algorithm=_LOCAL_JWT_ALG))


def authenticate(token: str) -> Actor | None:
    """Authenticate a bearer token (constant-time fixture match or signed synthetic JWT)."""
    cleaned = token.strip()
    if not cleaned:
        return None
    for expected, actor in SYNTHETIC_TOKENS.items():
        if len(cleaned) == len(expected) and secrets.compare_digest(cleaned, expected):
            return actor
    try:
        claims: dict[str, Any] = jwt.decode(cleaned, _LOCAL_JWT_SECRET, algorithms=[_LOCAL_JWT_ALG])
        role = str(claims["role"])
        scopes = frozenset(claims.get("scopes") or ROLE_SCOPES.get(role, frozenset()))
        return Actor(
            user_id=str(claims["sub"]),
            role=role,
            tenant_id=str(claims["tenant_id"]),
            scopes=scopes,
        )
    except Exception:
        return None


def require_actor(authorization_header: str | None) -> Actor:
    """Extract and verify Bearer token from Authorization header."""
    if not authorization_header:
        raise UnauthorizedError("missing Authorization header")
    parts = authorization_header.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise UnauthorizedError("Authorization header must use Bearer scheme")
    actor = authenticate(parts[1])
    if actor is None:
        raise UnauthorizedError("invalid or expired bearer token")
    return actor


def require_scope(actor: Actor, scope: str) -> None:
    """Enforce least-privilege RBAC scope."""
    if scope not in actor.scopes:
        raise ForbiddenError("insufficient_scope", f"scope '{scope}' is not permitted for role '{actor.role}'")


def enforce_tenant_match(actor: Actor, target_tenant_id: str | None) -> None:
    """Reject cross-tenant access attempts; tenant identity is never overridden by request fields."""
    if target_tenant_id and target_tenant_id != actor.tenant_id:
        raise ForbiddenError("cross_tenant_denied", "cross-tenant access is strictly prohibited")


def evaluate_policy(
    *,
    actor: Actor,
    action: str,
    resource_tenant: str | None = None,
    requested_provider: str = "local",
    contains_protected_data: bool = False,
    allow_external_providers: bool = False,
    tool_name: str | None = None,
) -> tuple[bool, str]:
    """OPA-aligned policy decision point (mirrors governance/policies/platform.rego)."""
    if resource_tenant and resource_tenant != actor.tenant_id:
        return False, "cross_tenant_denied"
    if action not in actor.scopes:
        return False, "scope_denied"
    if requested_provider != "local":
        if not allow_external_providers:
            return False, "external_provider_disabled"
        if contains_protected_data:
            return False, "phi_external_transfer_blocked"
    approved_tools = {"fhir.read", "rag.retrieve", "ml.predict", "doc.summarize"}
    if tool_name and tool_name not in approved_tools:
        return False, "unauthorized_tool_blocked"
    return True, "allow"
