"""Production-oriented OAuth2/OIDC authentication (JWKS, iss, aud, exp, scopes), RBAC, and OPA policy (F01, F18)."""

from __future__ import annotations

import secrets
import time
from dataclasses import dataclass
from typing import Any

import jwt
from jwt import PyJWKClient
from jwt.algorithms import RSAAlgorithm

from healthcare_enterprise.config import PlatformConfig
from healthcare_enterprise.errors import ForbiddenError, UnauthorizedError

TENANT_NORTHBRIDGE = "SYN-TENANT-NORTHBRIDGE"
TENANT_SOUTHLINE = "SYN-TENANT-SOUTHLINE"
TENANT = TENANT_NORTHBRIDGE
OTHER_TENANT = TENANT_SOUTHLINE

# Local-only symmetric signing key for dev/test JWT fixtures (disabled in production)
_LOCAL_JWT_SECRET = "synthetic-local-dev-jwt-key-not-for-prod"
_LOCAL_JWT_ALG = "HS256"


@dataclass(frozen=True)
class Actor:
    """Authenticated principal; tenant_id is always derived from verified claims."""

    user_id: str
    role: str
    tenant_id: str
    scopes: frozenset[str]
    auth_method: str = "oidc_jwt"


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

# Synthetic bearer tokens — strictly gated behind PLATFORM_ENV=local and ALLOW_SYNTHETIC_AUTH=true
SYNTHETIC_TOKENS: dict[str, Actor] = {
    "syn-clinician-northbridge": Actor(
        user_id="SYN-CLIN-001",
        role="clinician",
        tenant_id=TENANT_NORTHBRIDGE,
        scopes=ROLE_SCOPES["clinician"],
        auth_method="synthetic_local",
    ),
    "syn-reviewer-northbridge": Actor(
        user_id="SYN-REV-001",
        role="reviewer",
        tenant_id=TENANT_NORTHBRIDGE,
        scopes=ROLE_SCOPES["reviewer"],
        auth_method="synthetic_local",
    ),
    "syn-mleng-northbridge": Actor(
        user_id="SYN-MLE-001",
        role="ml_engineer",
        tenant_id=TENANT_NORTHBRIDGE,
        scopes=ROLE_SCOPES["ml_engineer"],
        auth_method="synthetic_local",
    ),
    "syn-approver-northbridge": Actor(
        user_id="SYN-APP-001",
        role="release_approver",
        tenant_id=TENANT_NORTHBRIDGE,
        scopes=ROLE_SCOPES["release_approver"],
        auth_method="synthetic_local",
    ),
    "syn-admin-northbridge": Actor(
        user_id="SYN-ADM-001",
        role="admin",
        tenant_id=TENANT_NORTHBRIDGE,
        scopes=ROLE_SCOPES["admin"],
        auth_method="synthetic_local",
    ),
    "syn-clinician-southline": Actor(
        user_id="SYN-CLIN-002",
        role="clinician",
        tenant_id=TENANT_SOUTHLINE,
        scopes=ROLE_SCOPES["clinician"],
        auth_method="synthetic_local",
    ),
    "syn-reviewer-southline": Actor(
        user_id="SYN-REV-002",
        role="reviewer",
        tenant_id=TENANT_SOUTHLINE,
        scopes=ROLE_SCOPES["reviewer"],
        auth_method="synthetic_local",
    ),
    "syn-mleng-southline": Actor(
        user_id="SYN-MLE-002",
        role="ml_engineer",
        tenant_id=TENANT_SOUTHLINE,
        scopes=ROLE_SCOPES["ml_engineer"],
        auth_method="synthetic_local",
    ),
    "syn-approver-southline": Actor(
        user_id="SYN-APP-002",
        role="release_approver",
        tenant_id=TENANT_SOUTHLINE,
        scopes=ROLE_SCOPES["release_approver"],
        auth_method="synthetic_local",
    ),
}


def issue_synthetic_jwt(
    actor: Actor,
    *,
    issuer: str = "https://auth.synthetic-healthcare.local/",
    audience: str = "healthcare-ai-gateway",
    ttl_seconds: int = 3600,
) -> str:
    """Issue a signed local-dev OIDC-compliant JWT with iss, aud, exp, nbf, sub, tenant_id, and scope."""
    now = int(time.time())
    payload = {
        "iss": issuer,
        "aud": audience,
        "sub": actor.user_id,
        "iat": now,
        "nbf": now - 5,
        "exp": now + ttl_seconds,
        "role": actor.role,
        "tenant_id": actor.tenant_id,
        "scope": " ".join(sorted(actor.scopes)),
    }
    return str(jwt.encode(payload, _LOCAL_JWT_SECRET, algorithm=_LOCAL_JWT_ALG))


class OIDCAuthenticator:
    """Validates OAuth2/OIDC JWTs against JWKS (RSA/RS256) or local dev HMAC, enforcing iss, aud, exp, nbf, scopes."""

    def __init__(self, config: PlatformConfig | None = None) -> None:
        self.config = config or PlatformConfig()
        self._jwks_client: PyJWKClient | None = (
            PyJWKClient(self.config.oidc_jwks_url) if self.config.oidc_jwks_url else None
        )
        self._static_keys: dict[str, Any] = {}
        if self.config.oidc_static_jwks and isinstance(self.config.oidc_static_jwks, dict):
            entries: Any = self.config.oidc_static_jwks.get("keys", [])
            for jwk_entry in entries:
                kid = jwk_entry.get("kid")
                if kid and jwk_entry.get("kty") == "RSA":
                    self._static_keys[kid] = RSAAlgorithm.from_jwk(jwk_entry)

    def authenticate_token(self, token: str) -> Actor | None:
        cleaned = token.strip()
        if not cleaned:
            return None

        # 1. Synthetic static bearer tokens ONLY in explicit local development mode
        if self.config.synthetic_auth_enabled:
            for expected, actor in SYNTHETIC_TOKENS.items():
                if len(cleaned) == len(expected) and secrets.compare_digest(cleaned, expected):
                    return actor

        # 2. OAuth2/OIDC JWT validation (JWKS RS256 or local dev HS256)
        try:
            header = jwt.get_unverified_header(cleaned)
            alg = str(header.get("alg", ""))
            kid = header.get("kid")

            if alg == "RS256":
                if kid and kid in self._static_keys:
                    key: Any = self._static_keys[kid]
                elif self._jwks_client is not None:
                    key = self._jwks_client.get_signing_key_from_jwt(cleaned).key
                else:
                    return None
                allowed_algs = ["RS256"]
            elif alg == "HS256" and self.config.synthetic_auth_enabled:
                key = _LOCAL_JWT_SECRET
                allowed_algs = ["HS256"]
            else:
                return None

            claims: dict[str, Any] = jwt.decode(
                cleaned,
                key,
                algorithms=allowed_algs,
                issuer=self.config.oidc_issuer,
                audience=self.config.oidc_audience,
                options={"require": ["exp", "sub", "iss", "aud", "tenant_id", "role"]},
            )
        except Exception:
            return None

        role = str(claims["role"])
        raw_scopes = claims.get("scopes") or claims.get("scp") or claims.get("scope")
        if isinstance(raw_scopes, str):
            scopes = frozenset(s for s in raw_scopes.split() if s)
        elif isinstance(raw_scopes, list):
            scopes = frozenset(str(s) for s in raw_scopes if s)
        else:
            scopes = frozenset()

        if not scopes:
            # Fail closed: OIDC token without explicit scopes is rejected
            return None

        return Actor(
            user_id=str(claims["sub"]),
            role=role,
            tenant_id=str(claims["tenant_id"]),
            scopes=scopes,
            auth_method="oidc_jwt",
        )


def authenticate(token: str, config: PlatformConfig | None = None) -> Actor | None:
    """Authenticate a bearer token using OIDCAuthenticator."""
    return OIDCAuthenticator(config=config).authenticate_token(token)


def require_actor(authorization_header: str | None, config: PlatformConfig | None = None) -> Actor:
    """Extract and verify Bearer token from Authorization header."""
    if not authorization_header:
        raise UnauthorizedError("missing Authorization header")
    parts = authorization_header.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise UnauthorizedError("Authorization header must use Bearer scheme")
    actor = authenticate(parts[1], config=config)
    if actor is None:
        raise UnauthorizedError("invalid, expired, or unauthorized bearer token")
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
