"""Phase 1 critical governance and security regression tests (items 1-12)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from jwt.algorithms import RSAAlgorithm

from healthcare_enterprise.config import PlatformConfig
from healthcare_enterprise.errors import (
    ConflictError,
    ForbiddenError,
    PolicyBlockedError,
    ServiceDisabledError,
)
from healthcare_enterprise.gateway import create_gateway_app
from healthcare_enterprise.identity import (
    SYNTHETIC_TOKENS,
    TENANT_NORTHBRIDGE,
    OIDCAuthenticator,
)
from healthcare_enterprise.ml_pipeline import (
    ModelGovernanceService,
    evaluate_release_gate_strict,
)
from healthcare_enterprise.model_router import ModelAdapterSpec, ModelRouter
from healthcare_enterprise.store import PlatformStore


def test_fail_closed_evaluation_gate_rejects_missing_metrics() -> None:
    ok, failures = evaluate_release_gate_strict({})
    assert ok is False
    assert "missing_required_metric:groundedness" in failures
    assert "missing_required_metric:privacy_failures" in failures

    ok2, failures2 = evaluate_release_gate_strict({"groundedness": 0.99})
    assert ok2 is False
    assert "missing_required_metric:citation_accuracy" in failures2


def test_tenant_isolation_self_approval_block_and_artifact_checksum(tmp_path: Path) -> None:
    store = PlatformStore("sqlite:///:memory:")
    gov = ModelGovernanceService(store)
    admin_nb = SYNTHETIC_TOKENS["syn-admin-northbridge"]
    mle_nb = SYNTHETIC_TOKENS["syn-mleng-northbridge"]
    approver_nb = SYNTHETIC_TOKENS["syn-approver-northbridge"]
    approver_sl = SYNTHETIC_TOKENS["syn-approver-southline"]

    art = tmp_path / "model.pt"
    art.write_bytes(b"synthetic-weights-v1")

    # Even an admin who registers a model CANNOT self-approve/promote it
    gov.register_candidate(
        actor=admin_nb,
        model_id="strict-model",
        version="1.0.0",
        model_type="rag",
        dataset_hash="hash-001",
        code_commit="abc1234",
        metrics={"groundedness": 0.95, "citation_accuracy": 0.99, "privacy_failures": 0, "critical_safety_regressions": 0},
        artifact_path=str(art),
    )
    with pytest.raises(ForbiddenError, match="cannot approve or promote"):
        gov.promote_model(actor=admin_nb, model_id="strict-model", version="1.0.0")

    # Cross-tenant approver cannot promote Northbridge model
    with pytest.raises(Exception):
        gov.promote_model(actor=approver_sl, model_id="strict-model", version="1.0.0")

    # Tampering with artifact after registration blocks promotion via SHA-256 mismatch
    art.write_bytes(b"tampered-weights")
    with pytest.raises(ConflictError, match="SHA-256"):
        gov.promote_model(actor=approver_nb, model_id="strict-model", version="1.0.0")

    # Restore artifact -> independent approver succeeds
    art.write_bytes(b"synthetic-weights-v1")
    promoted = gov.promote_model(actor=approver_nb, model_id="strict-model", version="1.0.0")
    assert promoted["stage"] == "active"

    # Re-registering same version is rejected (immutable version)
    with pytest.raises(ConflictError):
        gov.register_candidate(
            actor=mle_nb,
            model_id="strict-model",
            version="1.0.0",
            model_type="rag",
            dataset_hash="hash-001",
            code_commit="abc1234",
            metrics={"groundedness": 0.95, "citation_accuracy": 0.99, "privacy_failures": 0, "critical_safety_regressions": 0},
        )
    store.close()


def test_production_oidc_rs256_jwks_and_synthetic_auth_disabled() -> None:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pub_jwk = json.loads(RSAAlgorithm.to_jwk(private_key.public_key()))
    pub_jwk["kid"] = "rsa-key-1"

    prod_cfg = PlatformConfig(
        env="production",
        allow_synthetic_auth=True,  # Must be forced False in production
        oidc_issuer="https://idp.healthcare.example/",
        oidc_audience="healthcare-ai-gateway",
        oidc_static_jwks={"keys": [pub_jwk]},
    )
    assert prod_cfg.synthetic_auth_enabled is False
    auth = OIDCAuthenticator(prod_cfg)

    # Synthetic token MUST be rejected in production
    assert auth.authenticate_token("syn-clinician-northbridge") is None

    now = int(time.time())
    valid_jwt = jwt.encode(
        {
            "iss": "https://idp.healthcare.example/",
            "aud": "healthcare-ai-gateway",
            "sub": "OIDC-USER-42",
            "tenant_id": TENANT_NORTHBRIDGE,
            "role": "clinician",
            "scope": "rag.query chat.invoke",
            "iat": now,
            "exp": now + 600,
        },
        private_key,
        algorithm="RS256",
        headers={"kid": "rsa-key-1"},
    )
    actor = auth.authenticate_token(valid_jwt)
    assert actor is not None
    assert actor.user_id == "OIDC-USER-42"
    assert actor.tenant_id == TENANT_NORTHBRIDGE
    assert "rag.query" in actor.scopes

    # Expired token rejected
    expired_jwt = jwt.encode(
        {
            "iss": "https://idp.healthcare.example/",
            "aud": "healthcare-ai-gateway",
            "sub": "OIDC-USER-42",
            "tenant_id": TENANT_NORTHBRIDGE,
            "role": "clinician",
            "scope": "rag.query",
            "exp": now - 60,
        },
        private_key,
        algorithm="RS256",
        headers={"kid": "rsa-key-1"},
    )
    assert auth.authenticate_token(expired_jwt) is None

    # Wrong audience rejected
    wrong_aud = jwt.encode(
        {
            "iss": "https://idp.healthcare.example/",
            "aud": "other-service",
            "sub": "OIDC-USER-42",
            "tenant_id": TENANT_NORTHBRIDGE,
            "role": "clinician",
            "scope": "rag.query",
            "exp": now + 600,
        },
        private_key,
        algorithm="RS256",
        headers={"kid": "rsa-key-1"},
    )
    assert auth.authenticate_token(wrong_aud) is None


def test_router_validates_disablement_and_phi_policy_on_fallback_path() -> None:
    store = PlatformStore("sqlite:///:memory:")
    router = ModelRouter(store, allow_external_providers=True)
    router.register_adapter(
        ModelAdapterSpec(
            model_id="local-with-ext-fallback",
            version="1.0.0",
            provider="local",
            backend_type="deterministic_test_adapter",
            capabilities=("chat",),
            max_tokens=4096,
            cost_per_1k_tokens=0.0,
            healthy=False,
            fallback_model_id="external-llm-restricted",
        )
    )
    # Primary is unhealthy -> fallback is external -> PHI MUST be blocked on fallback path!
    with pytest.raises(PolicyBlockedError):
        router.invoke(model_id="local-with-ext-fallback", prompt="Chart for SYN-PHI-MRN-000123")

    # Disabled fallback model MUST also be blocked
    router.set_health("local-clinical-synth-v1", False)
    store.set_emergency_disable("model", "local-clinical-fallback-v1", True, "drill", "SYN-APP-001")
    with pytest.raises(ServiceDisabledError):
        router.invoke(model_id="local-clinical-synth-v1", prompt="Safe benign prompt")
    store.close()


def test_idempotency_bound_to_actor_and_request_fingerprint() -> None:
    store = PlatformStore("sqlite:///:memory:")
    app = create_gateway_app(store=store, config=PlatformConfig(database_url="sqlite:///:memory:"))
    client = TestClient(app)

    hdr_clin = {"Authorization": "Bearer syn-clinician-northbridge", "Idempotency-Key": "shared-key-1"}
    r1 = client.post(
        "/v1/chat/completions",
        json={"model": "local-clinical-synth-v1", "messages": [{"role": "user", "content": "Prompt A"}]},
        headers=hdr_clin,
    )
    assert r1.status_code == 200

    # Same actor + same key + different payload -> 409 Conflict
    r_conflict = client.post(
        "/v1/chat/completions",
        json={"model": "local-clinical-synth-v1", "messages": [{"role": "user", "content": "Prompt B"}]},
        headers=hdr_clin,
    )
    assert r_conflict.status_code == 409

    # Different actor in same tenant + same key -> isolated (gets fresh response, not Actor 1's response)
    hdr_mle = {"Authorization": "Bearer syn-mleng-northbridge", "Idempotency-Key": "shared-key-1"}
    r_other = client.post(
        "/v1/chat/completions",
        json={"model": "local-clinical-synth-v1", "messages": [{"role": "user", "content": "Prompt B"}]},
        headers=hdr_mle,
    )
    assert r_other.status_code == 200
    assert r_other.json()["correlation_id"] != r1.json()["correlation_id"]
    store.close()
