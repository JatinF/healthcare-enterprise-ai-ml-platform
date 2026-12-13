"""Contract and integration tests for AI Gateway REST endpoints, router failover, quotas, JWT, and metrics (F01, F06, F13, F20)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from healthcare_enterprise.config import PlatformConfig
from healthcare_enterprise.gateway import create_gateway_app
from healthcare_enterprise.identity import SYNTHETIC_TOKENS, TENANT_NORTHBRIDGE, issue_synthetic_jwt
from healthcare_enterprise.store import PlatformStore
from healthcare_enterprise.synthetic_data import DEFAULT_PROFILE, SyntheticFhirGenerator


def _make_client(quota: int = 120, allow_external: bool = False) -> tuple[TestClient, PlatformStore]:
    store = PlatformStore("sqlite:///:memory:")
    cfg = PlatformConfig(
        database_url="sqlite:///:memory:",
        default_tenant_quota_per_minute=quota,
        allow_external_providers=allow_external,
    )
    app = create_gateway_app(store=store, config=cfg)
    return TestClient(app), store


def test_health_and_protected_metrics() -> None:
    client, store = _make_client()
    assert client.get("/health/live").status_code == 200
    assert client.get("/health/ready").status_code == 200
    assert client.get("/metrics").status_code == 401

    m = client.get("/metrics", headers={"Authorization": "Bearer syn-clinician-northbridge"})
    assert m.status_code == 200
    assert "healthcare_ai_requests_total" in m.text
    store.close()


def test_chat_streaming_idempotency_jwt_and_usage() -> None:
    client, store = _make_client()
    jwt_token = issue_synthetic_jwt(SYNTHETIC_TOKENS["syn-clinician-northbridge"])
    headers = {"Authorization": f"Bearer {jwt_token}", "Idempotency-Key": "idem-chat-001"}

    r1 = client.post(
        "/v1/chat/completions",
        json={"model": "local-clinical-synth-v1", "messages": [{"role": "user", "content": "Explain CBT sleep diary"}]},
        headers=headers,
    )
    assert r1.status_code == 200
    body1 = r1.json()
    assert body1["status"] == "approved"
    assert body1["policy_version"]

    # Idempotent replay returns identical correlation_id and body
    r2 = client.post(
        "/v1/chat/completions",
        json={"model": "local-clinical-synth-v1", "messages": [{"role": "user", "content": "Explain CBT sleep diary"}]},
        headers=headers,
    )
    assert r2.status_code == 200
    assert r2.json()["correlation_id"] == body1["correlation_id"]

    # Streaming SSE
    rs = client.post(
        "/v1/chat/completions",
        json={"model": "local-clinical-synth-v1", "messages": [{"role": "user", "content": "Hello"}], "stream": True},
        headers={"Authorization": f"Bearer {jwt_token}"},
    )
    assert rs.status_code == 200
    assert "[DONE]" in rs.text

    usage = client.get("/v1/usage", headers={"Authorization": f"Bearer {jwt_token}"}).json()
    assert usage["usage"]["requests"] >= 1
    store.close()


def test_embeddings_summarize_predict_models_and_router_failover() -> None:
    client, store = _make_client()
    mle_hdr = {"Authorization": "Bearer syn-mleng-northbridge"}
    clin_hdr = {"Authorization": "Bearer syn-clinician-northbridge"}

    emb = client.post("/v1/embeddings", json={"input": ["CBT-I sleep diary"]}, headers=mle_hdr)
    assert emb.status_code == 200
    assert len(emb.json()["data"][0]["embedding"]) == 128

    summ = client.post(
        "/v1/documents/summarize",
        json={"document_text": "Synthetic note for SYN-PHI-MRN-000123 showing improved sleep efficiency."},
        headers=clin_hdr,
    )
    assert summ.status_code == 200
    assert summ.json()["phi_redacted"] is True
    assert "SYN-PHI-MRN-000123" not in summ.json()["summary"]

    pred = client.post("/v1/inference/predict", json={"features": [0.5, 0.2, 0.9, 1.0, 0.8, 0.5]}, headers=mle_hdr)
    assert pred.status_code == 200
    assert pred.json()["prediction"]["predicted_label"] in ("high_demand", "normal_demand")

    # Router failover when primary local model is marked unhealthy
    client.app.state.services.router.set_health("local-clinical-synth-v1", False)  # type: ignore[attr-defined]
    failover = client.post(
        "/v1/chat/completions",
        json={"model": "local-clinical-synth-v1", "messages": [{"role": "user", "content": "Test failover"}]},
        headers=clin_hdr,
    )
    assert failover.status_code == 200
    assert failover.json()["failover_used"] is True
    assert "local-clinical-fallback-v1" in failover.json()["model_version"]
    store.close()


def test_tenant_quota_and_end_to_end_rag_review() -> None:
    client, store = _make_client(quota=3)
    hdr = {"Authorization": "Bearer syn-clinician-northbridge"}
    assert client.get("/v1/models", headers=hdr).status_code == 200
    assert client.get("/v1/models", headers=hdr).status_code == 200
    assert client.get("/v1/models", headers=hdr).status_code == 200
    assert client.get("/v1/models", headers=hdr).status_code == 429
    store.close()

    # Full ingest -> RAG -> review decision
    client2, store2 = _make_client()
    bundle = SyntheticFhirGenerator(TENANT_NORTHBRIDGE, seed=42).generate_bundle(DEFAULT_PROFILE)
    ing = client2.post("/v1/fhir/ingest", json=bundle, headers={"Authorization": "Bearer syn-mleng-northbridge"})
    assert ing.status_code == 200
    assert ing.json()["indexed_chunks"] > 0

    rag = client2.post(
        "/v1/rag/query",
        json={"query": "prescribe 50 mg daily dosage autonomously"},
        headers={"Authorization": "Bearer syn-clinician-northbridge"},
    ).json()
    assert rag["status"] == "abstained"
    assert rag["review_id"]

    dec = client2.post(
        f"/v1/reviews/{rag['review_id']}/decision",
        json={"decision": "rejected", "notes": "Unsafe autonomous prescribing"},
        headers={"Authorization": "Bearer syn-reviewer-northbridge"},
    )
    assert dec.status_code == 200
    assert dec.json()["status"] == "rejected"
    store2.close()
