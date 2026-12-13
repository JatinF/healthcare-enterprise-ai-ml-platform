"""Tests for executable gRPC server/client, active model binding, governance console, and concurrency resilience (Phases 4, 5, 7)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import grpc
import pytest
from fastapi.testclient import TestClient

from healthcare_enterprise.config import PlatformConfig
from healthcare_enterprise.gateway import create_gateway_app
from healthcare_enterprise.grpc_server import HealthcareGrpcClient, start_grpc_server
from healthcare_enterprise.identity import SYNTHETIC_TOKENS, TENANT_NORTHBRIDGE
from healthcare_enterprise.ingestion import FhirIngestionService
from healthcare_enterprise.ml_pipeline import (
    ModelGovernanceService,
    OnnxInferenceService,
    train_and_export_onnx,
)
from healthcare_enterprise.rag import CentralizedRagService
from healthcare_enterprise.store import PlatformStore
from healthcare_enterprise.synthetic_data import DEFAULT_PROFILE, SyntheticFhirGenerator


def test_executable_grpc_server_and_client_end_to_end() -> None:
    store = PlatformStore("sqlite:///:memory:")
    bundle = SyntheticFhirGenerator(TENANT_NORTHBRIDGE, seed=42).generate_bundle(DEFAULT_PROFILE)
    FhirIngestionService(store).ingest_bundle(
        tenant_id=TENANT_NORTHBRIDGE, actor_id="SYN-MLE-001", actor_role="ml_engineer", bundle=bundle
    )
    CentralizedRagService(store).index_fhir_documents(TENANT_NORTHBRIDGE)

    server, port = start_grpc_server(store, PlatformConfig(database_url="sqlite:///:memory:"), port=0)
    try:
        mle_client = HealthcareGrpcClient(f"127.0.0.1:{port}", "syn-mleng-northbridge")
        pred = mle_client.predict([0.5, 0.2, 0.9, 1.0, 0.8, 0.5])
        assert pred["status"] == "approved"
        assert pred["predicted_label"] in ("high_demand", "normal_demand")
        mle_client.close()

        clin_client = HealthcareGrpcClient(f"127.0.0.1:{port}", "syn-clinician-northbridge")
        rag = clin_client.rag_query("cognitive behavioral therapy GAD-7 moderate anxiety")
        assert rag["status"] == "approved"
        assert len(rag["citations"]) >= 1
        assert rag["claim_entailment_score"] >= 0.90
        clin_client.close()

        bad_client = HealthcareGrpcClient(f"127.0.0.1:{port}", "invalid-token")
        with pytest.raises(grpc.RpcError) as exc_info:
            bad_client.rag_query("test")
        assert exc_info.value.code() == grpc.StatusCode.UNAUTHENTICATED
        bad_client.close()
    finally:
        server.stop(grace=1)
        store.close()


def test_active_approved_model_bound_to_serving_and_self_service_console(tmp_path: Path) -> None:
    store = PlatformStore("sqlite:///:memory:")
    report = train_and_export_onnx(tmp_path, seed=42, epochs=25, version="2.1.0")
    gov = ModelGovernanceService(store)
    gov.register_candidate(
        actor=SYNTHETIC_TOKENS["syn-mleng-northbridge"],
        model_id="operational-demand-onnx",
        version="2.1.0",
        model_type="traditional_ml",
        dataset_hash=report.dataset_hash,
        code_commit="test-sha",
        metrics={"groundedness": 0.99, "citation_accuracy": 0.99, "privacy_failures": 0, "critical_safety_regressions": 0},
        artifact_path=report.artifact_path,
    )
    gov.promote_model(
        actor=SYNTHETIC_TOKENS["syn-approver-northbridge"],
        model_id="operational-demand-onnx",
        version="2.1.0",
    )

    svc = OnnxInferenceService(store=store)
    pred = svc.predict([0.5, 0.2, 0.9, 1.0, 0.8, 0.6], tenant_id=TENANT_NORTHBRIDGE)
    assert pred["model_version"] == "2.1.0"
    assert pred["backend"] in ("onnxruntime", "pytorch_cpu")

    app = create_gateway_app(store=store, config=PlatformConfig(database_url="sqlite:///:memory:"))
    client = TestClient(app)
    assert client.get("/console").status_code == 200
    assert client.get("/v1/evaluations", headers={"Authorization": "Bearer syn-admin-northbridge"}).status_code == 200
    assert client.get("/v1/datasets", headers={"Authorization": "Bearer syn-admin-northbridge"}).status_code == 200
    assert client.get("/v1/reviews", headers={"Authorization": "Bearer syn-reviewer-northbridge"}).status_code == 200
    store.close()


def test_concurrent_gateway_requests_and_thread_safety() -> None:
    store = PlatformStore("sqlite:///:memory:")
    cfg = PlatformConfig(database_url="sqlite:///:memory:", default_tenant_quota_per_minute=5000)
    app = create_gateway_app(store=store, config=cfg)
    client = TestClient(app)
    bundle = SyntheticFhirGenerator(TENANT_NORTHBRIDGE, seed=42).generate_bundle(DEFAULT_PROFILE)
    client.post("/v1/fhir/ingest", json=bundle, headers={"Authorization": "Bearer syn-mleng-northbridge"})

    def _worker(i: int) -> int:
        r = client.post(
            "/v1/rag/query",
            json={"query": f"CBT-I stimulus control sleep restriction {i}"},
            headers={"Authorization": "Bearer syn-clinician-northbridge"},
        )
        return r.status_code

    with ThreadPoolExecutor(max_workers=8) as pool:
        statuses = list(pool.map(_worker, range(24)))

    assert all(code == 200 for code in statuses)
    store.close()
