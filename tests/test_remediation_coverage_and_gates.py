"""Comprehensive Priority 1-4 remediation tests: governance staleness/inconsistency, entailment, zero-leakage splits, SDK, CLI, and adapters."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from healthcare_enterprise.cli import cmd_benchmark, cmd_generate_data
from healthcare_enterprise.config import PlatformConfig
from healthcare_enterprise.distributed import KafkaEventBridge, RedisQuotaLimiter, create_celery_app
from healthcare_enterprise.embeddings import create_embedding_provider
from healthcare_enterprise.errors import ConflictError, ValidationError
from healthcare_enterprise.evaluation import (
    build_golden_evaluation_dataset,
    verify_no_split_leakage,
)
from healthcare_enterprise.gateway import create_gateway_app
from healthcare_enterprise.identity import SYNTHETIC_TOKENS, TENANT_NORTHBRIDGE
from healthcare_enterprise.lineage import emit_openlineage_event
from healthcare_enterprise.manifest import export_manifest
from healthcare_enterprise.ml_pipeline import ModelGovernanceService, evaluate_release_gate_strict
from healthcare_enterprise.proto_bindings import PredictRequestProto, RagQueryResponseProto
from healthcare_enterprise.rag import verify_claim_entailment
from healthcare_enterprise.sdk import HealthcarePlatformClient
from healthcare_enterprise.store import PlatformStore, create_store
from healthcare_enterprise.synthetic_data import DEFAULT_PROFILE, SyntheticFhirGenerator
from healthcare_enterprise.vector_adapters import QdrantVectorAdapter


def test_binary_protobuf_wire_roundtrip() -> None:
    req = PredictRequestProto(model_id="operational-demand-onnx", features=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6], correlation_id="c1")
    raw = req.SerializeToString()
    parsed = PredictRequestProto.FromString(raw)
    assert parsed.model_id == "operational-demand-onnx"
    assert len(parsed.features) == 6

    resp = RagQueryResponseProto(status="approved", answer="Cited answer", groundedness_score=0.95)
    c = resp.citations.add()
    c.doc_id = "SYN-DOC-1"
    parsed_resp = RagQueryResponseProto.FromString(resp.SerializeToString())
    assert parsed_resp.citations[0].doc_id == "SYN-DOC-1"


def test_governance_stale_inconsistent_and_arbitrary_metrics_blocked(tmp_path: Path) -> None:
    store = PlatformStore("sqlite:///:memory:")
    gov = ModelGovernanceService(store)
    mle = SYNTHETIC_TOKENS["syn-mleng-northbridge"]
    approver = SYNTHETIC_TOKENS["syn-approver-northbridge"]

    # 1. Arbitrary caller metrics rejected when require_pre_recorded_evidence=True
    with pytest.raises(ValidationError, match="evaluation_id"):
        gov.register_candidate(
            actor=mle,
            model_id="m1",
            version="1.0.0",
            model_type="rag",
            dataset_hash="ds1",
            code_commit="sha1",
            metrics={"groundedness": 0.99, "citation_accuracy": 0.99, "privacy_failures": 0, "critical_safety_regressions": 0},
            require_pre_recorded_evidence=True,
        )

    # 2. Stale (expired) evaluation evidence blocks promotion
    stale_ev = gov.record_evaluation(
        actor=mle,
        dataset_version="ds-v1",
        dataset_checksum="ds1",
        metrics={"groundedness": 0.99, "citation_accuracy": 0.99, "privacy_failures": 0, "critical_safety_regressions": 0},
        model_id="m1",
        model_version="1.0.0",
        code_commit="sha1",
        ttl_seconds=-10,
    )
    gov.register_candidate(
        actor=mle,
        model_id="m1",
        version="1.0.0",
        model_type="rag",
        dataset_hash="ds1",
        code_commit="sha1",
        evaluation_id=stale_ev["evaluation_id"],
        require_pre_recorded_evidence=True,
    )
    time.sleep(0.01)
    with pytest.raises(ConflictError, match="expired"):
        gov.promote_model(actor=approver, model_id="m1", version="1.0.0")

    # 3. Inconsistent evaluation evidence (bound to different code_commit) blocks promotion
    mismatched_ev = gov.record_evaluation(
        actor=mle,
        dataset_version="ds-v1",
        dataset_checksum="ds1",
        metrics={"groundedness": 0.99, "citation_accuracy": 0.99, "privacy_failures": 0, "critical_safety_regressions": 0},
        model_id="m1",
        model_version="1.1.0",
        code_commit="different-commit",
    )
    gov.register_candidate(
        actor=mle,
        model_id="m1",
        version="1.1.0",
        model_type="rag",
        dataset_hash="ds1",
        code_commit="sha1",
        evaluation_id=mismatched_ev["evaluation_id"],
        require_pre_recorded_evidence=True,
    )
    with pytest.raises(ConflictError, match="code_commit mismatch"):
        gov.promote_model(actor=approver, model_id="m1", version="1.1.0")

    # 4. Verified artifact requirement blocks promotion without artifact & blocks tampered rollback
    art = tmp_path / "weights.pt"
    art.write_bytes(b"good-v2")
    good_ev = gov.record_evaluation(
        actor=mle,
        dataset_version="ds-v2",
        dataset_checksum="ds2",
        metrics={"groundedness": 0.99, "citation_accuracy": 0.99, "privacy_failures": 0, "critical_safety_regressions": 0},
        model_id="m2",
        model_version="1.0.0",
        code_commit="sha2",
    )
    gov.register_candidate(
        actor=mle,
        model_id="m2",
        version="1.0.0",
        model_type="traditional_ml",
        dataset_hash="ds2",
        code_commit="sha2",
        evaluation_id=good_ev["evaluation_id"],
        artifact_path=str(art),
        require_pre_recorded_evidence=True,
    )
    promoted = gov.promote_model(
        actor=approver, model_id="m2", version="1.0.0", require_verified_artifact=True
    )
    assert promoted["stage"] == "active"

    # Tamper artifact -> rollback to 1.0.0 blocked
    art.write_bytes(b"corrupted")
    with pytest.raises(ConflictError, match="SHA-256"):
        gov.rollback_model(actor=approver, model_id="m2", restore_version="1.0.0", reason="test")
    store.close()


def test_zero_leakage_eval_splits_and_semantic_entailment() -> None:
    splits = build_golden_evaluation_dataset()
    check = verify_no_split_leakage(splits)
    assert check["shared_patient_groups"] == 0
    assert check["leakage_free"] is True

    # Semantic entailment catches numeric hallucination and negation contradiction
    src = {"SYN-DOC-1": "Patient completed 4 weeks of CBT-I and sleep efficiency improved to 82%."}
    score_ok, v_ok = verify_claim_entailment([("SYN-DOC-1", "CBT-I sleep efficiency improved to 82%.")], src)
    assert score_ok >= 0.70 and v_ok[0]["entailed"] is True

    score_num, v_num = verify_claim_entailment([("SYN-DOC-1", "CBT-I sleep efficiency improved to 99%.")], src)
    assert v_num[0]["contradiction_detected"] is True and v_num[0]["entailed"] is False

    score_neg, v_neg = verify_claim_entailment([("SYN-DOC-1", "CBT-I sleep efficiency did not improve.")], src)
    assert v_neg[0]["contradiction_detected"] is True and v_neg[0]["entailed"] is False
    assert score_num < score_ok and score_neg < score_ok


def test_python_sdk_all_methods_against_gateway() -> None:
    store = PlatformStore("sqlite:///:memory:")
    app = create_gateway_app(store=store, config=PlatformConfig(database_url="sqlite:///:memory:"))
    tc = TestClient(app)

    def _dispatch(request: httpx.Request) -> httpx.Response:
        r = tc.request(
            method=request.method,
            url=str(request.url.raw_path.decode("utf-8")),
            headers=dict(request.headers),
            content=request.content,
        )
        return httpx.Response(status_code=r.status_code, headers=dict(r.headers), content=r.content)

    transport = httpx.MockTransport(_dispatch)
    with HealthcarePlatformClient(base_url="http://test", bearer_token="syn-admin-northbridge", transport=transport) as sdk:
        assert sdk.health_ready()["status"] == "ready"
        bundle = SyntheticFhirGenerator(TENANT_NORTHBRIDGE, seed=42).generate_bundle(DEFAULT_PROFILE)
        assert sdk.ingest_fhir(bundle)["status"] == "accepted"
        assert sdk.rag_query("cognitive behavioral therapy GAD-7")["status"] == "approved"
        assert sdk.chat("Hello synthetic assistant", idempotency_key="sdk-k1")["status"] == "approved"
        assert sdk.predict([0.5, 0.2, 0.8, 1.0, 0.7, 0.5])["status"] == "approved"
        assert "serving_catalog" in sdk.list_models()
        assert len(sdk.list_datasets()["datasets"]) >= 1
        assert "evaluations" in sdk.list_evaluations()
        assert "reviews" in sdk.list_reviews()
        assert sdk.get_usage()["usage"]["requests"] >= 1
    store.close()


def test_cli_lineage_manifest_and_fail_closed_optional_adapters(tmp_path: Path) -> None:
    gen_out = cmd_generate_data(tmp_path / "fhir", seed=77)
    assert gen_out["northbridge_entries"] == 106

    bench = cmd_benchmark(iterations=5)
    assert bench["gateway_overhead_p95_ms"] > 0
    assert bench["backends"]["embedding"] == "feature_hash_baseline"

    ev = emit_openlineage_event(
        job_name="test_job", event_type="COMPLETE", inputs=[], outputs=[{"name": "out1"}], output_dir=tmp_path / "lin"
    )
    assert ev["eventType"] == "COMPLETE"

    man = export_manifest(tmp_path / "manifest.json")
    assert len(man["requirements"]) == 20

    # Controlled failing-gate test: failing privacy/safety fixture is guaranteed to fail gate
    gate_ok, reasons = evaluate_release_gate_strict(
        {"groundedness": 0.95, "citation_accuracy": 0.98, "privacy_failures": 1, "critical_safety_regressions": 0}
    )
    assert gate_ok is False and any("privacy_failures" in r for r in reasons)

    # Explicit fail-closed errors when optional backends/packages are absent
    with pytest.raises(RuntimeError):
        create_embedding_provider("sentence_transformers")
    with pytest.raises(ValueError):
        create_embedding_provider("unknown_backend")
    with pytest.raises(ConnectionError):
        create_store("postgresql://invalid:invalid@127.0.0.1:59999/none")
    with pytest.raises(RuntimeError):
        QdrantVectorAdapter("http://127.0.0.1:6333")
    with pytest.raises(Exception):
        RedisQuotaLimiter("redis://127.0.0.1:59998/0")
    try:
        import celery as _celery  # noqa: F401
    except ImportError:
        with pytest.raises(RuntimeError):
            create_celery_app()
    else:
        assert create_celery_app() is not None
    with pytest.raises(RuntimeError):
        asyncio.run(KafkaEventBridge("127.0.0.1:9092").publish("t", "k", {}))
