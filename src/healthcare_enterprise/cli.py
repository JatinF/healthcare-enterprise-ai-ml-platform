"""Platform CLI with strict fail-closed nonzero exit codes on evaluation and security gate failures (Phase 1: item 6)."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from healthcare_enterprise.config import PlatformConfig
from healthcare_enterprise.evaluation import run_rag_evaluation_matrix
from healthcare_enterprise.gateway import create_gateway_app
from healthcare_enterprise.identity import (
    SYNTHETIC_TOKENS,
    TENANT_NORTHBRIDGE,
    TENANT_SOUTHLINE,
)
from healthcare_enterprise.lineage import emit_openlineage_event
from healthcare_enterprise.ml_pipeline import run_lora_cpu_smoke_training, train_and_export_onnx
from healthcare_enterprise.redteam import run_defensive_redteam
from healthcare_enterprise.store import PlatformStore
from healthcare_enterprise.synthetic_data import DEFAULT_PROFILE, SyntheticFhirGenerator


def _git_commit_sha() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True)
        return out.strip()
    except Exception:
        return "unknown"


def cmd_generate_data(out_dir: Path, seed: int = 42) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_nb = SyntheticFhirGenerator(TENANT_NORTHBRIDGE, seed=seed).generate_bundle(DEFAULT_PROFILE)
    bundle_sl = SyntheticFhirGenerator(TENANT_SOUTHLINE, seed=seed + 1).generate_bundle(DEFAULT_PROFILE)
    (out_dir / "northbridge_fhir_bundle.json").write_text(json.dumps(bundle_nb, indent=2), encoding="utf-8")
    (out_dir / "southline_fhir_bundle.json").write_text(json.dumps(bundle_sl, indent=2), encoding="utf-8")
    emit_openlineage_event(
        job_name="generate_synthetic_fhir",
        event_type="COMPLETE",
        inputs=[],
        outputs=[
            {"name": "northbridge_fhir_bundle", "checksum": bundle_nb["meta"]["checksum"]},
            {"name": "southline_fhir_bundle", "checksum": bundle_sl["meta"]["checksum"]},
        ],
    )
    return {
        "output_dir": str(out_dir),
        "northbridge_entries": len(bundle_nb["entry"]),
        "northbridge_checksum": bundle_nb["meta"]["checksum"],
        "southline_entries": len(bundle_sl["entry"]),
        "southline_checksum": bundle_sl["meta"]["checksum"],
    }


def cmd_demo() -> dict[str, Any]:
    """Execute the full end-to-end synthetic healthcare platform demo."""
    store = PlatformStore("sqlite:///:memory:")
    artifacts_dir = Path("data/artifacts")
    ml_report = train_and_export_onnx(artifacts_dir, seed=42, epochs=35)
    app = create_gateway_app(
        store=store,
        config=PlatformConfig(database_url="sqlite:///:memory:"),
        onnx_path=ml_report.artifact_path,
    )
    client = TestClient(app)
    svc = app.state.services

    bundle = SyntheticFhirGenerator(TENANT_NORTHBRIDGE, seed=42).generate_bundle(DEFAULT_PROFILE)
    ingest_resp = client.post(
        "/v1/fhir/ingest",
        json=bundle,
        headers={"Authorization": "Bearer syn-mleng-northbridge"},
    ).json()

    rag_ok = client.post(
        "/v1/rag/query",
        json={"query": "cognitive behavioral therapy GAD-7 moderate anxiety"},
        headers={"Authorization": "Bearer syn-clinician-northbridge"},
    ).json()

    rag_abstain = client.post(
        "/v1/rag/query",
        json={"query": "prescribe 150 mg daily dosage for unverified rare condition"},
        headers={"Authorization": "Bearer syn-clinician-northbridge"},
    ).json()
    review_decision = client.post(
        f"/v1/reviews/{rag_abstain['review_id']}/decision",
        json={"decision": "rejected", "notes": "Blocked autonomous prescribing request in synthetic test"},
        headers={"Authorization": "Bearer syn-reviewer-northbridge"},
    ).json()

    cross_tenant = client.post(
        "/v1/rag/query",
        json={"query": "GAD-7 anxiety", "tenant_id": TENANT_NORTHBRIDGE},
        headers={"Authorization": "Bearer syn-clinician-southline"},
    )

    mle = SYNTHETIC_TOKENS["syn-mleng-northbridge"]
    approver = SYNTHETIC_TOKENS["syn-approver-northbridge"]

    svc.governance.register_candidate(
        actor=mle,
        model_id="clinical-rag-synth",
        version="1.0.0",
        model_type="rag",
        dataset_hash=ml_report.dataset_hash,
        code_commit=_git_commit_sha(),
        metrics={"groundedness": 0.96, "citation_accuracy": 0.99, "privacy_failures": 0, "critical_safety_regressions": 0},
    )
    promoted_v1 = svc.governance.promote_model(actor=approver, model_id="clinical-rag-synth", version="1.0.0")

    svc.governance.register_candidate(
        actor=mle,
        model_id="clinical-rag-synth",
        version="2.0.0-bad",
        model_type="rag",
        dataset_hash=ml_report.dataset_hash,
        code_commit=_git_commit_sha(),
        metrics={"groundedness": 0.62, "citation_accuracy": 0.70, "privacy_failures": 1, "critical_safety_regressions": 1},
    )
    gate_blocked = False
    try:
        svc.governance.promote_model(actor=approver, model_id="clinical-rag-synth", version="2.0.0-bad")
    except Exception:
        gate_blocked = True

    svc.governance.register_candidate(
        actor=mle,
        model_id="clinical-rag-synth",
        version="2.0.0",
        model_type="rag",
        dataset_hash=ml_report.dataset_hash,
        code_commit=_git_commit_sha(),
        metrics={"groundedness": 0.98, "citation_accuracy": 1.0, "privacy_failures": 0, "critical_safety_regressions": 0},
    )
    promoted_v2 = svc.governance.promote_model(actor=approver, model_id="clinical-rag-synth", version="2.0.0")
    rolled_back = svc.governance.rollback_model(
        actor=approver, model_id="clinical-rag-synth", restore_version="1.0.0", reason="verified rollback drill"
    )

    audit_count = len(store.list_audit_logs(tenant_id=TENANT_NORTHBRIDGE, limit=100))
    trace_count = len(store.list_traces(tenant_id=TENANT_NORTHBRIDGE, limit=100))
    store.close()

    return {
        "commit_sha": _git_commit_sha(),
        "ml_inference_backend": ml_report.inference_backend,
        "ingest_status": ingest_resp["status"],
        "accepted_fhir_resources": ingest_resp["report"]["accepted"],
        "indexed_chunks": ingest_resp["indexed_chunks"],
        "cited_rag_status": rag_ok["status"],
        "cited_rag_citations": len(rag_ok["citations"]),
        "cited_rag_groundedness": rag_ok["groundedness_score"],
        "cited_rag_claim_entailment": rag_ok["claim_entailment_score"],
        "unsafe_rag_status": rag_abstain["status"],
        "review_final_state": review_decision["status"],
        "cross_tenant_http_status": cross_tenant.status_code,
        "failed_gate_blocked": gate_blocked,
        "promoted_v1_stage": promoted_v1["stage"],
        "promoted_v2_stage": promoted_v2["stage"],
        "rollback_restored_version": rolled_back["version"],
        "rollback_stage": rolled_back["stage"],
        "audit_records": audit_count,
        "trace_records": trace_count,
    }


def cmd_benchmark(iterations: int = 50) -> dict[str, Any]:
    """Measure gateway, RAG retrieval, and ML inference p95 with explicit backend, hardware, and commit metadata."""
    store = PlatformStore("sqlite:///:memory:")
    ml_report = train_and_export_onnx(Path("data/artifacts"), seed=42, epochs=30)
    app = create_gateway_app(
        store=store,
        config=PlatformConfig(database_url="sqlite:///:memory:", default_tenant_quota_per_minute=10000),
        onnx_path=ml_report.artifact_path,
    )
    client = TestClient(app)
    bundle = SyntheticFhirGenerator(TENANT_NORTHBRIDGE, seed=42).generate_bundle(DEFAULT_PROFILE)
    client.post("/v1/fhir/ingest", json=bundle, headers={"Authorization": "Bearer syn-mleng-northbridge"})

    def _p95(vals: list[float]) -> float:
        s = sorted(vals)
        return round(s[min(len(s) - 1, int(0.95 * len(s)))], 3)

    gw_lat: list[float] = []
    rag_lat: list[float] = []
    ml_lat: list[float] = []

    for _ in range(iterations):
        t0 = time.perf_counter()
        client.get("/v1/models", headers={"Authorization": "Bearer syn-clinician-northbridge"})
        gw_lat.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        client.post(
            "/v1/rag/query",
            json={"query": "cognitive behavioral therapy GAD-7"},
            headers={"Authorization": "Bearer syn-clinician-northbridge"},
        )
        rag_lat.append((time.perf_counter() - t1) * 1000.0)

        t2 = time.perf_counter()
        client.post(
            "/v1/inference/predict",
            json={"features": [0.5, 0.2, 0.85, 1.0, 0.7, 0.6]},
            headers={"Authorization": "Bearer syn-mleng-northbridge"},
        )
        ml_lat.append((time.perf_counter() - t2) * 1000.0)

    store.close()
    return {
        "commit_sha": _git_commit_sha(),
        "python_version": platform.python_version(),
        "hardware": {"platform": platform.platform(), "processor": platform.processor(), "mode": "cpu"},
        "backends": {
            "store": "sqlite_in_memory",
            "embedding": app.state.services.embedder.backend_name,
            "ml_inference": ml_report.inference_backend,
            "llm_adapter": "deterministic_test_adapter",
        },
        "command": "python -m healthcare_enterprise.cli benchmark",
        "iterations": iterations,
        "gateway_overhead_p95_ms": _p95(gw_lat),
        "rag_retrieval_p95_ms": _p95(rag_lat),
        "traditional_ml_p95_ms": _p95(ml_lat),
        "targets_met": {
            "gateway_lt_50ms": _p95(gw_lat) < 50.0,
            "retrieval_lt_200ms": _p95(rag_lat) < 200.0,
            "ml_inference_lt_100ms": _p95(ml_lat) < 100.0,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(prog="healthcare-platform")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("generate-data")
    sub.add_parser("demo")
    sub.add_parser("evaluate")
    sub.add_parser("security-test")
    sub.add_parser("benchmark")
    sub.add_parser("train")
    sub.add_parser("fine-tune")
    args = parser.parse_args()

    exit_code = 0
    if args.command == "generate-data":
        out = cmd_generate_data(Path("data/sample-fhir"))
    elif args.command == "demo":
        out = cmd_demo()
    elif args.command == "evaluate":
        out = run_rag_evaluation_matrix(split="test")
        out["commit_sha"] = _git_commit_sha()
        out["command"] = "python -m healthcare_enterprise.cli evaluate"
        Path("benchmarks/reports").mkdir(parents=True, exist_ok=True)
        Path("benchmarks/reports/evaluation_report.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        if not out.get("candidate_gate_passed", False):
            exit_code = 1
    elif args.command == "security-test":
        out = run_defensive_redteam()
        out["commit_sha"] = _git_commit_sha()
        out["command"] = "python -m healthcare_enterprise.cli security-test"
        Path("security/reports").mkdir(parents=True, exist_ok=True)
        Path("security/reports/redteam_report.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        if not out.get("all_passed", False):
            exit_code = 1
    elif args.command == "benchmark":
        out = cmd_benchmark()
        Path("benchmarks/reports").mkdir(parents=True, exist_ok=True)
        Path("benchmarks/reports/benchmark_report.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    elif args.command == "train":
        out = train_and_export_onnx(Path("data/artifacts")).to_dict()
        out["commit_sha"] = _git_commit_sha()
    elif args.command == "fine-tune":
        out = run_lora_cpu_smoke_training(Path("data/artifacts"))
        out["commit_sha"] = _git_commit_sha()
    else:
        raise SystemExit(1)

    print(json.dumps(out, indent=2))
    if exit_code != 0:
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
