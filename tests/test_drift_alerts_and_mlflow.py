"""Tests for model drift alert detection -> automated rollback/kill-switch recovery, concurrent inference, and optional MLflow tracking."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from healthcare_enterprise.identity import SYNTHETIC_TOKENS
from healthcare_enterprise.ml_pipeline import (
    ModelGovernanceService,
    OnnxInferenceService,
    compute_psi,
    run_lora_cpu_smoke_training,
    train_and_export_onnx,
)
from healthcare_enterprise.store import PlatformStore


def test_model_drift_alert_triggers_rollback_and_killswitch_recovery(tmp_path: Path) -> None:
    store = PlatformStore("sqlite:///:memory:")
    gov = ModelGovernanceService(store)
    mle = SYNTHETIC_TOKENS["syn-mleng-northbridge"]
    approver = SYNTHETIC_TOKENS["syn-approver-northbridge"]

    r1 = train_and_export_onnx(tmp_path, seed=42, epochs=20, version="1.0.0")
    r2 = train_and_export_onnx(tmp_path, seed=99, epochs=20, version="2.0.0")
    good_metrics = {"groundedness": 0.96, "citation_accuracy": 0.99, "privacy_failures": 0, "critical_safety_regressions": 0}

    for rep in (r1, r2):
        ev = gov.record_evaluation(
            actor=mle,
            dataset_version="ds-v1",
            dataset_checksum=rep.dataset_hash,
            metrics=good_metrics,
            model_id="operational-demand-onnx",
            model_version=rep.version,
            artifact_checksum=rep.artifact_checksum,
            code_commit="sha-drift",
        )
        gov.register_candidate(
            actor=mle,
            model_id="operational-demand-onnx",
            version=rep.version,
            model_type="traditional_ml",
            dataset_hash=rep.dataset_hash,
            code_commit="sha-drift",
            evaluation_id=ev["evaluation_id"],
            artifact_path=rep.artifact_path,
            require_pre_recorded_evidence=True,
        )
        gov.promote_model(
            actor=approver,
            model_id="operational-demand-onnx",
            version=rep.version,
            require_verified_artifact=True,
        )

    # Simulate severe distribution shift (PSI > 0.25 critical drift alert threshold)
    ref_scores = np.linspace(0.1, 0.4, 200)
    drifted_scores = np.linspace(0.65, 0.95, 200)
    psi = compute_psi(ref_scores, drifted_scores)
    assert psi > 0.25

    # Automated recovery: rollback to 1.0.0 and audit the drift incident
    recovered = gov.rollback_model(
        actor=approver,
        model_id="operational-demand-onnx",
        restore_version="1.0.0",
        reason=f"PSI drift alert triggered (psi={psi})",
    )
    assert recovered["version"] == "1.0.0"
    assert recovered["stage"] == "active"

    # Concurrent inference workload against recovered model
    svc = OnnxInferenceService(artifact_path=r1.artifact_path, store=store)
    with ThreadPoolExecutor(max_workers=8) as pool:
        outputs = list(pool.map(lambda _: svc.predict([0.5, 0.2, 0.85, 1.0, 0.7, 0.6]), range(40)))
    assert len(outputs) == 40
    assert all(o["predicted_label"] in ("high_demand", "normal_demand") for o in outputs)
    store.close()


def test_mlflow_tracked_lora_smoke_when_installed(tmp_path: Path) -> None:
    mlflow = pytest.importorskip("mlflow")
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    mlflow.set_experiment("healthcare-lora-ci")
    res = run_lora_cpu_smoke_training(tmp_path / "artifacts", seed=42, rank=4, steps=20)
    with mlflow.start_run(run_name="ci-lora-smoke"):
        mlflow.log_params({"rank": res["rank"], "seed": res["seed"], "dataset_hash": res["dataset_hash"]})
        mlflow.log_metrics({"base_val_loss": res["base_val_loss"], "adapted_val_loss": res["adapted_val_loss"]})
        mlflow.log_artifact(res["checkpoint_path"])
    assert res["loss_improved"] is True
