"""Tests for ONNX traditional ML, PyTorch LoRA CPU smoke fine-tuning, and MLOps governance/rollback (F07, F08, F09, F14)."""

from __future__ import annotations

from pathlib import Path

import pytest

from healthcare_enterprise.errors import ConflictError, ForbiddenError
from healthcare_enterprise.identity import SYNTHETIC_TOKENS
from healthcare_enterprise.ml_pipeline import (
    ModelGovernanceService,
    OnnxInferenceService,
    run_lora_cpu_smoke_training,
    train_and_export_onnx,
)
from healthcare_enterprise.store import PlatformStore


def test_traditional_ml_onnx_export_parity_and_drift(tmp_path: Path) -> None:
    report = train_and_export_onnx(tmp_path, seed=42, epochs=40, version="1.0.0")
    assert Path(report.onnx_path).exists()
    assert report.accuracy >= 0.80
    assert report.max_online_batch_diff < 1e-4
    assert report.psi_drift >= 0.0

    svc = OnnxInferenceService(report.onnx_path)
    pred = svc.predict([0.4, 0.1, 0.9, 1.0, 0.85, 0.7])
    assert pred["backend"] in ("onnxruntime", "pytorch_cpu")
    assert 0.0 <= pred["high_demand_probability"] <= 1.0


def test_lora_cpu_smoke_training_improves_loss_and_freezes_base(tmp_path: Path) -> None:
    res = run_lora_cpu_smoke_training(tmp_path, seed=42, rank=4, steps=35)
    assert res["hardware"] == "cpu"
    assert res["frozen_params"] > 0
    assert res["trainable_params"] > 0
    assert res["loss_improved"] is True
    assert Path(res["checkpoint_path"]).exists()


def test_model_registry_gates_role_separation_promotion_and_rollback() -> None:
    store = PlatformStore("sqlite:///:memory:")
    gov = ModelGovernanceService(store)
    mle = SYNTHETIC_TOKENS["syn-mleng-northbridge"]
    approver = SYNTHETIC_TOKENS["syn-approver-northbridge"]

    good = gov.register_candidate(
        actor=mle,
        model_id="clinical-rag-synth",
        version="1.0.0",
        model_type="rag",
        dataset_hash="abc123",
        code_commit="c1",
        metrics={"groundedness": 0.95, "citation_accuracy": 0.98, "privacy_failures": 0, "critical_safety_regressions": 0},
    )
    assert good["gate_passed"] is True

    # Role separation: ML engineer cannot promote their own candidate
    with pytest.raises(ForbiddenError):
        gov.promote_model(actor=mle, model_id="clinical-rag-synth", version="1.0.0")

    v1 = gov.promote_model(actor=approver, model_id="clinical-rag-synth", version="1.0.0")
    assert v1["stage"] == "active"

    # Candidate failing privacy gate cannot be promoted
    bad = gov.register_candidate(
        actor=mle,
        model_id="clinical-rag-synth",
        version="2.0.0-bad",
        model_type="rag",
        dataset_hash="abc124",
        code_commit="c2",
        metrics={"groundedness": 0.95, "citation_accuracy": 0.98, "privacy_failures": 1, "critical_safety_regressions": 0},
    )
    assert bad["gate_passed"] is False
    with pytest.raises(ConflictError):
        gov.promote_model(actor=approver, model_id="clinical-rag-synth", version="2.0.0-bad")

    # Promote v2 then roll back to v1
    gov.register_candidate(
        actor=mle,
        model_id="clinical-rag-synth",
        version="2.0.0",
        model_type="rag",
        dataset_hash="abc125",
        code_commit="c3",
        metrics={"groundedness": 0.97, "citation_accuracy": 0.99, "privacy_failures": 0, "critical_safety_regressions": 0},
    )
    v2 = gov.promote_model(actor=approver, model_id="clinical-rag-synth", version="2.0.0")
    assert v2["stage"] == "active"

    rb = gov.rollback_model(actor=approver, model_id="clinical-rag-synth", restore_version="1.0.0", reason="drill")
    assert rb["stage"] == "active"
    assert store.get_model(approver.tenant_id, "clinical-rag-synth", "2.0.0")["stage"] == "rolled_back"  # type: ignore[index]
    store.close()
