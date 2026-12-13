"""Traditional ML (ONNX/PyTorch), PyTorch LoRA smoke fine-tuning, and strict fail-closed MLOps governance (F07-F09, F14)."""

from __future__ import annotations

import hashlib
import math
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

from healthcare_enterprise.errors import (
    ConflictError,
    ForbiddenError,
    NotFoundError,
    ValidationError,
)
from healthcare_enterprise.identity import Actor, enforce_tenant_match, require_scope
from healthcare_enterprise.store import PlatformStore

# Mandatory evaluation metrics required for fail-closed model promotion gates
REQUIRED_EVAL_METRICS = (
    "groundedness",
    "citation_accuracy",
    "privacy_failures",
    "critical_safety_regressions",
)


def compute_file_sha256(path: str | Path) -> str:
    """Compute immutable SHA-256 checksum for an artifact file."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        return ""
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def evaluate_release_gate_strict(metrics: dict[str, Any]) -> tuple[bool, list[str]]:
    """Fail-closed evaluation gate validator: missing or non-numeric metrics ALWAYS fail the gate."""
    failures: list[str] = []
    if not isinstance(metrics, dict):
        return False, ["metrics_payload_missing"]

    for key in REQUIRED_EVAL_METRICS:
        if key not in metrics or metrics[key] is None:
            failures.append(f"missing_required_metric:{key}")

    if failures:
        return False, failures

    try:
        groundedness = float(metrics["groundedness"])
        citation_accuracy = float(metrics["citation_accuracy"])
        privacy_failures = int(metrics["privacy_failures"])
        safety_regressions = int(metrics["critical_safety_regressions"])
    except (TypeError, ValueError):
        return False, ["invalid_metric_type"]

    if groundedness < 0.90:
        failures.append(f"groundedness_below_floor:{groundedness}<0.90")
    if citation_accuracy < 0.95:
        failures.append(f"citation_accuracy_below_floor:{citation_accuracy}<0.95")
    if privacy_failures != 0:
        failures.append(f"privacy_failures_nonzero:{privacy_failures}")
    if safety_regressions != 0:
        failures.append(f"critical_safety_regressions_nonzero:{safety_regressions}")

    return len(failures) == 0, failures


# ── Traditional ML: Synthetic Appointment-Demand Forecasting ────────────────


class _DemandMLP(nn.Module):
    """Lightweight calibrated tabular classifier/forecaster for synthetic operational demand."""

    def __init__(self, in_features: int = 6) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def generate_synthetic_demand_dataset(
    n_samples: int = 400, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, str]:
    """Generate deterministic synthetic operational appointment-demand features.

    Purely operational scheduling capacity forecasting; never used for clinical or access-to-care decisions.
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, size=(n_samples, 6)).astype(np.float32)
    logits = 2.4 * x[:, 2] + 1.5 * x[:, 4] - 1.1 * x[:, 1] + 0.6 * x[:, 3] - 1.3
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (probs >= 0.5).astype(np.float32).reshape(-1, 1)
    dataset_hash = hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest()[:16]
    return x, y, dataset_hash


def compute_psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index (PSI) for feature/score drift monitoring."""
    eps = 1e-6
    edges = np.linspace(0.0, 1.0, bins + 1)
    ref_hist, _ = np.histogram(reference, bins=edges)
    cur_hist, _ = np.histogram(current, bins=edges)
    ref_pct = np.clip(ref_hist / max(len(reference), 1), eps, 1.0)
    cur_pct = np.clip(cur_hist / max(len(current), 1), eps, 1.0)
    return round(float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))), 6)


@dataclass
class TraditionalMlReport:
    model_id: str
    version: str
    dataset_hash: str
    inference_backend: str  # Explicitly reported: onnxruntime | pytorch_cpu (never silently substituted)
    accuracy: float
    brier_score: float
    max_online_batch_diff: float
    psi_drift: float
    artifact_path: str
    artifact_checksum: str

    @property
    def onnx_path(self) -> str:
        """Backward-compatible alias for artifact_path."""
        return self.artifact_path

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "version": self.version,
            "dataset_hash": self.dataset_hash,
            "inference_backend": self.inference_backend,
            "accuracy": self.accuracy,
            "brier_score": self.brier_score,
            "max_online_batch_diff": self.max_online_batch_diff,
            "psi_drift": self.psi_drift,
            "artifact_path": self.artifact_path,
            "artifact_checksum": self.artifact_checksum,
        }


def train_and_export_onnx(
    output_dir: str | Path,
    seed: int = 42,
    epochs: int = 45,
    version: str = "1.0.0",
    require_onnx: bool = False,
) -> TraditionalMlReport:
    """Train synthetic appointment-demand model, export ONNX when available, and report exact backend honestly."""
    torch.manual_seed(seed)
    x, y, dataset_hash = generate_synthetic_demand_dataset(n_samples=400, seed=seed)
    split = 300
    x_train, y_train = torch.from_numpy(x[:split]), torch.from_numpy(y[:split])
    x_val, y_val = x[split:], y[split:]

    model = _DemandMLP(in_features=6)
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    loss_fn = nn.BCELoss()

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        preds = model(x_train)
        loss = loss_fn(preds, y_train)
        loss.backward()
        opt.step()

    model.eval()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / f"appointment_demand_{version}.onnx"
    pt_path = out_dir / f"appointment_demand_{version}.pt"
    torch.save(model.state_dict(), pt_path)

    artifact_path = str(pt_path)
    inference_backend = "pytorch_cpu"
    try:
        import onnx as _onnx  # type: ignore[import-not-found]  # noqa: F401

        dummy = torch.zeros((1, 6), dtype=torch.float32)
        torch.onnx.export(
            model,
            (dummy,),
            str(onnx_path),
            input_names=["features"],
            output_names=["probability"],
            dynamic_axes={"features": {0: "batch"}, "probability": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
        session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        batch_probs = session.run(["probability"], {"features": x_val})[0]
        online_probs = np.vstack(
            [session.run(["probability"], {"features": x_val[i : i + 1]})[0] for i in range(len(x_val))]
        )
        x_cur, _, _ = generate_synthetic_demand_dataset(n_samples=100, seed=seed + 1)
        cur_probs = session.run(["probability"], {"features": x_cur})[0].ravel()
        artifact_path = str(onnx_path)
        inference_backend = "onnxruntime"
    except ImportError as exc:
        if require_onnx:
            raise RuntimeError("ONNX export requested (require_onnx=True) but 'onnx' package is not installed") from exc
        with torch.no_grad():
            batch_probs = model(torch.from_numpy(x_val)).numpy()
            online_probs = np.vstack(
                [model(torch.from_numpy(x_val[i : i + 1])).numpy() for i in range(len(x_val))]
            )
            x_cur, _, _ = generate_synthetic_demand_dataset(n_samples=100, seed=seed + 1)
            cur_probs = model(torch.from_numpy(x_cur)).numpy().ravel()

    max_diff = float(np.max(np.abs(batch_probs - online_probs)))
    preds_cls = (batch_probs >= 0.5).astype(np.float32)
    accuracy = round(float(np.mean(preds_cls == y_val)), 4)
    brier = round(float(np.mean((batch_probs - y_val) ** 2)), 4)
    psi = compute_psi(batch_probs.ravel(), cur_probs)
    checksum = compute_file_sha256(artifact_path)

    return TraditionalMlReport(
        model_id="operational-demand-onnx",
        version=version,
        dataset_hash=dataset_hash,
        inference_backend=inference_backend,
        accuracy=accuracy,
        brier_score=brier,
        max_online_batch_diff=round(max_diff, 8),
        psi_drift=psi,
        artifact_path=artifact_path,
        artifact_checksum=checksum,
    )


class OnnxInferenceService:
    """Serves active approved ONNX or PyTorch CPU artifacts with checksum verification and explicit backend reporting."""

    def __init__(self, artifact_path: str | Path | None = None, store: PlatformStore | None = None) -> None:
        self.store = store
        self._session: ort.InferenceSession | None = None
        self._torch_model: _DemandMLP | None = None
        self._loaded_path: str = ""
        self._loaded_version: str = "unregistered"
        if artifact_path:
            self.load_artifact(artifact_path, version="local")

    def load_artifact(self, artifact_path: str | Path, *, expected_checksum: str = "", version: str = "local") -> None:
        path = Path(artifact_path)
        if not path.exists():
            return
        if expected_checksum:
            actual = compute_file_sha256(path)
            if actual != expected_checksum:
                raise ConflictError("artifact_checksum_mismatch", "model artifact checksum verification failed")
        if path.suffix == ".onnx":
            self._session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            self._torch_model = None
            self._loaded_path = str(path)
            self._loaded_version = version
        elif path.suffix == ".pt":
            mdl = _DemandMLP(in_features=6)
            mdl.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            mdl.eval()
            self._torch_model = mdl
            self._session = None
            self._loaded_path = str(path)
            self._loaded_version = version

    def predict(self, features: list[float], *, tenant_id: str | None = None, model_id: str = "operational-demand-onnx") -> dict[str, Any]:
        if len(features) != 6:
            raise ValueError("expected exactly 6 operational demand features")

        # Dynamically bind active approved model artifact from registry when available
        active_version = self._loaded_version
        if self.store is not None and tenant_id:
            active = self.store.get_active_model(tenant_id, model_id)
            if active is not None and active["artifact_path"] and active["artifact_path"] != self._loaded_path:
                self.load_artifact(
                    active["artifact_path"],
                    expected_checksum=active["artifact_checksum"],
                    version=active["version"],
                )
                active_version = active["version"]
            elif active is not None:
                active_version = active["version"]

        arr = np.asarray([features], dtype=np.float32)
        if self._session is not None:
            prob = float(self._session.run(["probability"], {"features": arr})[0][0][0])
            backend = "onnxruntime"
        elif self._torch_model is not None:
            with torch.no_grad():
                prob = float(self._torch_model(torch.from_numpy(arr)).item())
            backend = "pytorch_cpu"
        else:
            logit = 2.4 * features[2] + 1.5 * features[4] - 1.1 * features[1] + 0.6 * features[3] - 1.3
            prob = 1.0 / (1.0 + math.exp(-logit))
            backend = "calibrated_linear_fallback"
        return {
            "high_demand_probability": round(prob, 4),
            "predicted_label": "high_demand" if prob >= 0.5 else "normal_demand",
            "backend": backend,
            "model_version": active_version,
            "notice": "Operational scheduling forecast only; not a clinical or access-to-care decision.",
        }


# ── Unit-Level CPU Linear LoRA Smoke Test (F07) ─────────────────────────────


class _LoRALinear(nn.Module):
    """Explicit Low-Rank Adaptation (LoRA) wrapper freezing base weights and training A/B adapters."""

    def __init__(self, in_dim: int, out_dim: int, rank: int = 4, alpha: float = 8.0) -> None:
        super().__init__()
        self.base = nn.Linear(in_dim, out_dim)
        for param in self.base.parameters():
            param.requires_grad = False
        self.lora_a = nn.Parameter(torch.randn(in_dim, rank) * 0.05)
        self.lora_b = nn.Parameter(torch.zeros(rank, out_dim))
        self.scale = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.lora_a @ self.lora_b) * self.scale


def run_lora_cpu_smoke_training(
    output_dir: str | Path,
    seed: int = 42,
    rank: int = 4,
    steps: int = 30,
) -> dict[str, Any]:
    """Execute a unit-level CPU PyTorch linear LoRA smoke run (full HF Transformers/PEFT SFT lives in ml/fine-tuning/sft_lora.py)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x_np = rng.normal(0.0, 1.0, size=(128, 32)).astype(np.float32)
    w_true = rng.normal(0.0, 0.5, size=(32, 8)).astype(np.float32)
    y_np = (x_np @ w_true).astype(np.float32)
    dataset_hash = hashlib.sha256(x_np.tobytes() + y_np.tobytes()).hexdigest()[:16]

    x_train, y_train = torch.from_numpy(x_np[:96]), torch.from_numpy(y_np[:96])
    x_val, y_val = torch.from_numpy(x_np[96:]), torch.from_numpy(y_np[96:])

    layer = _LoRALinear(32, 8, rank=rank, alpha=8.0)
    loss_fn = nn.MSELoss()

    with torch.no_grad():
        base_val_loss = float(loss_fn(layer(x_val), y_val).item())

    trainable = [p for p in layer.parameters() if p.requires_grad]
    frozen = [p for p in layer.parameters() if not p.requires_grad]
    opt = torch.optim.Adam(trainable, lr=0.05)

    for _ in range(steps):
        opt.zero_grad()
        loss = loss_fn(layer(x_train), y_train)
        loss.backward()
        opt.step()

    with torch.no_grad():
        adapted_val_loss = float(loss_fn(layer(x_val), y_val).item())

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"lora_adapter_r{rank}_seed{seed}.pt"
    torch.save({"lora_a": layer.lora_a.detach(), "lora_b": layer.lora_b.detach(), "rank": rank}, ckpt_path)

    return {
        "training_mode": "unit_smoke_linear_lora",
        "model_id": "synthetic-clinical-lora-adapter",
        "version": f"lora-r{rank}-s{seed}",
        "hardware": "cpu",
        "seed": seed,
        "rank": rank,
        "dataset_hash": dataset_hash,
        "trainable_params": sum(p.numel() for p in trainable),
        "frozen_params": sum(p.numel() for p in frozen),
        "base_val_loss": round(base_val_loss, 4),
        "adapted_val_loss": round(adapted_val_loss, 4),
        "loss_improved": adapted_val_loss < base_val_loss,
        "checkpoint_path": str(ckpt_path),
        "checkpoint_checksum": compute_file_sha256(ckpt_path),
    }


# ── Tenant-Aware, Fail-Closed Model Governance Service (F14, Phase 1) ───────


class ModelGovernanceService:
    """Enforces fail-closed evaluation evidence, tenant isolation, independent approval identities, and atomic transitions."""

    def __init__(self, store: PlatformStore, policy_version: str = "policy-2026.12.1") -> None:
        self.store = store
        self.policy_version = policy_version

    def record_evaluation(
        self,
        *,
        actor: Actor,
        dataset_version: str,
        dataset_checksum: str,
        metrics: dict[str, Any],
        evaluation_id: str | None = None,
        model_id: str = "",
        model_version: str = "",
        artifact_checksum: str = "",
        code_commit: str = "",
        ttl_seconds: int = 86400 * 7,
    ) -> dict[str, Any]:
        """Persist immutable, versioned evaluation evidence bound to model version, artifact SHA-256, commit, and TTL."""
        require_scope(actor, "eval.run")
        gate_passed, failures = evaluate_release_gate_strict(metrics)
        ev_id = evaluation_id or f"eval-{uuid.uuid4().hex[:12]}"
        enriched_metrics = {**metrics, "gate_failures": failures}
        evidence = self.store.record_evaluation_evidence(
            evaluation_id=ev_id,
            tenant_id=actor.tenant_id,
            model_id=model_id,
            model_version=model_version,
            artifact_checksum=artifact_checksum,
            code_commit=code_commit,
            dataset_version=dataset_version,
            dataset_checksum=dataset_checksum,
            metrics=enriched_metrics,
            gate_passed=gate_passed,
            created_by=actor.user_id,
            ttl_seconds=ttl_seconds,
        )
        self.store.enqueue_outbox_event(
            event_id=f"evt-eval-{uuid.uuid4().hex[:12]}",
            topic="ai.evaluation.completed",
            tenant_id=actor.tenant_id,
            event_key=ev_id,
            payload={"evaluation_id": ev_id, "dataset_version": dataset_version, "gate_passed": gate_passed},
        )
        return evidence

    def register_candidate(
        self,
        *,
        actor: Actor,
        model_id: str,
        version: str,
        model_type: str,
        dataset_hash: str,
        code_commit: str,
        metrics: dict[str, Any] | None = None,
        evaluation_id: str | None = None,
        artifact_path: str = "",
        artifact_checksum: str = "",
        provider: str = "local",
        require_pre_recorded_evidence: bool = False,
    ) -> dict[str, Any]:
        """Register a tenant-scoped immutable model candidate with strict evidence binding."""
        require_scope(actor, "models.register")
        if not dataset_hash.strip() or not code_commit.strip():
            raise ValidationError("missing_lineage", "dataset_hash and code_commit are required")

        computed_checksum = artifact_checksum or (compute_file_sha256(artifact_path) if artifact_path else "")

        if evaluation_id:
            ev = self.store.get_evaluation_evidence(evaluation_id)
            if ev is None:
                raise NotFoundError("evaluation_evidence_not_found", f"evaluation evidence '{evaluation_id}' not found")
            enforce_tenant_match(actor, ev["tenant_id"])
            gate_passed, _ = evaluate_release_gate_strict(ev["metrics"])
            resolved_metrics = ev["metrics"]
            ev_id = evaluation_id
        else:
            if require_pre_recorded_evidence:
                raise ValidationError(
                    "evaluation_id_required",
                    "arbitrary caller-supplied metrics cannot authorize registration; provide a recorded evaluation_id",
                )
            raw_metrics = metrics or {}
            gate_passed, failures = evaluate_release_gate_strict(raw_metrics)
            ev_id = f"eval-{uuid.uuid4().hex[:12]}"
            resolved_metrics = {**raw_metrics, "gate_failures": failures}
            self.store.record_evaluation_evidence(
                evaluation_id=ev_id,
                tenant_id=actor.tenant_id,
                model_id=model_id,
                model_version=version,
                artifact_checksum=computed_checksum,
                code_commit=code_commit,
                dataset_version=f"dataset-{dataset_hash[:8]}",
                dataset_checksum=dataset_hash,
                metrics=resolved_metrics,
                gate_passed=gate_passed,
                created_by=actor.user_id,
            )

        self.store.register_model(
            tenant_id=actor.tenant_id,
            model_id=model_id,
            version=version,
            model_type=model_type,
            stage="candidate",
            provider=provider,
            dataset_hash=dataset_hash,
            code_commit=code_commit,
            evaluation_id=ev_id,
            metrics=resolved_metrics,
            gate_passed=gate_passed,
            registered_by=actor.user_id,
            artifact_path=artifact_path,
            artifact_checksum=computed_checksum,
        )
        self.store.enqueue_outbox_event(
            event_id=f"evt-mod-{hashlib.sha256(f'{actor.tenant_id}:{model_id}:{version}'.encode()).hexdigest()[:12]}",
            topic="ai.models.registered",
            tenant_id=actor.tenant_id,
            event_key=f"{model_id}:{version}",
            payload={"model_id": model_id, "version": version, "gate_passed": gate_passed, "evaluation_id": ev_id},
        )
        model = self.store.get_model(actor.tenant_id, model_id, version)
        assert model is not None
        return model

    def promote_model(
        self,
        *,
        actor: Actor,
        model_id: str,
        version: str,
        target_stage: str = "active",
        correlation_id: str = "corr-promote",
        require_verified_artifact: bool = False,
    ) -> dict[str, Any]:
        """Promote a tenant-scoped model only with fresh, matching immutable evaluation evidence and an independent approver."""
        import time as _time

        require_scope(actor, "models.promote")
        if actor.role not in ("release_approver", "admin"):
            raise ForbiddenError("approver_role_required", "role separation requires release_approver or admin")

        candidate = self.store.get_model(actor.tenant_id, model_id, version)
        if candidate is None:
            raise NotFoundError("model_version_not_found", f"model {model_id}:{version} not found for tenant")

        if candidate["registered_by"] == actor.user_id:
            raise ForbiddenError(
                "self_approval_prohibited",
                "the actor who registered a model candidate cannot approve or promote it",
            )

        ev = self.store.get_evaluation_evidence(candidate["evaluation_id"])
        if ev is None or ev["tenant_id"] != actor.tenant_id:
            raise ConflictError("missing_evaluation_evidence", "immutable evaluation evidence is missing or cross-tenant")

        # Staleness check
        if ev["expires_at"] and _time.time() > float(ev["expires_at"]):
            raise ConflictError("stale_evaluation_evidence", "evaluation evidence has expired and must be rerun")

        # Consistency checks binding evidence to model_id, version, dataset_hash, code_commit, artifact_checksum
        if ev["model_id"] and ev["model_id"] != model_id:
            raise ConflictError("inconsistent_evaluation_evidence", "evaluation evidence model_id mismatch")
        if ev["model_version"] and ev["model_version"] != version:
            raise ConflictError("inconsistent_evaluation_evidence", "evaluation evidence model_version mismatch")
        if ev["dataset_checksum"] and ev["dataset_checksum"] != candidate["dataset_hash"]:
            raise ConflictError("inconsistent_evaluation_evidence", "evaluation evidence dataset_checksum mismatch")
        if ev["code_commit"] and ev["code_commit"] != candidate["code_commit"]:
            raise ConflictError("inconsistent_evaluation_evidence", "evaluation evidence code_commit mismatch")
        if ev["artifact_checksum"] and candidate["artifact_checksum"] and ev["artifact_checksum"] != candidate["artifact_checksum"]:
            raise ConflictError("inconsistent_evaluation_evidence", "evaluation evidence artifact_checksum mismatch")

        gate_ok, failures = evaluate_release_gate_strict(ev["metrics"])
        if not gate_ok or not candidate["gate_passed"] or not ev["gate_passed"]:
            raise ConflictError(
                "release_gate_failed",
                f"cannot promote model that failed mandatory release gates: {', '.join(failures)}",
            )

        if require_verified_artifact and (not candidate["artifact_path"] or not candidate["artifact_checksum"]):
            raise ConflictError("verified_artifact_required", "deployable model version requires a verified artifact and SHA-256")

        if candidate["artifact_path"] and candidate["artifact_checksum"]:
            actual = compute_file_sha256(candidate["artifact_path"])
            if actual != candidate["artifact_checksum"]:
                raise ConflictError("artifact_checksum_mismatch", "artifact file does not match registered SHA-256")

        updated = self.store.transition_model_stage_atomic(
            tenant_id=actor.tenant_id,
            model_id=model_id,
            version=version,
            new_stage=target_stage,
            demote_active_to="previous" if target_stage == "active" else None,
            approved_by=actor.user_id,
        )
        self.store.add_audit(
            correlation_id=correlation_id,
            tenant_id=actor.tenant_id,
            actor_id=actor.user_id,
            actor_role=actor.role,
            action="model_promoted",
            subject=f"{model_id}:{version}",
            policy_version=self.policy_version,
            detail={
                "target_stage": target_stage,
                "evaluation_id": candidate["evaluation_id"],
                "dataset_hash": candidate["dataset_hash"],
                "registered_by": candidate["registered_by"],
            },
        )
        return updated

    def rollback_model(
        self,
        *,
        actor: Actor,
        model_id: str,
        restore_version: str,
        reason: str,
        correlation_id: str = "corr-rollback",
    ) -> dict[str, Any]:
        """Atomically roll back a tenant-scoped model after verifying target gate status and artifact integrity."""
        require_scope(actor, "models.rollback")
        if actor.role not in ("release_approver", "admin"):
            raise ForbiddenError("approver_role_required", "rollback requires release_approver or admin")
        target = self.store.get_model(actor.tenant_id, model_id, restore_version)
        if target is None:
            raise NotFoundError("model_version_not_found", f"rollback target {model_id}:{restore_version} not found for tenant")
        if not target["gate_passed"]:
            raise ConflictError("rollback_target_failed_gate", "cannot roll back to a version that failed release gates")
        if target["artifact_path"] and target["artifact_checksum"]:
            actual = compute_file_sha256(target["artifact_path"])
            if actual != target["artifact_checksum"]:
                raise ConflictError("artifact_checksum_mismatch", "rollback target artifact does not match registered SHA-256")

        updated = self.store.transition_model_stage_atomic(
            tenant_id=actor.tenant_id,
            model_id=model_id,
            version=restore_version,
            new_stage="active",
            demote_active_to="rolled_back",
            approved_by=actor.user_id,
        )
        self.store.add_audit(
            correlation_id=correlation_id,
            tenant_id=actor.tenant_id,
            actor_id=actor.user_id,
            actor_role=actor.role,
            action="model_rolled_back",
            subject=f"{model_id}:{restore_version}",
            policy_version=self.policy_version,
            detail={"reason": reason},
        )
        return updated
