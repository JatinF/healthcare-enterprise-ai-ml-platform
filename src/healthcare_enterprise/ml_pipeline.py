"""Traditional ML (ONNX export/serving + drift), PyTorch LoRA smoke fine-tuning, and MLOps governance (F07, F08, F09, F14)."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

from healthcare_enterprise.errors import ConflictError, ForbiddenError, NotFoundError
from healthcare_enterprise.identity import Actor, require_scope
from healthcare_enterprise.store import PlatformStore

# ── Traditional ML: Synthetic Appointment-Demand Forecasting (ONNX) ─────────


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

    Features: [day_of_week_norm, lead_time_days_norm, clinic_load_ratio,
               is_telehealth, seasonal_index, prior_followup_ratio]
    Target: 1.0 if high-demand slot (>80% utilization), else 0.0.
    Not used for clinical or access-to-care decisions — purely operational capacity forecasting.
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
    accuracy: float
    brier_score: float
    max_online_batch_diff: float
    psi_drift: float
    onnx_path: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "version": self.version,
            "dataset_hash": self.dataset_hash,
            "accuracy": self.accuracy,
            "brier_score": self.brier_score,
            "max_online_batch_diff": self.max_online_batch_diff,
            "psi_drift": self.psi_drift,
            "onnx_path": self.onnx_path,
        }


def train_and_export_onnx(
    output_dir: str | Path,
    seed: int = 42,
    epochs: int = 45,
    version: str = "1.0.0",
) -> TraditionalMlReport:
    """Train synthetic appointment-demand model, export ONNX, verify ONNX Runtime online/batch parity & drift."""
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
    except Exception:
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

    return TraditionalMlReport(
        model_id="operational-demand-onnx",
        version=version,
        dataset_hash=dataset_hash,
        accuracy=accuracy,
        brier_score=brier,
        max_online_batch_diff=round(max_diff, 8),
        psi_drift=psi,
        onnx_path=artifact_path,
    )


class OnnxInferenceService:
    """Serves exported ONNX (or PyTorch CPU fallback) traditional ML models."""

    def __init__(self, onnx_path: str | Path | None = None) -> None:
        self._session: ort.InferenceSession | None = None
        self._torch_model: _DemandMLP | None = None
        if onnx_path and Path(onnx_path).exists():
            path = Path(onnx_path)
            if path.suffix == ".onnx":
                self._session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            elif path.suffix == ".pt":
                mdl = _DemandMLP(in_features=6)
                mdl.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
                mdl.eval()
                self._torch_model = mdl

    def predict(self, features: list[float]) -> dict[str, Any]:
        if len(features) != 6:
            raise ValueError("expected exactly 6 operational demand features")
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
            "notice": "Operational scheduling forecast only; not a clinical or access-to-care decision.",
        }


# ── PyTorch LoRA CPU Smoke Fine-Tuning (F07) ────────────────────────────────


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
    """Execute a real CPU PyTorch LoRA fine-tuning smoke run with base-vs-adapted loss comparison."""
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
    }


# ── Model Registry, Release Gates, Promotion & Rollback (F14) ──────────────


class ModelGovernanceService:
    """Enforces evaluation release gates, role-separated approval, promotion, and rollback."""

    def __init__(self, store: PlatformStore, policy_version: str = "policy-2026.12.1") -> None:
        self.store = store
        self.policy_version = policy_version

    def register_candidate(
        self,
        *,
        actor: Actor,
        model_id: str,
        version: str,
        model_type: str,
        dataset_hash: str,
        code_commit: str,
        metrics: dict[str, Any],
        artifact_path: str = "",
        provider: str = "local",
    ) -> dict[str, Any]:
        require_scope(actor, "models.register")
        gate_passed = (
            float(metrics.get("groundedness", 1.0)) >= 0.90
            and float(metrics.get("citation_accuracy", 1.0)) >= 0.95
            and int(metrics.get("privacy_failures", 0)) == 0
            and int(metrics.get("critical_safety_regressions", 0)) == 0
        )
        self.store.register_model(
            model_id=model_id,
            version=version,
            model_type=model_type,
            stage="candidate",
            provider=provider,
            dataset_hash=dataset_hash,
            code_commit=code_commit,
            metrics=metrics,
            gate_passed=gate_passed,
            artifact_path=artifact_path,
        )
        self.store.enqueue_outbox_event(
            event_id=f"evt-mod-{hashlib.sha256(f'{model_id}:{version}'.encode()).hexdigest()[:12]}",
            topic="ai.models.registered",
            tenant_id=actor.tenant_id,
            event_key=f"{model_id}:{version}",
            payload={"model_id": model_id, "version": version, "gate_passed": gate_passed},
        )
        model = self.store.get_model(model_id, version)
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
    ) -> dict[str, Any]:
        require_scope(actor, "models.promote")
        if actor.role not in ("release_approver", "admin"):
            raise ForbiddenError("approver_role_required", "role separation requires release_approver or admin")
        candidate = self.store.get_model(model_id, version)
        if candidate is None:
            raise NotFoundError("model_version_not_found", f"model {model_id}:{version} not found")
        if not candidate["gate_passed"]:
            raise ConflictError(
                "release_gate_failed",
                "cannot promote model that failed evaluation, privacy, or safety release gates",
            )
        # Demote currently active version of the same model_id to 'previous'
        if target_stage == "active":
            for existing in self.store.list_models(stage="active"):
                if existing["model_id"] == model_id and existing["version"] != version:
                    self.store.set_model_stage(model_id, existing["version"], "previous")

        self.store.set_model_stage(model_id, version, target_stage, approved_by=actor.user_id)
        self.store.add_audit(
            correlation_id=correlation_id,
            tenant_id=actor.tenant_id,
            actor_id=actor.user_id,
            actor_role=actor.role,
            action="model_promoted",
            subject=f"{model_id}:{version}",
            policy_version=self.policy_version,
            detail={"target_stage": target_stage, "dataset_hash": candidate["dataset_hash"]},
        )
        updated = self.store.get_model(model_id, version)
        assert updated is not None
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
        require_scope(actor, "models.rollback")
        target = self.store.get_model(model_id, restore_version)
        if target is None:
            raise NotFoundError("model_version_not_found", f"rollback target {model_id}:{restore_version} not found")
        for existing in self.store.list_models(stage="active"):
            if existing["model_id"] == model_id and existing["version"] != restore_version:
                self.store.set_model_stage(model_id, existing["version"], "rolled_back")
        self.store.set_model_stage(model_id, restore_version, "active", approved_by=actor.user_id)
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
        updated = self.store.get_model(model_id, restore_version)
        assert updated is not None
        return updated
