"""Expanded Python Developer SDK for Healthcare Enterprise AI/ML Platform (F13, Phase 5: item 43-44)."""

from __future__ import annotations

from typing import Any

import httpx


class HealthcarePlatformClient:
    """Typed Python SDK supporting inference, RAG, self-service catalogs, governance, and reviews."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        bearer_token: str = "syn-clinician-northbridge",
        transport: httpx.BaseTransport | None = None,
        timeout: float = 15.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.bearer_token = bearer_token
        self._client = httpx.Client(
            base_url=self.base_url,
            headers={"Authorization": f"Bearer {bearer_token}"},
            transport=transport,
            timeout=timeout,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> HealthcarePlatformClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def health_ready(self) -> dict[str, Any]:
        resp = self._client.get("/health/ready")
        resp.raise_for_status()
        return dict(resp.json())

    def ingest_fhir(self, bundle: dict[str, Any]) -> dict[str, Any]:
        resp = self._client.post("/v1/fhir/ingest", json=bundle)
        resp.raise_for_status()
        return dict(resp.json())

    def rag_query(self, query: str, top_k: int = 3, mode: str = "hybrid_rerank") -> dict[str, Any]:
        resp = self._client.post("/v1/rag/query", json={"query": query, "top_k": top_k, "mode": mode})
        resp.raise_for_status()
        return dict(resp.json())

    def chat(self, prompt: str, model: str = "local-clinical-synth-v1", idempotency_key: str | None = None) -> dict[str, Any]:
        headers = {"Idempotency-Key": idempotency_key} if idempotency_key else {}
        resp = self._client.post(
            "/v1/chat/completions",
            json={"model": model, "messages": [{"role": "user", "content": prompt}]},
            headers=headers,
        )
        resp.raise_for_status()
        return dict(resp.json())

    def predict(self, features: list[float], model_id: str = "operational-demand-onnx") -> dict[str, Any]:
        resp = self._client.post("/v1/inference/predict", json={"features": features, "model_id": model_id})
        resp.raise_for_status()
        return dict(resp.json())

    def list_models(self) -> dict[str, Any]:
        resp = self._client.get("/v1/models")
        resp.raise_for_status()
        return dict(resp.json())

    def list_datasets(self) -> dict[str, Any]:
        resp = self._client.get("/v1/datasets")
        resp.raise_for_status()
        return dict(resp.json())

    def list_evaluations(self) -> dict[str, Any]:
        resp = self._client.get("/v1/evaluations")
        resp.raise_for_status()
        return dict(resp.json())

    def list_reviews(self, status: str | None = None) -> dict[str, Any]:
        params = {"status": status} if status else {}
        resp = self._client.get("/v1/reviews", params=params)
        resp.raise_for_status()
        return dict(resp.json())

    def register_model(self, payload: dict[str, Any]) -> dict[str, Any]:
        resp = self._client.post("/v1/models/register", json=payload)
        resp.raise_for_status()
        return dict(resp.json())

    def promote_model(self, model_id: str, version: str, target_stage: str = "active") -> dict[str, Any]:
        resp = self._client.post(
            "/v1/models/promote",
            json={"model_id": model_id, "version": version, "target_stage": target_stage},
        )
        resp.raise_for_status()
        return dict(resp.json())

    def rollback_model(self, model_id: str, restore_version: str, reason: str) -> dict[str, Any]:
        resp = self._client.post(
            "/v1/models/rollback",
            json={"model_id": model_id, "restore_version": restore_version, "reason": reason},
        )
        resp.raise_for_status()
        return dict(resp.json())

    def get_usage(self) -> dict[str, Any]:
        resp = self._client.get("/v1/usage")
        resp.raise_for_status()
        return dict(resp.json())

    def decide_review(self, review_id: str, decision: str, notes: str = "") -> dict[str, Any]:
        resp = self._client.post(
            f"/v1/reviews/{review_id}/decision",
            json={"decision": decision, "notes": notes},
        )
        resp.raise_for_status()
        return dict(resp.json())
