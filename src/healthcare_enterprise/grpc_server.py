"""Executable gRPC server and client for InferenceService and RetrievalService (Phase 5: items 39-40).

Uses genuine grpcio HTTP/2 transport with Bearer metadata authentication, tenant derivation from
verified claims, and structured JSON-encoded payloads mirroring proto/inference.proto & proto/retrieval.proto.
"""

from __future__ import annotations

import json
import uuid
from concurrent import futures
from typing import Any

import grpc

from healthcare_enterprise.config import PlatformConfig
from healthcare_enterprise.errors import PlatformError
from healthcare_enterprise.identity import require_actor, require_scope
from healthcare_enterprise.ml_pipeline import OnnxInferenceService
from healthcare_enterprise.rag import CentralizedRagService
from healthcare_enterprise.store import PlatformStore


def _serialize(obj: dict[str, Any]) -> bytes:
    return json.dumps(obj, sort_keys=True).encode("utf-8")


def _deserialize(raw: bytes) -> dict[str, Any]:
    return dict(json.loads(raw.decode("utf-8")))


class HealthcareGrpcHandler(grpc.GenericRpcHandler):
    """Generic gRPC service handler implementing /healthcare.ai.inference.v1.InferenceService and RetrievalService."""

    def __init__(self, store: PlatformStore, config: PlatformConfig, artifact_path: str | None = None) -> None:
        self.store = store
        self.config = config
        self.rag = CentralizedRagService(store)
        self.ml = OnnxInferenceService(artifact_path=artifact_path, store=store)

    def _authenticate(self, context: grpc.ServicerContext, scope: str) -> Any:
        metadata = dict(context.invocation_metadata() or ())
        auth_header = metadata.get("authorization")
        try:
            actor = require_actor(str(auth_header) if auth_header else None, config=self.config)
            require_scope(actor, scope)
            return actor
        except PlatformError as exc:
            code = grpc.StatusCode.UNAUTHENTICATED if exc.status_code == 401 else grpc.StatusCode.PERMISSION_DENIED
            context.abort(code, exc.message)

    def _handle_predict(self, request: dict[str, Any], context: grpc.ServicerContext) -> dict[str, Any]:
        actor = self._authenticate(context, "inference.predict")
        features = [float(x) for x in request.get("features", [])]
        model_id = str(request.get("model_id", "operational-demand-onnx"))
        corr_id = str(request.get("correlation_id") or f"corr-{uuid.uuid4().hex[:10]}")
        pred = self.ml.predict(features, tenant_id=actor.tenant_id, model_id=model_id)
        return {
            "status": "approved",
            "high_demand_probability": pred["high_demand_probability"],
            "predicted_label": pred["predicted_label"],
            "backend": pred["backend"],
            "model_version": f"{model_id}:{pred['model_version']}",
            "policy_version": self.config.policy_version,
            "correlation_id": corr_id,
        }

    def _handle_rag_query(self, request: dict[str, Any], context: grpc.ServicerContext) -> dict[str, Any]:
        actor = self._authenticate(context, "rag.query")
        corr_id = str(request.get("correlation_id") or f"corr-{uuid.uuid4().hex[:10]}")
        res = self.rag.query(
            tenant_id=actor.tenant_id,
            actor_role=actor.role,
            query=str(request.get("query", "")),
            top_k=int(request.get("top_k", 3)),
            mode=str(request.get("mode", "hybrid_rerank")),
        )
        return {
            "status": "abstained" if res.abstained else "approved",
            "answer": res.answer,
            "citations": res.citations,
            "groundedness_score": res.groundedness_score,
            "claim_entailment_score": res.claim_entailment_score,
            "policy_version": self.config.policy_version,
            "model_version": "local-clinical-synth-v1:1.0.0",
            "review_state": "pending" if res.safety.requires_human_review else "not_required",
            "correlation_id": corr_id,
        }

    def service(self, handler_call_details: grpc.HandlerCallDetails) -> grpc.RpcMethodHandler | None:
        method = handler_call_details.method
        if method == "/healthcare.ai.inference.v1.InferenceService/Predict":
            return grpc.unary_unary_rpc_method_handler(
                self._handle_predict, request_deserializer=_deserialize, response_serializer=_serialize
            )
        if method == "/healthcare.ai.retrieval.v1.RetrievalService/Query":
            return grpc.unary_unary_rpc_method_handler(
                self._handle_rag_query, request_deserializer=_deserialize, response_serializer=_serialize
            )
        return None


def start_grpc_server(
    store: PlatformStore,
    config: PlatformConfig | None = None,
    port: int = 0,
    artifact_path: str | None = None,
) -> tuple[grpc.Server, int]:
    """Start a real gRPC HTTP/2 server (port=0 picks an ephemeral port) and return (server, bound_port)."""
    cfg = config or PlatformConfig()
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=8))
    server.add_generic_rpc_handlers((HealthcareGrpcHandler(store, cfg, artifact_path=artifact_path),))
    bound_port = server.add_insecure_port(f"127.0.0.1:{port}")
    server.start()
    return server, bound_port


class HealthcareGrpcClient:
    """Typed gRPC client invoking Predict and RetrievalService.Query over HTTP/2."""

    def __init__(self, target: str, bearer_token: str) -> None:
        self._channel = grpc.insecure_channel(target)
        self._metadata = (("authorization", f"Bearer {bearer_token}"),)
        self._predict_rpc = self._channel.unary_unary(
            "/healthcare.ai.inference.v1.InferenceService/Predict",
            request_serializer=_serialize,
            response_deserializer=_deserialize,
        )
        self._rag_rpc = self._channel.unary_unary(
            "/healthcare.ai.retrieval.v1.RetrievalService/Query",
            request_serializer=_serialize,
            response_deserializer=_deserialize,
        )

    def predict(self, features: list[float], model_id: str = "operational-demand-onnx") -> dict[str, Any]:
        return dict(self._predict_rpc({"model_id": model_id, "features": features}, metadata=self._metadata, timeout=5.0))

    def rag_query(self, query: str, top_k: int = 3, mode: str = "hybrid_rerank") -> dict[str, Any]:
        return dict(self._rag_rpc({"query": query, "top_k": top_k, "mode": mode}, metadata=self._metadata, timeout=5.0))

    def close(self) -> None:
        self._channel.close()
