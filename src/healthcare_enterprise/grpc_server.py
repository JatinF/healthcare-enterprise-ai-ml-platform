"""Executable gRPC server and client using genuine binary Protobuf serialization (Priority 1: item 8)."""

from __future__ import annotations

import uuid
from concurrent import futures
from typing import Any

import grpc

from healthcare_enterprise.config import PlatformConfig
from healthcare_enterprise.errors import PlatformError
from healthcare_enterprise.identity import require_actor, require_scope
from healthcare_enterprise.ml_pipeline import OnnxInferenceService
from healthcare_enterprise.proto_bindings import (
    PredictRequestProto,
    PredictResponseProto,
    RagQueryRequestProto,
    RagQueryResponseProto,
)
from healthcare_enterprise.rag import CentralizedRagService
from healthcare_enterprise.store import PlatformStore


class HealthcareGrpcHandler(grpc.GenericRpcHandler):
    """Binary-Protobuf gRPC handler for InferenceService and RetrievalService."""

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

    def _handle_predict(self, request: Any, context: grpc.ServicerContext) -> Any:
        actor = self._authenticate(context, "inference.predict")
        model_id = request.model_id or "operational-demand-onnx"
        corr_id = request.correlation_id or f"corr-{uuid.uuid4().hex[:10]}"
        pred = self.ml.predict(list(request.features), tenant_id=actor.tenant_id, model_id=model_id)
        return PredictResponseProto(
            status="approved",
            high_demand_probability=float(pred["high_demand_probability"]),
            predicted_label=str(pred["predicted_label"]),
            model_version=f"{model_id}:{pred['model_version']}",
            policy_version=self.config.policy_version,
            correlation_id=corr_id,
        )

    def _handle_rag_query(self, request: Any, context: grpc.ServicerContext) -> Any:
        actor = self._authenticate(context, "rag.query")
        corr_id = request.correlation_id or f"corr-{uuid.uuid4().hex[:10]}"
        res = self.rag.query(
            tenant_id=actor.tenant_id,
            actor_role=actor.role,
            query=request.query,
            top_k=request.top_k or 3,
            mode=request.mode or "hybrid_rerank",
            min_groundedness=request.min_groundedness or 0.70,
        )
        resp = RagQueryResponseProto(
            status="abstained" if res.abstained else "approved",
            answer=res.answer,
            groundedness_score=float(res.groundedness_score),
            policy_version=self.config.policy_version,
            model_version="local-clinical-synth-v1:1.0.0",
            review_state="pending" if res.safety.requires_human_review else "not_required",
            correlation_id=corr_id,
        )
        for cit in res.citations:
            c = resp.citations.add()
            c.citation_id = str(cit["citation_id"])
            c.doc_id = str(cit["doc_id"])
            c.doc_version = str(cit["doc_version"])
            c.chunk_id = str(cit["chunk_id"])
            c.score = float(cit["score"])
        return resp

    def service(self, handler_call_details: grpc.HandlerCallDetails) -> grpc.RpcMethodHandler | None:
        method = handler_call_details.method
        if method == "/healthcare.ai.inference.v1.InferenceService/Predict":
            return grpc.unary_unary_rpc_method_handler(
                self._handle_predict,
                request_deserializer=PredictRequestProto.FromString,
                response_serializer=PredictResponseProto.SerializeToString,
            )
        if method == "/healthcare.ai.retrieval.v1.RetrievalService/Query":
            return grpc.unary_unary_rpc_method_handler(
                self._handle_rag_query,
                request_deserializer=RagQueryRequestProto.FromString,
                response_serializer=RagQueryResponseProto.SerializeToString,
            )
        return None


def start_grpc_server(
    store: PlatformStore,
    config: PlatformConfig | None = None,
    port: int = 0,
    artifact_path: str | None = None,
) -> tuple[grpc.Server, int]:
    """Start a real binary-Protobuf gRPC HTTP/2 server and return (server, bound_port)."""
    cfg = config or PlatformConfig()
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=8))
    server.add_generic_rpc_handlers((HealthcareGrpcHandler(store, cfg, artifact_path=artifact_path),))
    bound_port = server.add_insecure_port(f"127.0.0.1:{port}")
    server.start()
    return server, bound_port


class HealthcareGrpcClient:
    """Typed binary-Protobuf gRPC client invoking InferenceService.Predict and RetrievalService.Query."""

    def __init__(self, target: str, bearer_token: str) -> None:
        self._channel = grpc.insecure_channel(target)
        self._metadata = (("authorization", f"Bearer {bearer_token}"),)
        self._predict_rpc = self._channel.unary_unary(
            "/healthcare.ai.inference.v1.InferenceService/Predict",
            request_serializer=PredictRequestProto.SerializeToString,
            response_deserializer=PredictResponseProto.FromString,
        )
        self._rag_rpc = self._channel.unary_unary(
            "/healthcare.ai.retrieval.v1.RetrievalService/Query",
            request_serializer=RagQueryRequestProto.SerializeToString,
            response_deserializer=RagQueryResponseProto.FromString,
        )

    def predict(self, features: list[float], model_id: str = "operational-demand-onnx") -> dict[str, Any]:
        req = PredictRequestProto(model_id=model_id, features=features)
        resp = self._predict_rpc(req, metadata=self._metadata, timeout=5.0)
        return {
            "status": resp.status,
            "high_demand_probability": resp.high_demand_probability,
            "predicted_label": resp.predicted_label,
            "model_version": resp.model_version,
            "policy_version": resp.policy_version,
            "correlation_id": resp.correlation_id,
        }

    def rag_query(self, query: str, top_k: int = 3, mode: str = "hybrid_rerank") -> dict[str, Any]:
        req = RagQueryRequestProto(query=query, top_k=top_k, mode=mode, min_groundedness=0.70)
        resp = self._rag_rpc(req, metadata=self._metadata, timeout=5.0)
        return {
            "status": resp.status,
            "answer": resp.answer,
            "citations": [
                {
                    "citation_id": c.citation_id,
                    "doc_id": c.doc_id,
                    "doc_version": c.doc_version,
                    "chunk_id": c.chunk_id,
                    "score": c.score,
                }
                for c in resp.citations
            ],
            "groundedness_score": resp.groundedness_score,
            "policy_version": resp.policy_version,
            "model_version": resp.model_version,
            "review_state": resp.review_state,
            "correlation_id": resp.correlation_id,
        }

    def close(self) -> None:
        self._channel.close()
