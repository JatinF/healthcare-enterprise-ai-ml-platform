"""Centralized Healthcare AI Gateway (FastAPI) with OIDC auth, actor-bound idempotency, self-service APIs, and review console."""

from __future__ import annotations

import collections
import json
import time
import uuid
from typing import Any

from fastapi import FastAPI, Header, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from healthcare_enterprise.config import PlatformConfig
from healthcare_enterprise.embeddings import create_embedding_provider
from healthcare_enterprise.errors import (
    PlatformError,
    QuotaExceededError,
    ServiceDisabledError,
)
from healthcare_enterprise.identity import (
    Actor,
    enforce_tenant_match,
    require_actor,
    require_scope,
)
from healthcare_enterprise.ingestion import FhirIngestionService
from healthcare_enterprise.jobs import EventAndJobProcessor
from healthcare_enterprise.ml_pipeline import ModelGovernanceService, OnnxInferenceService
from healthcare_enterprise.model_router import ModelRouter
from healthcare_enterprise.observability import PlatformTelemetry
from healthcare_enterprise.privacy import redact, scan_and_redact
from healthcare_enterprise.rag import CentralizedRagService
from healthcare_enterprise.safety import (
    DRAFT_CLINICAL_NOTICE,
    HumanReviewService,
    evaluate_clinical_safety,
)
from healthcare_enterprise.store import compute_request_fingerprint, create_store

# ── Typed Request Models ─────────────────────────────────────────────────────


class ChatMessage(BaseModel):
    role: str = Field(..., pattern="^(system|user|assistant)$")
    content: str = Field(..., min_length=1, max_length=16000)


class ChatCompletionRequest(BaseModel):
    model: str = "local-clinical-synth-v1"
    messages: list[ChatMessage] = Field(..., min_length=1)
    max_tokens: int = Field(default=512, ge=1, le=4096)
    stream: bool = False
    tenant_id: str | None = None


class EmbeddingRequest(BaseModel):
    model: str = "local-embed-hash-v1"
    input: list[str] = Field(..., min_length=1, max_length=64)
    tenant_id: str | None = None


class RagQueryRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=4000)
    top_k: int = Field(default=3, ge=1, le=20)
    mode: str = Field(default="hybrid_rerank", pattern="^(bm25|dense|hybrid_rrf|hybrid_rerank)$")
    min_groundedness: float = Field(default=0.70, ge=0.0, le=1.0)
    tenant_id: str | None = None


class PredictRequest(BaseModel):
    features: list[float] = Field(..., min_length=6, max_length=6)
    model_id: str = "operational-demand-onnx"
    tenant_id: str | None = None


class SummarizeRequest(BaseModel):
    document_text: str = Field(..., min_length=10, max_length=20000)
    model: str = "local-clinical-synth-v1"
    tenant_id: str | None = None


class JobSubmitRequest(BaseModel):
    job_type: str = Field(..., pattern="^(embed|evaluate|batch_predict|reindex)$")
    input_ref: str = Field(..., min_length=2, max_length=256)
    tenant_id: str | None = None


class ReviewDecisionRequest(BaseModel):
    decision: str = Field(..., pattern="^(approved|rejected)$")
    notes: str = Field(default="", max_length=2000)


class EmergencyDisableRequest(BaseModel):
    scope_type: str = Field(..., pattern="^(tenant|model)$")
    scope_id: str = Field(..., min_length=2, max_length=128)
    disabled: bool
    reason: str = Field(default="emergency safety action", max_length=500)


class EvaluationRecordRequest(BaseModel):
    dataset_version: str = Field(..., min_length=1, max_length=64)
    dataset_checksum: str = Field(..., min_length=4, max_length=128)
    metrics: dict[str, Any]
    model_id: str = ""
    model_version: str = ""
    artifact_checksum: str = ""
    code_commit: str = ""


class ModelRegisterRequest(BaseModel):
    model_id: str = Field(..., min_length=2, max_length=128)
    version: str = Field(..., min_length=1, max_length=64)
    model_type: str = Field(default="rag", max_length=64)
    dataset_hash: str = Field(..., min_length=4, max_length=128)
    code_commit: str = Field(..., min_length=2, max_length=64)
    metrics: dict[str, Any] = Field(default_factory=dict)
    evaluation_id: str | None = None
    artifact_path: str = ""
    artifact_checksum: str = ""


class ModelPromoteRequest(BaseModel):
    model_id: str
    version: str
    target_stage: str = Field(default="active", pattern="^(staging|canary|active)$")


class ModelRollbackRequest(BaseModel):
    model_id: str
    restore_version: str
    reason: str = Field(..., min_length=3, max_length=500)


# ── Per-tenant sliding-window rate limiter ───────────────────────────────────


class TenantQuotaLimiter:
    def __init__(self, limit_per_minute: int = 120) -> None:
        self.limit_per_minute = limit_per_minute
        self._buckets: dict[str, collections.deque[float]] = collections.defaultdict(collections.deque)

    def check(self, tenant_id: str) -> None:
        now = time.time()
        window_start = now - 60.0
        q = self._buckets[tenant_id]
        while q and q[0] < window_start:
            q.popleft()
        if len(q) >= self.limit_per_minute:
            raise QuotaExceededError("tenant rate limit exceeded")
        q.append(now)


# ── FastAPI Application Factory ──────────────────────────────────────────────


class PlatformServices:
    """Container bundling core services wired to configured SQLite/PostgreSQL, Redis, and Qdrant backends."""

    def __init__(self, store: Any, config: PlatformConfig, onnx_path: str | None = None) -> None:
        self.store = store
        self.config = config
        self.telemetry = PlatformTelemetry()
        if config.redis_url:
            from healthcare_enterprise.distributed import RedisQuotaLimiter

            self.quota: Any = RedisQuotaLimiter(config.redis_url, config.default_tenant_quota_per_minute)
        else:
            self.quota = TenantQuotaLimiter(config.default_tenant_quota_per_minute)
        self.embedder = create_embedding_provider(config.embedding_backend)
        qdrant_adapter = None
        if config.vector_backend == "qdrant":
            from healthcare_enterprise.vector_adapters import QdrantVectorAdapter

            qdrant_adapter = QdrantVectorAdapter(config.qdrant_url)
        self.rag = CentralizedRagService(store, embedder=self.embedder, qdrant_adapter=qdrant_adapter)
        self.router = ModelRouter(
            store,
            allow_external_providers=config.allow_external_providers,
            token_budget=config.default_token_budget,
            max_concurrent_requests=config.max_concurrent_requests,
            timeout_seconds=config.request_timeout_seconds,
            local_model_endpoint=config.local_model_endpoint,
            local_model_name=config.local_model_name,
        )
        self.reviews = HumanReviewService(
            store, policy_version=config.policy_version, ttl_seconds=config.review_ttl_seconds
        )
        self.ingestion = FhirIngestionService(store, policy_version=config.policy_version)
        self.jobs = EventAndJobProcessor(store)
        self.ml_inference = OnnxInferenceService(artifact_path=onnx_path, store=store)
        self.governance = ModelGovernanceService(store, policy_version=config.policy_version)


_CONSOLE_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Healthcare Enterprise AI/ML — Clinician Review & Governance Console</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 960px; margin: 2rem auto; padding: 0 1rem; color: #1f2937; }
  h1 { color: #0f172a; }
  .card { border: 1px solid #cbd5e1; border-radius: 8px; padding: 1rem; margin: 1rem 0; background: #f8fafc; }
  input, button { padding: 0.5rem; margin-right: 0.5rem; }
  pre { background: #0f172a; color: #e2e8f0; padding: 0.75rem; border-radius: 6px; overflow-x: auto; }
</style>
</head>
<body>
  <h1>Healthcare Enterprise AI/ML Platform — Review &amp; Governance Console</h1>
  <p><strong>Synthetic Data Only:</strong> Not a medical device or autonomous clinical decision system.</p>
  <div class="card">
    <label>Bearer Token: <input id="token" value="syn-admin-northbridge" size="34" /></label>
    <button onclick="loadAll()">Refresh Platform State</button>
  </div>
  <div class="card"><h2>Pending Human Reviews</h2><pre id="reviews">Click Refresh Platform State...</pre></div>
  <div class="card"><h2>Approved Models &amp; Registry</h2><pre id="models">...</pre></div>
  <div class="card"><h2>Immutable Evaluation Evidence</h2><pre id="evals">...</pre></div>
  <div class="card"><h2>Tenant Usage Telemetry</h2><pre id="usage">...</pre></div>
  <script>
    async function fetchJson(path) {
      const token = document.getElementById('token').value;
      const r = await fetch(path, { headers: { 'Authorization': 'Bearer ' + token } });
      return await r.json();
    }
    async function loadAll() {
      document.getElementById('reviews').textContent = JSON.stringify(await fetchJson('/v1/reviews'), null, 2);
      document.getElementById('models').textContent = JSON.stringify(await fetchJson('/v1/models'), null, 2);
      document.getElementById('evals').textContent = JSON.stringify(await fetchJson('/v1/evaluations'), null, 2);
      document.getElementById('usage').textContent = JSON.stringify(await fetchJson('/v1/usage'), null, 2);
    }
  </script>
</body>
</html>
"""


def create_gateway_app(
    store: Any | None = None,
    config: PlatformConfig | None = None,
    onnx_path: str | None = None,
) -> FastAPI:
    cfg = config or PlatformConfig.from_env()
    db = store if store is not None else create_store(cfg.database_url)
    svc = PlatformServices(db, cfg, onnx_path=onnx_path)

    app = FastAPI(
        title="Healthcare Enterprise AI/ML Platform Gateway",
        version="0.5.0",
        description="Governed clinical RAG, MLOps, inference, safety guardrails, and audit gateway (synthetic data only).",
    )
    app.state.services = svc

    @app.exception_handler(PlatformError)
    async def handle_platform_error(request: Request, exc: PlatformError) -> JSONResponse:
        corr_id = getattr(request.state, "correlation_id", f"corr-{uuid.uuid4().hex[:10]}")
        return JSONResponse(status_code=exc.status_code, content=exc.to_response(corr_id))

    @app.middleware("http")
    async def correlation_and_timing_middleware(request: Request, call_next: Any) -> Response:
        corr_id = request.headers.get("X-Correlation-ID") or f"corr-{uuid.uuid4().hex[:12]}"
        request.state.correlation_id = corr_id
        start = time.perf_counter()
        response: Response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
        response.headers["X-Correlation-ID"] = corr_id
        response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
        tenant = getattr(request.state, "tenant_id", "anonymous")
        svc.telemetry.observe_request(request.url.path, response.status_code, tenant, elapsed_ms)
        if tenant != "anonymous":
            svc.store.add_trace(
                trace_id=f"tr-{uuid.uuid4().hex[:12]}",
                correlation_id=corr_id,
                tenant_id=tenant,
                endpoint=request.url.path,
                status_code=response.status_code,
                latency_ms=elapsed_ms,
                spans=[svc.telemetry.new_trace_span(request.url.path, start, {"status_code": response.status_code})],
            )
        return response

    def _auth_and_guard(
        request: Request,
        authorization: str | None,
        scope: str,
        requested_tenant: str | None = None,
    ) -> Actor:
        actor = require_actor(authorization, config=cfg)
        request.state.tenant_id = actor.tenant_id
        if svc.store.is_disabled("tenant", actor.tenant_id):
            raise ServiceDisabledError("tenant is disabled by control plane emergency kill-switch")
        enforce_tenant_match(actor, requested_tenant)
        require_scope(actor, scope)
        svc.quota.check(actor.tenant_id)
        return actor

    # ── Operations & Governance Console ─────────────────────────────────────

    @app.get("/health/live")
    async def health_live() -> dict[str, Any]:
        return {"status": "alive", "profile": cfg.profile, "env": cfg.env}

    @app.get("/health/ready")
    async def health_ready() -> dict[str, Any]:
        db_ok = svc.store.health_check()
        if not db_ok:
            raise ServiceDisabledError("database not ready")
        return {
            "status": "ready",
            "database": "ok",
            "policy_version": cfg.policy_version,
            "embedding_backend": svc.embedder.backend_name,
        }

    @app.get("/metrics")
    async def metrics(authorization: str | None = Header(default=None)) -> Response:
        require_actor(authorization, config=cfg)
        return Response(content=svc.telemetry.render_prometheus(), media_type="text/plain; version=0.0.4")

    @app.get("/console", response_class=HTMLResponse)
    async def governance_console() -> HTMLResponse:
        return HTMLResponse(content=_CONSOLE_HTML)

    # ── Core AI & Healthcare Endpoints ──────────────────────────────────────

    @app.post("/v1/chat/completions")
    async def chat_completions(
        req: ChatCompletionRequest,
        request: Request,
        authorization: str | None = Header(default=None),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> Any:
        actor = _auth_and_guard(request, authorization, "chat.invoke", req.tenant_id)
        corr_id = request.state.correlation_id
        fingerprint = compute_request_fingerprint(req.model_dump())

        if idempotency_key and not req.stream:
            cached = svc.store.get_idempotent_response(
                tenant_id=actor.tenant_id,
                actor_id=actor.user_id,
                endpoint="/v1/chat/completions",
                idempotency_key=idempotency_key,
                request_fingerprint=fingerprint,
            )
            if cached is not None:
                return JSONResponse(status_code=cached[0], content=cached[1])

        joined_prompt = "\n".join(m.content for m in req.messages)
        safety = evaluate_clinical_safety(
            query=joined_prompt,
            response_text="",
            groundedness_score=1.0,
            citations=[],
            allowed_doc_ids=None,
        )

        if safety.abstain:
            svc.telemetry.observe_abstention(safety.risk_level)
            review = svc.reviews.enqueue_review(
                tenant_id=actor.tenant_id,
                correlation_id=corr_id,
                reason=",".join(safety.reasons),
                risk_level=safety.risk_level,
                model_version=f"{req.model}:1.0.0",
                summary=joined_prompt[:200],
                citations=[],
            )
            body = {
                "status": "abstained",
                "content": safety.safe_message,
                "citations": [],
                "policy_version": cfg.policy_version,
                "model_version": f"{req.model}:1.0.0",
                "review_state": review["status"],
                "review_id": review["review_id"],
                "correlation_id": corr_id,
            }
            if idempotency_key:
                svc.store.save_idempotent_response(
                    tenant_id=actor.tenant_id,
                    actor_id=actor.user_id,
                    endpoint="/v1/chat/completions",
                    idempotency_key=idempotency_key,
                    request_fingerprint=fingerprint,
                    status_code=200,
                    response=body,
                )
            return body

        result = svc.router.invoke(
            model_id=req.model,
            prompt=joined_prompt,
            capability="chat",
            max_tokens=req.max_tokens,
            tenant_id=actor.tenant_id,
        )
        if result["phi_detected"] or result["pii_detected"]:
            svc.telemetry.observe_phi_redaction("chat_input")

        svc.store.record_usage(
            tenant_id=actor.tenant_id,
            actor_id=actor.user_id,
            endpoint="/v1/chat/completions",
            model_id=result["model_id"],
            prompt_tokens=result["prompt_tokens"],
            completion_tokens=result["completion_tokens"],
            cost_usd=result["cost_usd"],
            latency_ms=result["latency_ms"],
        )
        svc.store.add_audit(
            correlation_id=corr_id,
            tenant_id=actor.tenant_id,
            actor_id=actor.user_id,
            actor_role=actor.role,
            action="chat_completion",
            subject=result["model_id"],
            policy_version=cfg.policy_version,
            phi_detected=result["phi_detected"],
            pii_detected=result["pii_detected"],
            detail={"failover_used": result["failover_used"], "backend_type": result["backend_type"]},
        )

        if req.stream:
            async def _sse_stream() -> Any:
                for token in result["content"].split(" "):
                    chunk = json.dumps({"delta": token + " ", "correlation_id": corr_id})
                    yield f"data: {chunk}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(_sse_stream(), media_type="text/event-stream")

        body = {
            "status": "approved",
            "content": redact(result["content"]),
            "citations": [],
            "policy_version": cfg.policy_version,
            "model_version": f"{result['model_id']}:{result['model_version']}",
            "backend_type": result["backend_type"],
            "review_state": "not_required",
            "correlation_id": corr_id,
            "failover_used": result["failover_used"],
            "usage": {
                "prompt_tokens": result["prompt_tokens"],
                "completion_tokens": result["completion_tokens"],
                "cost_usd": result["cost_usd"],
            },
        }
        if idempotency_key:
            svc.store.save_idempotent_response(
                tenant_id=actor.tenant_id,
                actor_id=actor.user_id,
                endpoint="/v1/chat/completions",
                idempotency_key=idempotency_key,
                request_fingerprint=fingerprint,
                status_code=200,
                response=body,
            )
        return body

    @app.post("/v1/embeddings")
    async def create_embeddings(
        req: EmbeddingRequest,
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        actor = _auth_and_guard(request, authorization, "embeddings.create", req.tenant_id)
        corr_id = request.state.correlation_id
        vectors = []
        total_tokens = 0
        for idx, text in enumerate(req.input):
            sanitized = scan_and_redact(text)
            if sanitized.has_protected_data:
                svc.telemetry.observe_phi_redaction("embeddings_input")
            vec = svc.embedder.embed(sanitized.redacted_text)
            vectors.append({"index": idx, "embedding": vec})
            total_tokens += max(1, len(sanitized.redacted_text.split()))
        svc.store.record_usage(
            tenant_id=actor.tenant_id,
            actor_id=actor.user_id,
            endpoint="/v1/embeddings",
            model_id=req.model,
            prompt_tokens=total_tokens,
            completion_tokens=0,
            cost_usd=0.0,
            latency_ms=1.0,
        )
        return {
            "status": "approved",
            "model_version": f"{req.model}:1.0.0",
            "embedding_backend": svc.embedder.backend_name,
            "policy_version": cfg.policy_version,
            "review_state": "not_required",
            "correlation_id": corr_id,
            "data": vectors,
        }

    @app.post("/v1/rag/query")
    async def rag_query(
        req: RagQueryRequest,
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        actor = _auth_and_guard(request, authorization, "rag.query", req.tenant_id)
        corr_id = request.state.correlation_id
        scan = scan_and_redact(req.query)
        if scan.has_protected_data:
            svc.telemetry.observe_phi_redaction("rag_query")

        rag_res = svc.rag.query(
            tenant_id=actor.tenant_id,
            actor_role=actor.role,
            query=scan.redacted_text,
            top_k=req.top_k,
            mode=req.mode,
            min_groundedness=req.min_groundedness,
        )

        review_state = "not_required"
        review_id: str | None = None
        if rag_res.safety.requires_human_review:
            svc.telemetry.observe_abstention(rag_res.safety.risk_level)
            review = svc.reviews.enqueue_review(
                tenant_id=actor.tenant_id,
                correlation_id=corr_id,
                reason=",".join(rag_res.safety.reasons),
                risk_level=rag_res.safety.risk_level,
                model_version="local-clinical-synth-v1:1.0.0",
                summary=rag_res.answer[:240],
                citations=rag_res.citations,
            )
            review_state = review["status"]
            review_id = review["review_id"]

        svc.store.add_audit(
            correlation_id=corr_id,
            tenant_id=actor.tenant_id,
            actor_id=actor.user_id,
            actor_role=actor.role,
            action="rag_query",
            subject=req.mode,
            policy_version=cfg.policy_version,
            phi_detected=scan.phi_detected,
            pii_detected=scan.pii_detected,
            detail={
                "abstained": rag_res.abstained,
                "groundedness": rag_res.groundedness_score,
                "claim_entailment": rag_res.claim_entailment_score,
                "citation_count": len(rag_res.citations),
                "review_state": review_state,
            },
        )
        return {
            "status": "abstained" if rag_res.abstained else "approved",
            "answer": rag_res.answer,
            "citations": rag_res.citations,
            "groundedness_score": rag_res.groundedness_score,
            "claim_entailment_score": rag_res.claim_entailment_score,
            "claim_verifications": rag_res.claim_verifications,
            "embedding_backend": rag_res.embedding_backend,
            "retrieval_mode": rag_res.retrieval_mode,
            "policy_version": cfg.policy_version,
            "model_version": "local-clinical-synth-v1:1.0.0",
            "review_state": review_state,
            "review_id": review_id,
            "correlation_id": corr_id,
        }

    @app.post("/v1/inference/predict")
    async def inference_predict(
        req: PredictRequest,
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        actor = _auth_and_guard(request, authorization, "inference.predict", req.tenant_id)
        corr_id = request.state.correlation_id
        pred = svc.ml_inference.predict(req.features, tenant_id=actor.tenant_id, model_id=req.model_id)
        svc.store.add_audit(
            correlation_id=corr_id,
            tenant_id=actor.tenant_id,
            actor_id=actor.user_id,
            actor_role=actor.role,
            action="traditional_ml_predict",
            subject=req.model_id,
            policy_version=cfg.policy_version,
            detail={"predicted_label": pred["predicted_label"], "backend": pred["backend"]},
        )
        return {
            "status": "approved",
            "prediction": pred,
            "citations": [],
            "policy_version": cfg.policy_version,
            "model_version": f"{req.model_id}:{pred['model_version']}",
            "review_state": "not_required",
            "correlation_id": corr_id,
        }

    @app.post("/v1/documents/summarize")
    async def summarize_document(
        req: SummarizeRequest,
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        actor = _auth_and_guard(request, authorization, "documents.summarize", req.tenant_id)
        corr_id = request.state.correlation_id
        scan = scan_and_redact(req.document_text)
        if scan.has_protected_data:
            svc.telemetry.observe_phi_redaction("summarize_input")
        result = svc.router.invoke(
            model_id=req.model, prompt=scan.redacted_text, capability="summarize", tenant_id=actor.tenant_id
        )
        return {
            "status": "approved",
            "summary": f"{redact(result['content'])} ({DRAFT_CLINICAL_NOTICE})",
            "citations": [],
            "phi_redacted": scan.has_protected_data,
            "policy_version": cfg.policy_version,
            "model_version": f"{result['model_id']}:{result['model_version']}",
            "review_state": "not_required",
            "correlation_id": corr_id,
        }

    @app.post("/v1/jobs")
    async def submit_job(
        req: JobSubmitRequest,
        request: Request,
        authorization: str | None = Header(default=None),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> Any:
        actor = _auth_and_guard(request, authorization, "jobs.write", req.tenant_id)
        corr_id = request.state.correlation_id
        fingerprint = compute_request_fingerprint(req.model_dump())
        if idempotency_key:
            cached = svc.store.get_idempotent_response(
                tenant_id=actor.tenant_id,
                actor_id=actor.user_id,
                endpoint="/v1/jobs",
                idempotency_key=idempotency_key,
                request_fingerprint=fingerprint,
            )
            if cached is not None:
                return JSONResponse(status_code=cached[0], content=cached[1])
        job = svc.jobs.submit_job(
            actor=actor, job_type=req.job_type, input_ref=req.input_ref, idempotency_key=idempotency_key
        )
        body = {
            "status": job["status"],
            "job": job,
            "policy_version": cfg.policy_version,
            "correlation_id": corr_id,
        }
        if idempotency_key:
            svc.store.save_idempotent_response(
                tenant_id=actor.tenant_id,
                actor_id=actor.user_id,
                endpoint="/v1/jobs",
                idempotency_key=idempotency_key,
                request_fingerprint=fingerprint,
                status_code=200,
                response=body,
            )
        return body

    @app.get("/v1/jobs/{job_id}")
    async def get_job(
        job_id: str,
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        actor = _auth_and_guard(request, authorization, "jobs.read")
        job = svc.jobs.get_scoped_job(actor=actor, job_id=job_id)
        return {
            "status": job["status"],
            "job": job,
            "policy_version": cfg.policy_version,
            "correlation_id": request.state.correlation_id,
        }

    # ── Self-Service Catalog, Governance & Reviews (Phase 5: items 44-45) ───

    @app.get("/v1/models")
    async def list_models(
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        actor = _auth_and_guard(request, authorization, "models.read")
        return {
            "status": "approved",
            "serving_catalog": svc.router.list_catalog(),
            "registered_models": svc.store.list_models(tenant_id=actor.tenant_id),
            "policy_version": cfg.policy_version,
            "correlation_id": request.state.correlation_id,
        }

    @app.post("/v1/models/register")
    async def register_model_endpoint(
        req: ModelRegisterRequest,
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        actor = _auth_and_guard(request, authorization, "models.register")
        model = svc.governance.register_candidate(
            actor=actor,
            model_id=req.model_id,
            version=req.version,
            model_type=req.model_type,
            dataset_hash=req.dataset_hash,
            code_commit=req.code_commit,
            metrics=req.metrics,
            evaluation_id=req.evaluation_id,
            artifact_path=req.artifact_path,
            artifact_checksum=req.artifact_checksum,
            require_pre_recorded_evidence=True,
        )
        return {"status": "registered", "model": model, "correlation_id": request.state.correlation_id}

    @app.post("/v1/models/promote")
    async def promote_model_endpoint(
        req: ModelPromoteRequest,
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        actor = _auth_and_guard(request, authorization, "models.promote")
        updated = svc.governance.promote_model(
            actor=actor,
            model_id=req.model_id,
            version=req.version,
            target_stage=req.target_stage,
            correlation_id=request.state.correlation_id,
            require_verified_artifact=(req.target_stage == "active"),
        )
        return {"status": "promoted", "model": updated, "correlation_id": request.state.correlation_id}

    @app.post("/v1/models/rollback")
    async def rollback_model_endpoint(
        req: ModelRollbackRequest,
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        actor = _auth_and_guard(request, authorization, "models.rollback")
        updated = svc.governance.rollback_model(
            actor=actor,
            model_id=req.model_id,
            restore_version=req.restore_version,
            reason=req.reason,
            correlation_id=request.state.correlation_id,
        )
        return {"status": "rolled_back", "model": updated, "correlation_id": request.state.correlation_id}

    @app.get("/v1/datasets")
    async def list_datasets(
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        actor = _auth_and_guard(request, authorization, "models.read")
        return {
            "status": "approved",
            "datasets": svc.store.list_dataset_lineage(tenant_id=actor.tenant_id),
            "correlation_id": request.state.correlation_id,
        }

    @app.get("/v1/evaluations")
    async def list_evaluations(
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        actor = _auth_and_guard(request, authorization, "models.read")
        return {
            "status": "approved",
            "evaluations": svc.store.list_evaluation_evidence(tenant_id=actor.tenant_id),
            "correlation_id": request.state.correlation_id,
        }

    @app.post("/v1/evaluations")
    async def record_evaluation_endpoint(
        req: EvaluationRecordRequest,
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        actor = _auth_and_guard(request, authorization, "eval.run")
        evidence = svc.governance.record_evaluation(
            actor=actor,
            dataset_version=req.dataset_version,
            dataset_checksum=req.dataset_checksum,
            metrics=req.metrics,
            model_id=req.model_id,
            model_version=req.model_version,
            artifact_checksum=req.artifact_checksum,
            code_commit=req.code_commit,
        )
        return {"status": "recorded", "evaluation": evidence, "correlation_id": request.state.correlation_id}

    @app.get("/v1/reviews")
    async def list_reviews(
        request: Request,
        status: str | None = None,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        actor = _auth_and_guard(request, authorization, "reviews.read")
        return {
            "status": "approved",
            "reviews": svc.store.list_reviews(tenant_id=actor.tenant_id, status=status),
            "correlation_id": request.state.correlation_id,
        }

    @app.get("/v1/usage")
    async def get_usage(
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        actor = _auth_and_guard(request, authorization, "usage.read")
        return {
            "status": "approved",
            "usage": svc.store.get_tenant_usage(actor.tenant_id),
            "policy_version": cfg.policy_version,
            "correlation_id": request.state.correlation_id,
        }

    @app.post("/v1/reviews/{review_id}/decision")
    async def decide_review(
        review_id: str,
        req: ReviewDecisionRequest,
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        actor = _auth_and_guard(request, authorization, "reviews.decide")
        updated = svc.reviews.decide_review(
            actor=actor, review_id=review_id, decision=req.decision, notes=req.notes
        )
        return {
            "status": updated["status"],
            "review": updated,
            "policy_version": cfg.policy_version,
            "correlation_id": request.state.correlation_id,
        }

    @app.post("/v1/fhir/ingest")
    async def ingest_fhir(
        bundle: dict[str, Any],
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        actor = _auth_and_guard(request, authorization, "fhir.ingest")
        report = svc.ingestion.ingest_bundle(
            tenant_id=actor.tenant_id,
            actor_id=actor.user_id,
            actor_role=actor.role,
            bundle=bundle,
            correlation_id=request.state.correlation_id,
        )
        indexed_chunks = svc.rag.index_fhir_documents(actor.tenant_id)
        return {
            "status": "quarantined" if report.quarantined > 0 else "accepted",
            "report": report.to_dict(),
            "indexed_chunks": indexed_chunks,
            "policy_version": cfg.policy_version,
            "correlation_id": request.state.correlation_id,
        }

    @app.post("/v1/control/disable")
    async def emergency_disable(
        req: EmergencyDisableRequest,
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        actor = _auth_and_guard(request, authorization, "control.disable")
        svc.store.set_emergency_disable(
            req.scope_type, req.scope_id, req.disabled, req.reason, actor.user_id
        )
        svc.store.add_audit(
            correlation_id=request.state.correlation_id,
            tenant_id=actor.tenant_id,
            actor_id=actor.user_id,
            actor_role=actor.role,
            action="emergency_disable_updated",
            subject=f"{req.scope_type}:{req.scope_id}",
            policy_version=cfg.policy_version,
            detail={"disabled": req.disabled, "reason": req.reason},
        )
        return {
            "status": "updated",
            "scope_type": req.scope_type,
            "scope_id": req.scope_id,
            "disabled": req.disabled,
            "policy_version": cfg.policy_version,
            "correlation_id": request.state.correlation_id,
        }

    return app


def main() -> None:
    import uvicorn

    cfg = PlatformConfig.from_env()
    app = create_gateway_app(config=cfg)
    uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
