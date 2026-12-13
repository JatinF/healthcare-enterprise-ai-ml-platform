"""Governed model router with provider-independent adapters, policy-checked failover, timeouts, and backpressure (F06, Phase 1/3)."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any

import httpx

from healthcare_enterprise.errors import (
    NotFoundError,
    PolicyBlockedError,
    QuotaExceededError,
    ServiceDisabledError,
    ValidationError,
)
from healthcare_enterprise.privacy import scan_and_redact
from healthcare_enterprise.store import PlatformStore


@dataclass
class ModelAdapterSpec:
    model_id: str
    version: str
    provider: str  # local | local_http | external
    backend_type: str  # deterministic_test_adapter | local_llm_http | external_http
    capabilities: tuple[str, ...]
    max_tokens: int
    cost_per_1k_tokens: float
    healthy: bool = True
    fallback_model_id: str | None = None
    endpoint_url: str = ""


class ModelRouter:
    """Routes inference requests with capability matching, backpressure, and policy validation on EVERY fallback path."""

    def __init__(
        self,
        store: PlatformStore,
        allow_external_providers: bool = False,
        token_budget: int = 4096,
        max_concurrent_requests: int = 32,
        timeout_seconds: float = 15.0,
        local_model_endpoint: str = "",
        local_model_name: str = "",
    ) -> None:
        self.store = store
        self.allow_external_providers = allow_external_providers
        self.token_budget = token_budget
        self.timeout_seconds = timeout_seconds
        self._semaphore = threading.BoundedSemaphore(value=max(1, max_concurrent_requests))
        self._adapters: dict[str, ModelAdapterSpec] = {
            "local-clinical-synth-v1": ModelAdapterSpec(
                model_id="local-clinical-synth-v1",
                version="1.0.0",
                provider="local",
                backend_type="deterministic_test_adapter",
                capabilities=("chat", "summarize", "rag"),
                max_tokens=4096,
                cost_per_1k_tokens=0.0,
                healthy=True,
                fallback_model_id="local-clinical-fallback-v1",
            ),
            "local-clinical-fallback-v1": ModelAdapterSpec(
                model_id="local-clinical-fallback-v1",
                version="1.0.0",
                provider="local",
                backend_type="deterministic_test_adapter",
                capabilities=("chat", "summarize", "rag"),
                max_tokens=4096,
                cost_per_1k_tokens=0.0,
                healthy=True,
                fallback_model_id=None,
            ),
            "local-embed-hash-v1": ModelAdapterSpec(
                model_id="local-embed-hash-v1",
                version="1.0.0",
                provider="local",
                backend_type="feature_hash_embedding",
                capabilities=("embeddings",),
                max_tokens=8192,
                cost_per_1k_tokens=0.0,
                healthy=True,
            ),
            "external-llm-restricted": ModelAdapterSpec(
                model_id="external-llm-restricted",
                version="1.0.0",
                provider="external",
                backend_type="external_http",
                capabilities=("chat", "summarize"),
                max_tokens=8192,
                cost_per_1k_tokens=0.002,
                healthy=True,
                fallback_model_id="local-clinical-synth-v1",
            ),
        }
        if local_model_endpoint:
            self._adapters["local-openweight-llm"] = ModelAdapterSpec(
                model_id="local-openweight-llm",
                version=local_model_name or "ollama-vllm-local",
                provider="local_http",
                backend_type="local_llm_http",
                capabilities=("chat", "summarize", "rag"),
                max_tokens=4096,
                cost_per_1k_tokens=0.0,
                healthy=True,
                fallback_model_id="local-clinical-fallback-v1",
                endpoint_url=local_model_endpoint.rstrip("/"),
            )

    def register_adapter(self, spec: ModelAdapterSpec) -> None:
        self._adapters[spec.model_id] = spec

    def list_catalog(self) -> list[dict[str, Any]]:
        return [
            {
                "model_id": spec.model_id,
                "version": spec.version,
                "provider": spec.provider,
                "backend_type": spec.backend_type,
                "capabilities": list(spec.capabilities),
                "max_tokens": spec.max_tokens,
                "cost_per_1k_tokens": spec.cost_per_1k_tokens,
                "healthy": spec.healthy,
                "disabled": self.store.is_disabled("model", spec.model_id),
            }
            for spec in self._adapters.values()
        ]

    def set_health(self, model_id: str, healthy: bool) -> None:
        if model_id not in self._adapters:
            raise NotFoundError("model_not_found", f"unknown model '{model_id}'")
        self._adapters[model_id].healthy = healthy

    def _validate_adapter_policy(
        self,
        spec: ModelAdapterSpec,
        *,
        capability: str,
        has_protected_data: bool,
    ) -> None:
        """Enforce capability, kill-switch, and provider/PHI policy on both primary and fallback adapters."""
        if capability not in spec.capabilities:
            raise ValidationError("capability_mismatch", f"model '{spec.model_id}' does not support '{capability}'")
        if self.store.is_disabled("model", spec.model_id):
            raise ServiceDisabledError(f"model '{spec.model_id}' is emergency-disabled")
        if spec.provider == "external":
            if not self.allow_external_providers:
                raise PolicyBlockedError("external_provider_disallowed", "external model providers are disabled by policy")
            if has_protected_data:
                raise PolicyBlockedError(
                    "phi_external_transfer_blocked",
                    "protected synthetic PHI/PII cannot be transmitted to an external provider",
                )

    def invoke(
        self,
        *,
        model_id: str,
        prompt: str,
        capability: str = "chat",
        max_tokens: int = 512,
        tenant_id: str | None = None,
    ) -> dict[str, Any]:
        """Route and execute a model invocation with backpressure and fail-closed policy on primary and fallback paths."""
        if model_id not in self._adapters:
            raise NotFoundError("model_not_found", f"model '{model_id}' is not in the approved catalog")
        if max_tokens <= 0 or max_tokens > self.token_budget:
            raise ValidationError("token_budget_exceeded", f"max_tokens must be between 1 and {self.token_budget}")

        if not self._semaphore.acquire(blocking=False):
            raise QuotaExceededError("inference concurrency backpressure limit reached")

        try:
            privacy_scan = scan_and_redact(prompt)
            primary_spec = self._adapters[model_id]
            # Validate primary adapter policy before any failover decision
            self._validate_adapter_policy(
                primary_spec, capability=capability, has_protected_data=privacy_scan.has_protected_data
            )

            routed_spec = primary_spec
            failover_used = False

            if not routed_spec.healthy:
                if not routed_spec.fallback_model_id or routed_spec.fallback_model_id not in self._adapters:
                    raise ServiceDisabledError("no healthy model adapter available")
                fallback_spec = self._adapters[routed_spec.fallback_model_id]
                if not fallback_spec.healthy:
                    raise ServiceDisabledError("fallback model adapter is unhealthy")
                # Phase 1 requirement 10: validate disablement, capability, and provider/PHI policy on fallback path
                self._validate_adapter_policy(
                    fallback_spec, capability=capability, has_protected_data=privacy_scan.has_protected_data
                )
                routed_spec = fallback_spec
                failover_used = True

            # Connect registered & approved active model version if present for this tenant
            resolved_version = routed_spec.version
            if tenant_id:
                active_reg = self.store.get_active_model(tenant_id, routed_spec.model_id)
                if active_reg is not None:
                    resolved_version = active_reg["version"]

            start = time.perf_counter()
            prompt_tokens = max(1, len(privacy_scan.redacted_text.split()))
            if routed_spec.provider == "local_http" and routed_spec.endpoint_url:
                output_text = self._run_local_http_llm(routed_spec, privacy_scan.redacted_text, max_tokens)
            else:
                output_text = self._run_local_deterministic(routed_spec.model_id, privacy_scan.redacted_text, capability)
            completion_tokens = max(1, len(output_text.split()))
            latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
            cost_usd = round(((prompt_tokens + completion_tokens) / 1000.0) * routed_spec.cost_per_1k_tokens, 6)

            return {
                "model_id": routed_spec.model_id,
                "model_version": resolved_version,
                "provider": routed_spec.provider,
                "backend_type": routed_spec.backend_type,
                "failover_used": failover_used,
                "content": output_text,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "cost_usd": cost_usd,
                "latency_ms": latency_ms,
                "phi_detected": privacy_scan.phi_detected,
                "pii_detected": privacy_scan.pii_detected,
            }
        finally:
            self._semaphore.release()

    def _run_local_http_llm(self, spec: ModelAdapterSpec, sanitized_prompt: str, max_tokens: int) -> str:
        """Invoke an OpenAI-compatible locally hosted open-weight LLM (e.g. vLLM or Ollama)."""
        resp = httpx.post(
            f"{spec.endpoint_url}/v1/chat/completions",
            json={
                "model": spec.version,
                "messages": [{"role": "user", "content": sanitized_prompt}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
            },
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        data = resp.json()
        return str(data["choices"][0]["message"]["content"])

    @staticmethod
    def _run_local_deterministic(model_id: str, sanitized_prompt: str, capability: str) -> str:
        excerpt = sanitized_prompt[:180].strip()
        if capability == "summarize":
            return f"Synthetic summary ({model_id}): {excerpt}. Output verified for synthetic research use only."
        return f"Synthetic response ({model_id}): Reviewed request '{excerpt}'. Non-clinical informational output."
