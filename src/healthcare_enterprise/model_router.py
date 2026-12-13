"""Governed model router with local/external adapters, health checks, failover, and PHI transfer blocking (F06)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from healthcare_enterprise.errors import (
    NotFoundError,
    PolicyBlockedError,
    ServiceDisabledError,
    ValidationError,
)
from healthcare_enterprise.privacy import scan_and_redact
from healthcare_enterprise.store import PlatformStore


@dataclass
class ModelAdapterSpec:
    model_id: str
    version: str
    provider: str  # local | external
    capabilities: tuple[str, ...]
    max_tokens: int
    cost_per_1k_tokens: float
    healthy: bool = True
    fallback_model_id: str | None = None


class ModelRouter:
    """Routes inference requests with capability matching, token budgets, failover, and provider policy."""

    def __init__(
        self,
        store: PlatformStore,
        allow_external_providers: bool = False,
        token_budget: int = 4096,
    ) -> None:
        self.store = store
        self.allow_external_providers = allow_external_providers
        self.token_budget = token_budget
        self._adapters: dict[str, ModelAdapterSpec] = {
            "local-clinical-synth-v1": ModelAdapterSpec(
                model_id="local-clinical-synth-v1",
                version="1.0.0",
                provider="local",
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
                capabilities=("embeddings",),
                max_tokens=8192,
                cost_per_1k_tokens=0.0,
                healthy=True,
            ),
            "external-llm-restricted": ModelAdapterSpec(
                model_id="external-llm-restricted",
                version="1.0.0",
                provider="external",
                capabilities=("chat", "summarize"),
                max_tokens=8192,
                cost_per_1k_tokens=0.002,
                healthy=True,
                fallback_model_id="local-clinical-synth-v1",
            ),
        }

    def list_catalog(self) -> list[dict[str, Any]]:
        return [
            {
                "model_id": spec.model_id,
                "version": spec.version,
                "provider": spec.provider,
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

    def invoke(
        self,
        *,
        model_id: str,
        prompt: str,
        capability: str = "chat",
        max_tokens: int = 512,
    ) -> dict[str, Any]:
        """Route and execute a model invocation with fail-closed provider & PHI checks."""
        if model_id not in self._adapters:
            raise NotFoundError("model_not_found", f"model '{model_id}' is not in the approved catalog")
        if max_tokens <= 0 or max_tokens > self.token_budget:
            raise ValidationError("token_budget_exceeded", f"max_tokens must be between 1 and {self.token_budget}")

        spec = self._adapters[model_id]
        if capability not in spec.capabilities:
            raise ValidationError("capability_mismatch", f"model '{model_id}' does not support '{capability}'")
        if self.store.is_disabled("model", model_id):
            raise ServiceDisabledError(f"model '{model_id}' is emergency-disabled")

        privacy_scan = scan_and_redact(prompt)

        # Strict fail-closed policy: protected data (PHI/PII) can NEVER reach an external provider
        if spec.provider == "external":
            if not self.allow_external_providers:
                raise PolicyBlockedError("external_provider_disallowed", "external model providers are disabled by policy")
            if privacy_scan.has_protected_data:
                raise PolicyBlockedError(
                    "phi_external_transfer_blocked",
                    "protected synthetic PHI/PII cannot be transmitted to an external provider",
                )

        # Health check + deterministic failover to approved local fallback
        routed_spec = spec
        failover_used = False
        if not routed_spec.healthy:
            if routed_spec.fallback_model_id and self._adapters[routed_spec.fallback_model_id].healthy:
                routed_spec = self._adapters[routed_spec.fallback_model_id]
                failover_used = True
            else:
                raise ServiceDisabledError("no healthy model adapter available")

        start = time.perf_counter()
        prompt_tokens = max(1, len(privacy_scan.redacted_text.split()))
        output_text = self._run_local_deterministic(routed_spec.model_id, privacy_scan.redacted_text, capability)
        completion_tokens = max(1, len(output_text.split()))
        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
        cost_usd = round(((prompt_tokens + completion_tokens) / 1000.0) * routed_spec.cost_per_1k_tokens, 6)

        return {
            "model_id": routed_spec.model_id,
            "model_version": routed_spec.version,
            "provider": routed_spec.provider,
            "failover_used": failover_used,
            "content": output_text,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cost_usd": cost_usd,
            "latency_ms": latency_ms,
            "phi_detected": privacy_scan.phi_detected,
            "pii_detected": privacy_scan.pii_detected,
        }

    @staticmethod
    def _run_local_deterministic(model_id: str, sanitized_prompt: str, capability: str) -> str:
        excerpt = sanitized_prompt[:180].strip()
        if capability == "summarize":
            return f"Synthetic summary ({model_id}): {excerpt}. Output verified for synthetic research use only."
        return f"Synthetic response ({model_id}): Reviewed request '{excerpt}'. Non-clinical informational output."
