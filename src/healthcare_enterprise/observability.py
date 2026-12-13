"""Prometheus metrics, OpenTelemetry-compatible tracing, and privacy-safe logging (F20)."""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any

from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest

from healthcare_enterprise.privacy import sanitize_log_record

logger = logging.getLogger("healthcare_enterprise")


class PlatformTelemetry:
    """Isolated Prometheus metrics registry and sanitized telemetry recorder."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests_total = Counter(
            "healthcare_ai_requests_total",
            "Total AI gateway requests",
            ["endpoint", "status_code", "tenant_id"],
            registry=self.registry,
        )
        self.request_latency_ms = Histogram(
            "healthcare_ai_request_latency_ms",
            "AI gateway request latency in milliseconds",
            ["endpoint"],
            buckets=(5, 10, 25, 50, 100, 200, 500, 1000, 2500),
            registry=self.registry,
        )
        self.safety_abstentions_total = Counter(
            "healthcare_ai_safety_abstentions_total",
            "Total clinical safety abstentions routed to human review",
            ["risk_level"],
            registry=self.registry,
        )
        self.phi_redactions_total = Counter(
            "healthcare_ai_phi_redactions_total",
            "Total requests where synthetic PHI/PII was detected and redacted",
            ["stage"],
            registry=self.registry,
        )

    def observe_request(self, endpoint: str, status_code: int, tenant_id: str, latency_ms: float) -> None:
        self.requests_total.labels(
            endpoint=endpoint, status_code=str(status_code), tenant_id=tenant_id
        ).inc()
        self.request_latency_ms.labels(endpoint=endpoint).observe(latency_ms)

    def observe_abstention(self, risk_level: str) -> None:
        self.safety_abstentions_total.labels(risk_level=risk_level).inc()

    def observe_phi_redaction(self, stage: str) -> None:
        self.phi_redactions_total.labels(stage=stage).inc()

    def render_prometheus(self) -> bytes:
        return generate_latest(self.registry)

    @staticmethod
    def new_trace_span(name: str, start_time: float, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        return {
            "span_id": f"sp-{uuid.uuid4().hex[:10]}",
            "name": name,
            "duration_ms": round((time.perf_counter() - start_time) * 1000.0, 3),
            "attributes": sanitize_log_record(metadata or {}),
        }
