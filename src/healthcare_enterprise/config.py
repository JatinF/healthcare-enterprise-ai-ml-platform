"""Typed platform configuration with explicit security and backend boundaries."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class PlatformConfig:
    """Central configuration for the Healthcare Enterprise AI/ML Platform."""

    env: str = "local"
    profile: str = "core"
    database_url: str = "sqlite:///./data/platform.db"
    policy_version: str = "policy-2026.12.1"
    default_tenant: str = "SYN-TENANT-NORTHBRIDGE"

    # Authentication & OIDC controls (synthetic auth restricted strictly to local dev)
    allow_synthetic_auth: bool = True
    oidc_issuer: str = "https://auth.synthetic-healthcare.local/"
    oidc_audience: str = "healthcare-ai-gateway"
    oidc_jwks_url: str = ""
    oidc_static_jwks: dict[str, object] | None = None
    oidc_algorithms: tuple[str, ...] = ("RS256", "HS256")

    # Provider, RAG, and backpressure controls
    allow_external_providers: bool = False
    local_model_endpoint: str = ""
    local_model_name: str = ""
    embedding_backend: str = "feature_hash"  # feature_hash | sentence_transformers
    vector_backend: str = "store"  # store | pgvector | qdrant
    qdrant_url: str = ""

    # Distributed infrastructure
    redis_url: str = ""
    kafka_bootstrap_servers: str = ""
    mlflow_tracking_uri: str = "file:./mlruns"

    # Quotas, timeouts, and concurrency limits
    request_timeout_seconds: float = 30.0
    default_tenant_quota_per_minute: int = 120
    default_token_budget: int = 4096
    max_concurrent_requests: int = 32
    review_ttl_seconds: int = 3600
    allowed_external_models: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        # Fail-closed: synthetic tokens are NEVER permitted outside explicit local mode
        if self.env.lower() not in ("local", "dev", "test") and self.allow_synthetic_auth:
            object.__setattr__(self, "allow_synthetic_auth", False)

    @property
    def synthetic_auth_enabled(self) -> bool:
        return self.env.lower() in ("local", "dev", "test") and self.allow_synthetic_auth

    @classmethod
    def from_env(cls) -> PlatformConfig:
        """Load configuration from environment variables with safe fail-closed defaults."""
        env = os.getenv("PLATFORM_ENV", "local").lower()
        default_synth = "true" if env in ("local", "dev", "test") else "false"
        allow_synth = os.getenv("ALLOW_SYNTHETIC_AUTH", default_synth).lower() == "true"
        return cls(
            env=env,
            profile=os.getenv("PLATFORM_PROFILE", "core"),
            database_url=os.getenv("PLATFORM_DATABASE_URL", "sqlite:///./data/platform.db"),
            policy_version=os.getenv("PLATFORM_POLICY_VERSION", "policy-2026.12.1"),
            default_tenant=os.getenv("PLATFORM_DEFAULT_TENANT", "SYN-TENANT-NORTHBRIDGE"),
            allow_synthetic_auth=allow_synth if env in ("local", "dev", "test") else False,
            oidc_issuer=os.getenv("OIDC_ISSUER", "https://auth.synthetic-healthcare.local/"),
            oidc_audience=os.getenv("OIDC_AUDIENCE", "healthcare-ai-gateway"),
            oidc_jwks_url=os.getenv("OIDC_JWKS_URL", ""),
            allow_external_providers=os.getenv("ALLOW_EXTERNAL_PROVIDERS", "false").lower() == "true",
            local_model_endpoint=os.getenv("LOCAL_MODEL_ENDPOINT", ""),
            local_model_name=os.getenv("LOCAL_MODEL_NAME", ""),
            embedding_backend=os.getenv("EMBEDDING_BACKEND", "feature_hash"),
            vector_backend=os.getenv("VECTOR_BACKEND", "store"),
            qdrant_url=os.getenv("QDRANT_URL", ""),
            redis_url=os.getenv("REDIS_URL", ""),
            kafka_bootstrap_servers=os.getenv("KAFKA_BOOTSTRAP_SERVERS", ""),
            mlflow_tracking_uri=os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns"),
        )
