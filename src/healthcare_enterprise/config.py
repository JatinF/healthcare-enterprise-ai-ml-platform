"""Typed platform configuration with safe CPU-first defaults."""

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
    allow_external_providers: bool = False
    local_model_endpoint: str = ""
    redis_url: str = ""
    kafka_bootstrap_servers: str = ""
    mlflow_tracking_uri: str = "file:./mlruns"
    request_timeout_seconds: float = 30.0
    default_tenant_quota_per_minute: int = 120
    default_token_budget: int = 4096
    review_ttl_seconds: int = 3600
    allowed_external_models: tuple[str, ...] = field(default_factory=tuple)

    @classmethod
    def from_env(cls) -> PlatformConfig:
        """Load configuration from environment variables with safe defaults."""
        return cls(
            env=os.getenv("PLATFORM_ENV", "local"),
            profile=os.getenv("PLATFORM_PROFILE", "core"),
            database_url=os.getenv("PLATFORM_DATABASE_URL", "sqlite:///./data/platform.db"),
            policy_version=os.getenv("PLATFORM_POLICY_VERSION", "policy-2026.12.1"),
            default_tenant=os.getenv("PLATFORM_DEFAULT_TENANT", "SYN-TENANT-NORTHBRIDGE"),
            allow_external_providers=os.getenv("ALLOW_EXTERNAL_PROVIDERS", "false").lower() == "true",
            local_model_endpoint=os.getenv("LOCAL_MODEL_ENDPOINT", ""),
            redis_url=os.getenv("REDIS_URL", ""),
            kafka_bootstrap_servers=os.getenv("KAFKA_BOOTSTRAP_SERVERS", ""),
            mlflow_tracking_uri=os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns"),
        )
