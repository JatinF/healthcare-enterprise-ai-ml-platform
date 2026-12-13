"""Structured error hierarchy mapped to safe, non-leaking HTTP/gRPC responses."""

from __future__ import annotations


class PlatformError(Exception):
    """Base error that maps cleanly to HTTP status codes without leaking raw data."""

    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code

    def to_response(self, correlation_id: str) -> dict[str, object]:
        return {
            "error": {
                "code": self.code,
                "message": self.message,
                "correlation_id": correlation_id,
            }
        }


# Backward-compatible alias
FlowError = PlatformError


class UnauthorizedError(PlatformError):
    """Raised when authentication credentials are missing or invalid."""

    def __init__(self, message: str = "authentication required") -> None:
        super().__init__("unauthorized", message, status_code=401)


class ForbiddenError(PlatformError):
    """Raised when the actor lacks permission, scope, consent, or tenant access."""

    def __init__(self, code: str = "forbidden", message: str = "access denied") -> None:
        super().__init__(code, message, status_code=403)


class ValidationError(PlatformError):
    """Raised when input data fails schema or policy validation."""

    def __init__(self, code: str = "validation_error", message: str = "invalid request", field: str | None = None) -> None:
        super().__init__(code, message, status_code=422)
        self.field = field


class NotFoundError(PlatformError):
    """Raised when a scoped resource is not found."""

    def __init__(self, code: str = "not_found", message: str = "resource not found") -> None:
        super().__init__(code, message, status_code=404)


class ConflictError(PlatformError):
    """Raised when state transitions or idempotency constraints conflict."""

    def __init__(self, code: str = "conflict", message: str = "state conflict") -> None:
        super().__init__(code, message, status_code=409)


class QuotaExceededError(PlatformError):
    """Raised when tenant rate limit or token budget is exceeded."""

    def __init__(self, message: str = "tenant quota exceeded") -> None:
        super().__init__("quota_exceeded", message, status_code=429)


class PolicyBlockedError(PlatformError):
    """Raised when privacy, provider, or clinical safety policy blocks execution."""

    def __init__(self, code: str = "policy_blocked", message: str = "request blocked by policy") -> None:
        super().__init__(code, message, status_code=403)


class ServiceDisabledError(PlatformError):
    """Raised when a tenant or model is emergency-disabled in the control plane."""

    def __init__(self, message: str = "service or model disabled by emergency kill-switch") -> None:
        super().__init__("service_disabled", message, status_code=503)
