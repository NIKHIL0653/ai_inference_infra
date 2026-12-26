"""Typed domain exceptions mapped to explicit error codes and HTTP statuses."""


class ServingError(Exception):
    """Base domain error with structured code and HTTP status."""

    error_code: str = "SERVING_ERROR"
    http_status: int = 500

    def __init__(self, message: str, *, retry_after_s: float | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.retry_after_s = retry_after_s


class RateLimitedError(ServingError):
    error_code = "RATE_LIMITED"
    http_status = 429


class QueueFullError(ServingError):
    error_code = "OVERLOADED"
    http_status = 429


class CircuitOpenError(ServingError):
    error_code = "CIRCUIT_OPEN"
    http_status = 503


class InputBudgetError(ServingError):
    error_code = "INPUT_BUDGET_EXCEEDED"
    http_status = 400


class BackendTimeoutError(ServingError):
    error_code = "BACKEND_TIMEOUT"
    http_status = 504


class BackendUnavailableError(ServingError):
    error_code = "BACKEND_UNAVAILABLE"
    http_status = 502
