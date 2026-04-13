from __future__ import annotations


class RateSemaphoreError(Exception):
    """Base error for the library."""


class AcquireTimeoutError(TimeoutError, RateSemaphoreError):
    """Raised when a permit could not be acquired before the timeout."""


class DuplicateJobError(RateSemaphoreError):
    """Raised when a caller tries to reuse an existing job id."""


class DailyRequestLimitExceededError(RateSemaphoreError):
    """Raised when a model has exhausted its request budget for the current day."""

    def __init__(
        self,
        *,
        model_name: str,
        retry_after_seconds: float,
        limit: int | None = None,
    ) -> None:
        self.model_name = model_name
        self.retry_after_seconds = retry_after_seconds
        self.limit = limit
        limit_message = ""
        if limit is not None:
            limit_message = f" (limit={limit})"
        super().__init__(
            "daily request limit reached for "
            f"model_name={model_name!r}{limit_message}; "
            f"retry after {retry_after_seconds:.3f}s"
        )


class JobNotFoundError(LookupError, RateSemaphoreError):
    """Raised when a job id is unknown or has expired from the registry."""


class UnsupportedBackendFeatureError(RateSemaphoreError):
    """Raised when a backend does not support a requested feature."""
