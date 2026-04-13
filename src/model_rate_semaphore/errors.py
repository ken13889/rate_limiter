from __future__ import annotations


class RateSemaphoreError(Exception):
    """Base error for the library."""


class AcquireTimeoutError(TimeoutError, RateSemaphoreError):
    """Raised when a permit could not be acquired before the timeout."""


class DuplicateJobError(RateSemaphoreError):
    """Raised when a caller tries to reuse an existing job id."""


class JobNotFoundError(LookupError, RateSemaphoreError):
    """Raised when a job id is unknown or has expired from the registry."""


class UnsupportedBackendFeatureError(RateSemaphoreError):
    """Raised when a backend does not support a requested feature."""
