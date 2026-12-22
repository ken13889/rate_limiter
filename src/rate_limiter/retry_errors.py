from __future__ import annotations


class UserVisibleError(Exception):
    counts_toward_retry_budget: bool
    """Sanitized error safe to show to end users."""

    def __init__(
        self,
        *,
        code: str,
        message: str,
        retryable: bool,
        retry_to_front: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable
        self.retry_to_front = retry_to_front


class RetryExhaustedError(UserVisibleError):
    """Raised when all retry attempts were consumed."""


class StreamInterruptedError(UserVisibleError):
    """Raised when a streamed response fails after output already started."""
