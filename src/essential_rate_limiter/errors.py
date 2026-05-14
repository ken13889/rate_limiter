from __future__ import annotations


class RateLimiterError(Exception):
    """Base class for limiter errors."""


class AcquireTimeoutError(RateLimiterError):
    def __init__(self, *, model: str, timeout_seconds: float) -> None:
        super().__init__(
            f"timed out waiting to start model={model!r} after {timeout_seconds:.3f}s"
        )
        self.model = model
        self.timeout_seconds = timeout_seconds


class ModelBusyError(RateLimiterError):
    def __init__(
        self,
        *,
        model: str,
        eta_seconds: float,
        queue_position: int | None,
    ) -> None:
        super().__init__(
            f"model={model!r} is too busy; estimated start is {eta_seconds:.3f}s away"
        )
        self.model = model
        self.eta_seconds = eta_seconds
        self.queue_position = queue_position


class ConfigurationMismatchError(RateLimiterError):
    def __init__(self, *, model: str) -> None:
        super().__init__(f"model={model!r} already has an active queue with different limits")
        self.model = model


class CoordinationStateLostError(RateLimiterError):
    def __init__(self, *, model: str) -> None:
        super().__init__(
            "coordination state for "
            f"model={model!r} was lost while queued or running work still existed"
        )
        self.model = model


class DuplicateJobError(RateLimiterError):
    def __init__(self, *, job_id: str) -> None:
        super().__init__(f"job_id={job_id!r} is already queued or running")
        self.job_id = job_id


class CleanupFailureError(RateLimiterError):
    def __init__(
        self,
        *,
        context: str,
        job_id: str,
        model: str,
        failure_count: int = 1,
    ) -> None:
        if failure_count <= 1:
            message = (
                "lease cleanup failed "
                f"during context={context!r} for job_id={job_id!r} on model={model!r}"
            )
        else:
            message = (
                f"{failure_count} lease cleanup tasks failed; first failure was "
                f"context={context!r} for job_id={job_id!r} on model={model!r}"
            )
        super().__init__(message)
        self.context = context
        self.job_id = job_id
        self.model = model
        self.failure_count = failure_count


class LeaseLostError(RateLimiterError):
    def __init__(self, *, job_id: str, model: str) -> None:
        super().__init__(
            f"lease for job_id={job_id!r} on model={model!r} was lost before release"
        )
        self.job_id = job_id
        self.model = model


class LeaseNotFoundError(RateLimiterError):
    def __init__(self, *, job_id: str) -> None:
        super().__init__(f"job_id={job_id!r} was not found")
        self.job_id = job_id


class JobResolutionError(RateLimiterError):
    def __init__(
        self,
        *,
        job_id: str,
        operation: str,
        provided_model: str | None = None,
        resolved_model: str | None = None,
    ) -> None:
        if provided_model is not None and resolved_model is not None:
            message = (
                f"could not verify {operation} for job_id={job_id!r} after model mismatch "
                f"between provided model={provided_model!r} and resolved model={resolved_model!r}"
            )
        elif provided_model is not None:
            message = (
                f"could not resolve job_id={job_id!r} safely for {operation} after "
                f"provided model={provided_model!r} returned missing"
            )
        else:
            message = f"could not resolve model for {operation} on job_id={job_id!r}"
        super().__init__(message)
        self.job_id = job_id
        self.operation = operation
        self.provided_model = provided_model
        self.resolved_model = resolved_model
