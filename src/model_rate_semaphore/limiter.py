from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

from .errors import RateSemaphoreError
from .in_memory import InMemoryCoordinator
from .observability import (
    emit_semaphore_admission_log,
    emit_semaphore_release_log,
    is_tracing_enabled,
    start_operation_span,
)
from .redis_backend import RedisCoordinator
from .retry import (
    ExecutionResult,
    RetryPolicy,
    extract_retry_after_seconds,
    is_rate_limited_error,
    is_retryable_error,
)
from .types import JobStatus, ModelLimitsLike, Permit, StatisticsSnapshot

_LOGGER = logging.getLogger("model_rate_semaphore")
T = TypeVar("T")


def _clear_current_task_cancellation() -> None:
    task = asyncio.current_task()
    if task is None:
        return
    while task.cancelling():
        task.uncancel()


def _coordinator_name(coordinator: Coordinator) -> str:
    return type(coordinator).__name__


def _attempt_job_id(job_id: str | None, attempt_number: int) -> str | None:
    if job_id is None or attempt_number == 1:
        return job_id
    return f"{job_id}:attempt:{attempt_number}"


def _failure_message(exc: BaseException) -> str:
    message = str(exc)
    if message:
        return message
    return type(exc).__name__


async def _sleep_for_retry(delay_seconds: float) -> None:
    await asyncio.sleep(delay_seconds)


async def _acquire_with_observability(
    coordinator: Coordinator,
    *,
    model_family: str,
    model_limits: ModelLimitsLike,
    estimated_tokens: int,
    model_name: str | None,
    job_id: str | None,
    timeout: float | None,
) -> Permit:
    backend_name = _coordinator_name(coordinator)
    span_attributes = None
    if is_tracing_enabled():
        span_attributes = {
            "model_rate_semaphore.backend": backend_name,
            "model_rate_semaphore.model_family": model_family,
            "model_rate_semaphore.estimated_tokens": estimated_tokens,
            "model_rate_semaphore.timeout_seconds": timeout,
            "model_rate_semaphore.job_id_present": job_id is not None,
        }
        if model_name is not None:
            span_attributes["model_rate_semaphore.model_name"] = model_name
    with start_operation_span(
        "model_rate_semaphore.acquire",
        attributes=span_attributes,
    ) as span:
        try:
            permit = await coordinator.acquire(
                model_family=model_family,
                model_limits=model_limits,
                estimated_tokens=estimated_tokens,
                model_name=model_name,
                job_id=job_id,
                timeout=timeout,
            )
        except Exception:
            _LOGGER.exception(
                "rate semaphore acquire failed",
                extra={
                    "event": "semaphore.acquire",
                    "backend": backend_name,
                    "model_family": model_family,
                    "model_name": model_name,
                    "estimated_tokens": estimated_tokens,
                    "timeout_seconds": timeout,
                    "requested_job_id": job_id,
                },
            )
            raise

        if span is not None:
            span.set_attribute("model_rate_semaphore.job_id", permit.job_id)
            span.set_attribute("model_rate_semaphore.waited_seconds", permit.waited_seconds)
        emit_semaphore_admission_log(
            _LOGGER,
            backend=backend_name,
            model_family=model_family,
            model_name=model_name,
            estimated_tokens=estimated_tokens,
            timeout_seconds=timeout,
            requested_job_id=job_id,
            job_id=permit.job_id,
            waited_seconds=permit.waited_seconds,
        )
        return permit


async def _release_with_observability(
    coordinator: Coordinator,
    job_id: str,
    *,
    actual_tokens: int | None,
    rate_limited: bool,
    failure_message: str | None,
    retry_after_seconds: float | None,
) -> JobStatus:
    backend_name = _coordinator_name(coordinator)
    span_attributes = None
    if is_tracing_enabled():
        span_attributes = {
            "model_rate_semaphore.backend": backend_name,
            "model_rate_semaphore.job_id": job_id,
            "model_rate_semaphore.actual_tokens": actual_tokens,
            "model_rate_semaphore.rate_limited": rate_limited,
            "model_rate_semaphore.failure_message_present": failure_message is not None,
            "model_rate_semaphore.retry_after_seconds": retry_after_seconds,
        }
    with start_operation_span(
        "model_rate_semaphore.release",
        attributes=span_attributes,
    ) as span:
        try:
            status = await coordinator.release(
                job_id,
                actual_tokens=actual_tokens,
                rate_limited=rate_limited,
                failure_message=failure_message,
                retry_after_seconds=retry_after_seconds,
            )
        except Exception:
            _LOGGER.exception(
                "rate semaphore release failed",
                extra={
                    "event": "semaphore.release",
                    "backend": backend_name,
                    "job_id": job_id,
                    "actual_tokens": actual_tokens,
                    "rate_limited": rate_limited,
                    "failure_message": failure_message,
                    "retry_after_seconds": retry_after_seconds,
                },
            )
            raise

        if span is not None:
            span.set_attribute("model_rate_semaphore.model_family", status.model_family)
            if status.model_name is not None:
                span.set_attribute("model_rate_semaphore.model_name", status.model_name)
            span.set_attribute("model_rate_semaphore.state", status.state)
            span.set_attribute(
                "model_rate_semaphore.adaptive_multiplier",
                status.adaptive_multiplier,
            )
        emit_semaphore_release_log(
            _LOGGER,
            backend=backend_name,
            job_id=job_id,
            actual_tokens=actual_tokens,
            rate_limited=rate_limited,
            failure_message=failure_message,
            retry_after_seconds=retry_after_seconds,
            model_family=status.model_family,
            model_name=status.model_name,
            state=status.state,
            waited_seconds=status.waited_seconds,
            running_jobs_in_family=status.running_jobs_in_family,
            adaptive_multiplier=status.adaptive_multiplier,
        )
        return status


async def _get_job_status_with_observability(
    coordinator: Coordinator,
    job_id: str,
) -> JobStatus:
    backend_name = _coordinator_name(coordinator)
    span_attributes = None
    if is_tracing_enabled():
        span_attributes = {
            "model_rate_semaphore.backend": backend_name,
            "model_rate_semaphore.job_id": job_id,
        }
    with start_operation_span(
        "model_rate_semaphore.get_job_status",
        attributes=span_attributes,
    ) as span:
        try:
            status = await coordinator.get_job_status(job_id)
        except Exception:
            _LOGGER.exception(
                "rate semaphore status lookup failed",
                extra={
                    "event": "semaphore.status",
                    "backend": backend_name,
                    "job_id": job_id,
                },
            )
            raise

        if span is not None:
            span.set_attribute("model_rate_semaphore.model_family", status.model_family)
            if status.model_name is not None:
                span.set_attribute("model_rate_semaphore.model_name", status.model_name)
            span.set_attribute("model_rate_semaphore.state", status.state)
        if _LOGGER.isEnabledFor(logging.DEBUG):
            _LOGGER.debug(
                "rate semaphore status lookup",
                extra={
                    "event": "semaphore.status",
                    "backend": backend_name,
                    "job_id": job_id,
                    "model_family": status.model_family,
                    "model_name": status.model_name,
                    "state": status.state,
                    "queue_position": status.queue_position,
                },
            )
        return status


class Coordinator(Protocol):
    async def acquire(
        self,
        *,
        model_family: str,
        model_limits: ModelLimitsLike,
        estimated_tokens: int,
        model_name: str | None = None,
        job_id: str | None = None,
        timeout: float | None = None,
    ) -> Permit:
        ...

    async def release(
        self,
        job_id: str,
        *,
        actual_tokens: int | None = None,
        rate_limited: bool = False,
        failure_message: str | None = None,
        retry_after_seconds: float | None = None,
    ) -> JobStatus:
        ...

    async def complete_job(
        self,
        job_id: str,
        *,
        actual_tokens: int | None = None,
        rate_limited: bool = False,
        retry_after_seconds: float | None = None,
    ) -> None:
        ...

    async def fail_job(
        self,
        job_id: str,
        message: str | None = None,
        *,
        actual_tokens: int | None = None,
        rate_limited: bool = False,
        retry_after_seconds: float | None = None,
    ) -> None:
        ...

    async def get_job_status(self, job_id: str) -> JobStatus:
        ...

    async def get_statistics(self) -> StatisticsSnapshot:
        ...

    async def aclose(self) -> None:
        ...


@dataclass(slots=True)
class _Lease:
    coordinator: Coordinator
    model_family: str
    model_name: str | None
    model_limits: ModelLimitsLike
    estimated_tokens: int
    requested_job_id: str | None
    timeout: float | None
    _permit: Permit | None = None
    _status: JobStatus | None = None
    _settled: bool = False

    def _require_permit(self) -> Permit:
        if self._permit is None:
            raise RateSemaphoreError("permit is not available before entering the lease")
        return self._permit

    @property
    def permit(self) -> Permit:
        return self._require_permit()

    @property
    def waited_seconds(self) -> float:
        return self._require_permit().waited_seconds

    @property
    def release_status(self) -> JobStatus | None:
        return self._status

    async def __aenter__(self) -> _Lease:
        self._permit = await _acquire_with_observability(
            self.coordinator,
            model_family=self.model_family,
            model_name=self.model_name,
            model_limits=self.model_limits,
            estimated_tokens=self.estimated_tokens,
            job_id=self.requested_job_id,
            timeout=self.timeout,
        )
        self._status = None
        self._settled = False
        return self

    @property
    def job_id(self) -> str:
        return self._require_permit().job_id

    async def release(
        self,
        *,
        actual_tokens: int | None = None,
        rate_limited: bool = False,
        failure_message: str | None = None,
        retry_after_seconds: float | None = None,
    ) -> JobStatus:
        if self._settled:
            if self._status is None:
                raise RateSemaphoreError("lease was already settled without a release status")
            return self._status

        status = await _release_with_observability(
            self.coordinator,
            self.job_id,
            actual_tokens=actual_tokens,
            rate_limited=rate_limited,
            failure_message=failure_message,
            retry_after_seconds=retry_after_seconds,
        )
        self._status = status
        self._settled = True
        return status

    async def complete(
        self,
        *,
        actual_tokens: int | None = None,
        rate_limited: bool = False,
        retry_after_seconds: float | None = None,
    ) -> JobStatus:
        return await self.release(
            actual_tokens=actual_tokens,
            rate_limited=rate_limited,
            failure_message=None,
            retry_after_seconds=retry_after_seconds,
        )

    async def fail(
        self,
        message: str | None = None,
        *,
        actual_tokens: int | None = None,
        rate_limited: bool = False,
        retry_after_seconds: float | None = None,
    ) -> JobStatus:
        return await self.release(
            actual_tokens=actual_tokens,
            rate_limited=rate_limited,
            failure_message=message,
            retry_after_seconds=retry_after_seconds,
        )

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._permit is None:
            return None
        if self._settled:
            return None
        if exc_type is not None and issubclass(exc_type, asyncio.CancelledError):
            _clear_current_task_cancellation()
        if exc is None:
            await self.release(
                actual_tokens=None,
                rate_limited=False,
                failure_message=None,
                retry_after_seconds=None,
            )
            return None
        message = str(exc) or getattr(exc_type, "__name__", "job failed")
        await self.release(
            actual_tokens=None,
            rate_limited=False,
            failure_message=message,
            retry_after_seconds=None,
        )
        return None


class RateSemaphore:
    """
    Semaphore-like async admission gate.

    The permit is acquired on ``__aenter__`` and shaped according to the RPM/TPM
    limits of the selected model family. The in-memory backend keeps a FIFO queue
    and tracks per-job status by id.
    """

    def __init__(self, coordinator: Coordinator) -> None:
        self._coordinator = coordinator

    @classmethod
    def memory(cls, **kwargs: Any) -> RateSemaphore:
        return cls(InMemoryCoordinator(**kwargs))

    @classmethod
    def redis_from_url(cls, url: str, **kwargs: Any) -> RateSemaphore:
        return cls(RedisCoordinator.from_url(url, **kwargs))

    def acquire(
        self,
        *,
        model_family: str,
        model_limits: ModelLimitsLike,
        estimated_tokens: int,
        model_name: str | None = None,
        job_id: str | None = None,
        timeout: float | None = None,
    ) -> _Lease:
        return _Lease(
            coordinator=self._coordinator,
            model_family=model_family,
            model_name=model_name,
            model_limits=model_limits,
            estimated_tokens=estimated_tokens,
            requested_job_id=job_id,
            timeout=timeout,
        )

    def slot(
        self,
        *,
        model_family: str,
        model_limits: ModelLimitsLike,
        estimated_tokens: int,
        model_name: str | None = None,
        job_id: str | None = None,
        timeout: float | None = None,
    ) -> _Lease:
        return self.acquire(
            model_family=model_family,
            model_name=model_name,
            model_limits=model_limits,
            estimated_tokens=estimated_tokens,
            job_id=job_id,
            timeout=timeout,
        )

    async def run(
        self,
        *,
        model_family: str,
        model_limits: ModelLimitsLike,
        estimated_tokens: int,
        operation: Callable[[], Awaitable[T]],
        model_name: str | None = None,
        job_id: str | None = None,
        timeout: float | None = None,
        retry_policy: RetryPolicy | None = None,
        get_actual_tokens: Callable[[T], int | None] | None = None,
        is_retryable: Callable[[BaseException], bool] | None = None,
        is_rate_limited: Callable[[BaseException], bool] | None = None,
        get_retry_after_seconds: Callable[[BaseException], float | None] | None = None,
    ) -> ExecutionResult[T]:
        """
        Run a provider call with limiter admission, settlement, and bounded retries.

        Each retry attempt is shaped and recorded as its own provider call. If retries
        occur and ``job_id`` is provided, later attempts use derived ids such as
        ``job-42:attempt:2``.
        """

        policy = retry_policy or RetryPolicy()
        retryable_classifier = is_retryable or is_retryable_error
        rate_limited_classifier = is_rate_limited or is_rate_limited_error
        retry_after_extractor = get_retry_after_seconds or extract_retry_after_seconds
        total_waited_seconds = 0.0
        total_backoff_seconds = 0.0

        for attempt_number in range(1, policy.max_attempts + 1):
            attempt_job_id = _attempt_job_id(job_id, attempt_number)
            async with self.acquire(
                model_family=model_family,
                model_name=model_name,
                model_limits=model_limits,
                estimated_tokens=estimated_tokens,
                job_id=attempt_job_id,
                timeout=timeout,
            ) as lease:
                total_waited_seconds += lease.waited_seconds
                try:
                    value = await operation()
                except Exception as exc:
                    try:
                        retry_after_seconds = retry_after_extractor(exc)
                    except Exception:
                        _LOGGER.exception(
                            "retry-after extraction failed",
                            extra={
                                "event": "retry.metadata_failed",
                                "job_id": lease.job_id,
                                "attempt": attempt_number,
                                "kind": "retry_after",
                            },
                        )
                        retry_after_seconds = None

                    try:
                        rate_limited = rate_limited_classifier(exc)
                    except Exception:
                        _LOGGER.exception(
                            "rate-limit classification failed",
                            extra={
                                "event": "retry.metadata_failed",
                                "job_id": lease.job_id,
                                "attempt": attempt_number,
                                "kind": "rate_limited",
                            },
                        )
                        rate_limited = False

                    await lease.fail(
                        _failure_message(exc),
                        actual_tokens=None,
                        rate_limited=rate_limited,
                        retry_after_seconds=retry_after_seconds,
                    )

                    try:
                        should_retry = retryable_classifier(exc)
                    except Exception:
                        _LOGGER.exception(
                            "retry classification failed",
                            extra={
                                "event": "retry.metadata_failed",
                                "job_id": lease.job_id,
                                "attempt": attempt_number,
                                "kind": "retryable",
                            },
                        )
                        should_retry = False

                    if attempt_number >= policy.max_attempts or not should_retry:
                        raise

                    delay_seconds = policy.delay_seconds(attempt_number)
                    if retry_after_seconds is not None:
                        delay_seconds = max(delay_seconds, retry_after_seconds)
                    total_backoff_seconds += delay_seconds

                    _LOGGER.warning(
                        "retryable provider failure; scheduling retry",
                        extra={
                            "event": "retry.scheduled",
                            "job_id": lease.job_id,
                            "attempt": attempt_number,
                            "next_attempt": attempt_number + 1,
                            "delay_seconds": delay_seconds,
                            "retry_after_seconds": retry_after_seconds,
                            "rate_limited": rate_limited,
                            "error_type": type(exc).__name__,
                        },
                    )
                    await _sleep_for_retry(delay_seconds)
                    continue

                actual_tokens = None
                if get_actual_tokens is not None:
                    try:
                        actual_tokens = get_actual_tokens(value)
                    except Exception:
                        _LOGGER.exception(
                            "actual token extraction failed; using estimated tokens",
                            extra={
                                "event": "retry.actual_tokens_failed",
                                "job_id": lease.job_id,
                                "attempt": attempt_number,
                            },
                        )

                status = await lease.complete(actual_tokens=actual_tokens)
                return ExecutionResult(
                    value=value,
                    attempts=attempt_number,
                    job_id=lease.job_id,
                    waited_seconds=total_waited_seconds,
                    backoff_seconds=total_backoff_seconds,
                    status=status,
                )

        raise RuntimeError("retry loop exited without returning a result")

    async def wait(
        self,
        *,
        model_family: str,
        model_limits: ModelLimitsLike,
        estimated_tokens: int,
        model_name: str | None = None,
        job_id: str | None = None,
        timeout: float | None = None,
    ) -> Permit:
        return await _acquire_with_observability(
            self._coordinator,
            model_family=model_family,
            model_name=model_name,
            model_limits=model_limits,
            estimated_tokens=estimated_tokens,
            job_id=job_id,
            timeout=timeout,
        )

    async def release(
        self,
        job_id: str,
        *,
        actual_tokens: int | None = None,
        rate_limited: bool = False,
        failure_message: str | None = None,
        retry_after_seconds: float | None = None,
    ) -> JobStatus:
        return await _release_with_observability(
            self._coordinator,
            job_id,
            actual_tokens=actual_tokens,
            rate_limited=rate_limited,
            failure_message=failure_message,
            retry_after_seconds=retry_after_seconds,
        )

    async def complete_job(
        self,
        job_id: str,
        *,
        actual_tokens: int | None = None,
        rate_limited: bool = False,
        retry_after_seconds: float | None = None,
    ) -> None:
        await _release_with_observability(
            self._coordinator,
            job_id,
            actual_tokens=actual_tokens,
            rate_limited=rate_limited,
            failure_message=None,
            retry_after_seconds=retry_after_seconds,
        )

    async def fail_job(
        self,
        job_id: str,
        message: str | None = None,
        *,
        actual_tokens: int | None = None,
        rate_limited: bool = False,
        retry_after_seconds: float | None = None,
    ) -> None:
        await _release_with_observability(
            self._coordinator,
            job_id,
            actual_tokens=actual_tokens,
            rate_limited=rate_limited,
            failure_message=message,
            retry_after_seconds=retry_after_seconds,
        )

    async def get_job_status(self, job_id: str) -> JobStatus:
        return await _get_job_status_with_observability(self._coordinator, job_id)

    async def get_statistics(self) -> StatisticsSnapshot:
        return await self._coordinator.get_statistics()

    async def aclose(self) -> None:
        await self._coordinator.aclose()
