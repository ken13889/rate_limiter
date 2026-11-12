from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Sequence
from dataclasses import dataclass, replace
from typing import Any, TypeVar, cast

from .config import ModelLimits, RedisLimiterSettings
from .errors import CleanupFailureError
from .redis_backend import RedisBackend, RedisLease
from .retry import _feedback_for_exception
from .types import (
    CompletionFeedback,
    ModelQueueEstimate,
    ModelQueueEstimateRequest,
    ModelSnapshot,
    QueueEstimate,
)

T = TypeVar("T")

LOGGER = logging.getLogger("essential_rate_limiter")


def _exception_feedback(exc: BaseException) -> CompletionFeedback:
    return _feedback_for_exception(exc)


def _background_cleanup_task(
    lease: RedisLease,
    *,
    feedback: CompletionFeedback | None = None,
) -> asyncio.Task[bool]:
    cleanup_complete = getattr(lease, "cleanup_complete", None)
    if cleanup_complete is not None and feedback is not None:
        coroutine = cast(
            Callable[[CompletionFeedback], Coroutine[Any, Any, bool]],
            cleanup_complete,
        )(feedback)
        task_name = f"essential-rate-limiter-complete-{lease.job_id}"
    else:
        cleanup_release = getattr(lease, "cleanup_release", None)
        if cleanup_release is not None:
            coroutine = cast(Callable[[], Coroutine[Any, Any, bool]], cleanup_release)()
        else:
            coroutine = lease.release()
        task_name = f"essential-rate-limiter-release-{lease.job_id}"
    return asyncio.create_task(
        coroutine,
        name=task_name,
    )


async def _complete_or_release(
    lease: RedisLease,
    feedback: CompletionFeedback | None = None,
) -> bool:
    complete_method = getattr(lease, "complete", None)
    if complete_method is not None:
        return await cast(
            Callable[[CompletionFeedback | None], Awaitable[bool]],
            complete_method,
        )(feedback)
    return await lease.release()


async def _cleanup_after_success(
    lease: RedisLease,
    feedback: CompletionFeedback | None = None,
) -> bool:
    cleanup_complete = getattr(lease, "cleanup_complete", None)
    if cleanup_complete is not None:
        return await cast(
            Callable[[CompletionFeedback | None], Awaitable[bool]],
            cleanup_complete,
        )(feedback)

    cleanup_release = getattr(lease, "cleanup_release", None)
    if cleanup_release is not None:
        return await cast(Callable[[], Awaitable[bool]], cleanup_release)()

    return await _complete_or_release(lease, feedback)


@dataclass(slots=True)
class _Slot:
    limiter: DistributedRateLimiter
    model: str
    limits: ModelLimits
    estimated_tokens: int
    priority: bool
    busy_threshold_seconds: float | None
    timeout: float | None
    job_id: str | None
    on_wait: Callable[[QueueEstimate], None] | None = None
    tenant: str | None = None
    lease: RedisLease | None = None

    async def __aenter__(self) -> RedisLease:
        self.lease = await self.limiter.acquire(
            model=self.model,
            limits=self.limits,
            estimated_tokens=self.estimated_tokens,
            priority=self.priority,
            busy_threshold_seconds=self.busy_threshold_seconds,
            timeout=self.timeout,
            job_id=self.job_id,
            on_wait=self.on_wait,
            tenant=self.tenant,
        )
        return self.lease

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del tb
        if self.lease is None:
            return None
        if exc_type is None:
            await _cleanup_after_success(self.lease)
            return None
        self.limiter._finalize_in_background(
            self.lease,
            context="slot",
            feedback=_exception_feedback(exc),
        )
        return None


class DistributedRateLimiter:
    def __init__(self, backend: RedisBackend) -> None:
        self._backend = backend
        self._background_cleanup_tasks: set[asyncio.Task[bool]] = set()
        self._background_cleanup_failures: list[tuple[str, str, str, BaseException]] = []

    def _finalize_in_background(
        self,
        lease: RedisLease,
        *,
        context: str,
        feedback: CompletionFeedback | None = None,
    ) -> None:
        task = _background_cleanup_task(lease, feedback=feedback)
        self._background_cleanup_tasks.add(task)

        def _done_callback(completed_task: asyncio.Task[bool]) -> None:
            self._background_cleanup_tasks.discard(completed_task)
            try:
                completed_task.result()
            except asyncio.CancelledError:
                LOGGER.warning(
                    "lease cleanup task was cancelled",
                    extra={
                        "context": context,
                        "job_id": lease.job_id,
                        "model": lease.model,
                    },
                )
            except Exception:
                self._background_cleanup_failures.append(
                    (
                        context,
                        lease.job_id,
                        lease.model,
                        cast(BaseException, completed_task.exception()),
                    )
                )
                LOGGER.warning(
                    "lease release failed during cleanup",
                    extra={
                        "context": context,
                        "job_id": lease.job_id,
                        "model": lease.model,
                    },
                    exc_info=True,
                )

        task.add_done_callback(_done_callback)

    async def _drain_background_cleanup_tasks(self) -> None:
        while self._background_cleanup_tasks:
            pending_tasks = tuple(self._background_cleanup_tasks)
            await asyncio.gather(
                *(asyncio.shield(task) for task in pending_tasks),
                return_exceptions=True,
            )
        if self._background_cleanup_failures:
            context, job_id, model, exc = self._background_cleanup_failures[0]
            failure_count = len(self._background_cleanup_failures)
            self._background_cleanup_failures.clear()
            raise CleanupFailureError(
                context=context,
                job_id=job_id,
                model=model,
                failure_count=failure_count,
            ) from exc

    async def __aenter__(self) -> DistributedRateLimiter:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        await self.aclose()

    @classmethod
    def redis_from_url(
        cls,
        url: str,
        *,
        settings: RedisLimiterSettings | None = None,
        namespace: str = "essential-rate-limiter:v1",
        **kwargs: Any,
    ) -> DistributedRateLimiter:
        if settings is None:
            effective_settings = RedisLimiterSettings(namespace=namespace)
        elif namespace != "essential-rate-limiter:v1" and settings.namespace != namespace:
            effective_settings = replace(settings, namespace=namespace)
        else:
            effective_settings = settings
        return cls(RedisBackend.from_url(url, settings=effective_settings, **kwargs))

    async def acquire(
        self,
        *,
        model: str,
        limits: ModelLimits,
        estimated_tokens: int,
        priority: bool = False,
        retry_to_front: bool = False,
        busy_threshold_seconds: float | None = None,
        timeout: float | None = None,
        job_id: str | None = None,
        on_wait: Callable[[QueueEstimate], None] | None = None,
        tenant: str | None = None,
    ) -> RedisLease:
        return await self._backend.acquire(
            model=model,
            limits=limits,
            estimated_tokens=estimated_tokens,
            priority=priority,
            retry_to_front=retry_to_front,
            busy_threshold_seconds=busy_threshold_seconds,
            timeout=timeout,
            job_id=job_id,
            on_wait=on_wait,
            tenant=tenant,
        )

    def slot(
        self,
        *,
        model: str,
        limits: ModelLimits,
        estimated_tokens: int,
        priority: bool = False,
        busy_threshold_seconds: float | None = None,
        timeout: float | None = None,
        job_id: str | None = None,
        on_wait: Callable[[QueueEstimate], None] | None = None,
        tenant: str | None = None,
    ) -> _Slot:
        return _Slot(
            limiter=self,
            model=model,
            limits=limits,
            estimated_tokens=estimated_tokens,
            priority=priority,
            busy_threshold_seconds=busy_threshold_seconds,
            timeout=timeout,
            job_id=job_id,
            on_wait=on_wait,
            tenant=tenant,
        )

    async def run(
        self,
        *,
        model: str,
        limits: ModelLimits,
        estimated_tokens: int,
        operation: Callable[[], Awaitable[T]],
        priority: bool = False,
        busy_threshold_seconds: float | None = None,
        timeout: float | None = None,
        job_id: str | None = None,
        tenant: str | None = None,
    ) -> T:
        lease = await self.acquire(
            model=model,
            limits=limits,
            estimated_tokens=estimated_tokens,
            priority=priority,
            busy_threshold_seconds=busy_threshold_seconds,
            timeout=timeout,
            job_id=job_id,
            tenant=tenant,
        )
        try:
            result = await operation()
        except BaseException as exc:
            self._finalize_in_background(
                lease,
                context="run",
                feedback=_exception_feedback(exc),
            )
            raise
        await _cleanup_after_success(lease)
        return result

    async def release(self, job_id: str, *, model: str | None = None) -> bool:
        return await self._backend.release(job_id, model=model)

    async def complete(
        self,
        job_id: str,
        *,
        model: str | None = None,
        feedback: CompletionFeedback | None = None,
    ) -> bool:
        return await self._backend.complete(job_id, model=model, feedback=feedback)

    async def cleanup_model(self, *, model: str, limits: ModelLimits) -> ModelSnapshot:
        return await self._backend.cleanup_model(model=model, limits=limits)

    async def snapshot(self, *, model: str) -> ModelSnapshot:
        return await self._backend.snapshot(model=model)

    async def estimate(
        self,
        *,
        model: str,
        limits: ModelLimits,
        estimated_tokens: int,
        priority: bool = False,
        busy_threshold_seconds: float | None = None,
        tenant: str | None = None,
    ) -> QueueEstimate:
        return await self._backend.estimate(
            model=model,
            limits=limits,
            estimated_tokens=estimated_tokens,
            priority=priority,
            busy_threshold_seconds=busy_threshold_seconds,
            tenant=tenant,
        )

    async def stats(
        self,
        *,
        model: str,
        limits: ModelLimits,
        estimated_tokens: int,
        priority: bool = False,
        retry_to_front: bool = False,
        busy_threshold_seconds: float | None = None,
        tenant: str | None = None,
    ) -> tuple[QueueEstimate, ModelSnapshot]:
        stats_method = getattr(self._backend, "stats", None)
        if stats_method is not None:
            return await cast(
                Callable[..., Awaitable[tuple[QueueEstimate, ModelSnapshot]]],
                stats_method,
            )(
                model=model,
                limits=limits,
                estimated_tokens=estimated_tokens,
                priority=priority,
                retry_to_front=retry_to_front,
                busy_threshold_seconds=busy_threshold_seconds,
                tenant=tenant,
            )
        estimate_task = self.estimate(
            model=model,
            limits=limits,
            estimated_tokens=estimated_tokens,
            priority=priority,
            busy_threshold_seconds=busy_threshold_seconds,
            tenant=tenant,
        )
        snapshot_task = self.snapshot(model=model)
        return await asyncio.gather(estimate_task, snapshot_task)

    async def _poll_queue_estimate(
        self,
        request: ModelQueueEstimateRequest,
    ) -> ModelQueueEstimate:
        estimate = await self.estimate(
            model=request.model,
            limits=request.limits,
            estimated_tokens=request.estimated_tokens,
            priority=request.priority,
            busy_threshold_seconds=request.busy_threshold_seconds,
        )
        queue_length = estimate.priority_depth + estimate.standard_depth
        return ModelQueueEstimate(
            model=request.model,
            queue_length=queue_length,
            eta_seconds=estimate.eta_seconds,
            queue_position=estimate.queue_position,
            priority_depth=estimate.priority_depth,
            standard_depth=estimate.standard_depth,
        )

    async def poll_queue_estimates(
        self,
        requests: Sequence[ModelQueueEstimateRequest],
        *,
        interval_seconds: float = 1.0,
        max_polls: int | None = None,
    ) -> AsyncIterator[dict[str, ModelQueueEstimate]]:
        if not math.isfinite(interval_seconds):
            raise ValueError("interval_seconds must be finite")
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be > 0")
        if not requests:
            raise ValueError("requests must contain at least one model")
        if max_polls is not None and max_polls <= 0:
            raise ValueError("max_polls must be > 0")

        seen_models: set[str] = set()
        for request in requests:
            if request.model in seen_models:
                raise ValueError("requests must contain unique model names")
            seen_models.add(request.model)

        poll_count = 0
        while True:
            model_estimates = await asyncio.gather(
                *(self._poll_queue_estimate(request) for request in requests)
            )
            yield {estimate.model: estimate for estimate in model_estimates}

            poll_count += 1
            if max_polls is not None and poll_count >= max_polls:
                return
            await asyncio.sleep(interval_seconds)

    async def aclose(self) -> None:
        cleanup_error: BaseException | None = None
        try:
            await self._drain_background_cleanup_tasks()
        except BaseException as exc:
            cleanup_error = exc
        try:
            await self._backend.aclose()
        finally:
            if cleanup_error is not None:
                raise cleanup_error
