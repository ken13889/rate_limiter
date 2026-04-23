from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Sequence
from dataclasses import dataclass, replace
from typing import Any, TypeVar, cast

from .config import ModelLimits, RedisLimiterSettings
from .redis_backend import RedisBackend, RedisLease
from .types import (
    CompletionFeedback,
    CompletionStatus,
    ModelQueueEstimate,
    ModelQueueEstimateRequest,
    ModelSnapshot,
    QueueEstimate,
)

T = TypeVar("T")

LOGGER = logging.getLogger("essential_rate_limiter")


def _finalize_in_background(
    lease: RedisLease,
    *,
    context: str,
    feedback: CompletionFeedback | None = None,
) -> None:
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
    task: asyncio.Task[bool] = asyncio.create_task(
        coroutine,
        name=task_name,
    )

    def _done_callback(completed_task: asyncio.Task[bool]) -> None:
        try:
            completed_task.result()
        except asyncio.CancelledError:
            return
        except Exception:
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
        )
        return self.lease

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc, tb
        if self.lease is None:
            return None
        if exc_type is None:
            await _cleanup_after_success(self.lease)
            return None
        _finalize_in_background(
            self.lease,
            context="slot",
            feedback=CompletionFeedback(status=CompletionStatus.ERROR),
        )
        return None


class DistributedRateLimiter:
    def __init__(self, backend: RedisBackend) -> None:
        self._backend = backend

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
    ) -> T:
        lease = await self.acquire(
            model=model,
            limits=limits,
            estimated_tokens=estimated_tokens,
            priority=priority,
            busy_threshold_seconds=busy_threshold_seconds,
            timeout=timeout,
            job_id=job_id,
        )
        try:
            result = await operation()
        except BaseException:
            _finalize_in_background(
                lease,
                context="run",
                feedback=CompletionFeedback(status=CompletionStatus.ERROR),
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
    ) -> QueueEstimate:
        return await self._backend.estimate(
            model=model,
            limits=limits,
            estimated_tokens=estimated_tokens,
            priority=priority,
            busy_threshold_seconds=busy_threshold_seconds,
        )

    async def stats(
        self,
        *,
        model: str,
        limits: ModelLimits,
        estimated_tokens: int,
        priority: bool = False,
        busy_threshold_seconds: float | None = None,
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
                busy_threshold_seconds=busy_threshold_seconds,
            )
        estimate_task = self.estimate(
            model=model,
            limits=limits,
            estimated_tokens=estimated_tokens,
            priority=priority,
            busy_threshold_seconds=busy_threshold_seconds,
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
        await self._backend.aclose()
