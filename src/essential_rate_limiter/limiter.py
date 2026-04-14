from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

from .config import ModelLimits, RedisLimiterSettings
from .redis_backend import RedisBackend, RedisLease
from .types import (
    ModelQueueEstimate,
    ModelQueueEstimateRequest,
    ModelSnapshot,
    QueueEstimate,
)

T = TypeVar("T")

LOGGER = logging.getLogger("essential_rate_limiter")


def _release_in_background(lease: RedisLease, *, context: str) -> None:
    release_method = getattr(lease, "cleanup_release", lease.release)
    task = asyncio.create_task(
        release_method(),
        name=f"essential-rate-limiter-release-{lease.job_id}",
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
            await self.lease.release()
            return None
        _release_in_background(self.lease, context="slot")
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
        effective_settings = settings or RedisLimiterSettings(namespace=namespace)
        return cls(RedisBackend.from_url(url, settings=effective_settings, **kwargs))

    async def acquire(
        self,
        *,
        model: str,
        limits: ModelLimits,
        estimated_tokens: int,
        priority: bool = False,
        busy_threshold_seconds: float | None = None,
        timeout: float | None = None,
        job_id: str | None = None,
    ) -> RedisLease:
        return await self._backend.acquire(
            model=model,
            limits=limits,
            estimated_tokens=estimated_tokens,
            priority=priority,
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
            _release_in_background(lease, context="run")
            raise
        await lease.release()
        return result

    async def release(self, job_id: str, *, model: str | None = None) -> bool:
        return await self._backend.release(job_id, model=model)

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
