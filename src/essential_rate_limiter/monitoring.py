from __future__ import annotations

import asyncio
import math
from collections.abc import AsyncIterator, Sequence
from typing import TYPE_CHECKING

from .types import (
    ModelQueueMonitorRequest,
    ModelQueueStats,
    ModelQueueWarning,
    QueueWarningKind,
)

if TYPE_CHECKING:
    from .limiter import DistributedRateLimiter


def _validate_monitor_requests(requests: Sequence[ModelQueueMonitorRequest]) -> None:
    if not requests:
        raise ValueError("requests must contain at least one model")

    seen_models: set[str] = set()
    for request in requests:
        if request.model in seen_models:
            raise ValueError("requests must contain unique model names")
        seen_models.add(request.model)

        if request.warning_queue_length is not None and request.warning_queue_length <= 0:
            raise ValueError("warning_queue_length must be > 0")
        if request.warning_eta_seconds is not None:
            if not math.isfinite(request.warning_eta_seconds):
                raise ValueError("warning_eta_seconds must be finite")
            if request.warning_eta_seconds <= 0:
                raise ValueError("warning_eta_seconds must be > 0")


def _validate_poll_options(*, interval_seconds: float, max_polls: int | None) -> None:
    if not math.isfinite(interval_seconds):
        raise ValueError("interval_seconds must be finite")
    if interval_seconds <= 0:
        raise ValueError("interval_seconds must be > 0")
    if max_polls is not None and max_polls <= 0:
        raise ValueError("max_polls must be > 0")


def _warnings_for_stats(
    request: ModelQueueMonitorRequest,
    *,
    queue_length: int,
    eta_seconds: float,
) -> tuple[ModelQueueWarning, ...]:
    warnings: list[ModelQueueWarning] = []
    if request.warning_queue_length is not None and queue_length >= request.warning_queue_length:
        warnings.append(
            ModelQueueWarning(
                model=request.model,
                kind=QueueWarningKind.QUEUE_LENGTH,
                threshold=float(request.warning_queue_length),
                observed=float(queue_length),
                message=(
                    f"model={request.model!r} queue length is {queue_length} "
                    f"which meets or exceeds the warning threshold "
                    f"{request.warning_queue_length}"
                ),
            )
        )
    if request.warning_eta_seconds is not None and eta_seconds >= request.warning_eta_seconds:
        warnings.append(
            ModelQueueWarning(
                model=request.model,
                kind=QueueWarningKind.ETA_SECONDS,
                threshold=request.warning_eta_seconds,
                observed=eta_seconds,
                message=(
                    f"model={request.model!r} estimated start time is {eta_seconds:.3f}s "
                    f"which meets or exceeds the warning threshold "
                    f"{request.warning_eta_seconds:.3f}s"
                ),
            )
        )
    return tuple(warnings)


async def collect_model_queue_stats(
    limiter: DistributedRateLimiter,
    requests: Sequence[ModelQueueMonitorRequest],
) -> dict[str, ModelQueueStats]:
    _validate_monitor_requests(requests)

    estimates_task = asyncio.gather(
        *(
            limiter.estimate(
                model=request.model,
                limits=request.limits,
                estimated_tokens=request.estimated_tokens,
                priority=request.priority,
                busy_threshold_seconds=request.busy_threshold_seconds,
            )
            for request in requests
        )
    )
    snapshots_task = asyncio.gather(
        *(limiter.snapshot(model=request.model) for request in requests)
    )
    estimates, snapshots = await asyncio.gather(estimates_task, snapshots_task)

    results: dict[str, ModelQueueStats] = {}
    for request, estimate, snapshot in zip(requests, estimates, snapshots, strict=True):
        queue_length = estimate.priority_depth + estimate.standard_depth
        warnings = _warnings_for_stats(
            request,
            queue_length=queue_length,
            eta_seconds=estimate.eta_seconds,
        )
        results[request.model] = ModelQueueStats(
            model=request.model,
            queue_length=queue_length,
            eta_seconds=estimate.eta_seconds,
            queue_position=estimate.queue_position,
            running_count=snapshot.running_count,
            priority_depth=estimate.priority_depth,
            standard_depth=estimate.standard_depth,
            next_request_free_in_seconds=snapshot.next_request_free_in_seconds,
            next_token_free_in_seconds=snapshot.next_token_free_in_seconds,
            next_day_free_in_seconds=snapshot.next_day_free_in_seconds,
            warnings=warnings,
        )
    return results


async def poll_model_queue_stats(
    limiter: DistributedRateLimiter,
    requests: Sequence[ModelQueueMonitorRequest],
    *,
    interval_seconds: float = 1.0,
    max_polls: int | None = None,
) -> AsyncIterator[dict[str, ModelQueueStats]]:
    _validate_monitor_requests(requests)
    _validate_poll_options(interval_seconds=interval_seconds, max_polls=max_polls)

    poll_count = 0
    while True:
        yield await collect_model_queue_stats(limiter, requests)

        poll_count += 1
        if max_polls is not None and poll_count >= max_polls:
            return
        await asyncio.sleep(interval_seconds)