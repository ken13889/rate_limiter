from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from essential_rate_limiter import (
    DistributedRateLimiter,
    ModelLimits,
    ModelQueueMonitorRequest,
    ModelQueueStats,
    QueueEstimate,
    QueueWarningKind,
    collect_model_queue_stats,
    poll_model_queue_stats,
)
from essential_rate_limiter.types import ModelSnapshot


@dataclass(slots=True)
class _MonitoringBackendStub:
    estimates_by_model: dict[str, list[QueueEstimate]]
    snapshots_by_model: dict[str, list[ModelSnapshot]]
    estimate_calls: list[str] = field(default_factory=list)
    snapshot_calls: list[str] = field(default_factory=list)

    async def estimate(
        self,
        *,
        model: str,
        limits: ModelLimits,
        estimated_tokens: int,
        priority: bool,
        busy_threshold_seconds: float | None = None,
        tenant: str | None = None,
    ) -> QueueEstimate:
        del limits, estimated_tokens, priority, busy_threshold_seconds, tenant
        self.estimate_calls.append(model)
        estimates = self.estimates_by_model[model]
        index = min(self.estimate_calls.count(model) - 1, len(estimates) - 1)
        return estimates[index]

    async def snapshot(self, *, model: str) -> ModelSnapshot:
        self.snapshot_calls.append(model)
        snapshots = self.snapshots_by_model[model]
        index = min(self.snapshot_calls.count(model) - 1, len(snapshots) - 1)
        return snapshots[index]

    async def aclose(self) -> None:
        return None


@dataclass(slots=True)
class _CombinedStatsBackendStub:
    stats_by_model: dict[str, tuple[QueueEstimate, ModelSnapshot]]
    stats_calls: list[str] = field(default_factory=list)

    async def stats(
        self,
        *,
        model: str,
        limits: ModelLimits,
        estimated_tokens: int,
        priority: bool,
        retry_to_front: bool = False,
        busy_threshold_seconds: float | None = None,
        tenant: str | None = None,
    ) -> tuple[QueueEstimate, ModelSnapshot]:
        del limits, estimated_tokens, priority, busy_threshold_seconds, tenant
        self.stats_calls.append(model)
        return self.stats_by_model[model]

    async def estimate(
        self,
        *,
        model: str,
        limits: ModelLimits,
        estimated_tokens: int,
        priority: bool,
        busy_threshold_seconds: float | None = None,
        tenant: str | None = None,
    ) -> QueueEstimate:
        del model, limits, estimated_tokens, priority, busy_threshold_seconds, tenant
        raise AssertionError("collect_model_queue_stats should use stats() when available")

    async def snapshot(self, *, model: str) -> ModelSnapshot:
        del model
        raise AssertionError("collect_model_queue_stats should use stats() when available")

    async def aclose(self) -> None:
        return None


@pytest.mark.asyncio
async def test_collect_model_queue_stats_returns_usage_stats_and_warnings() -> None:
    backend = _MonitoringBackendStub(
        estimates_by_model={
            "gpt-5-mini": [
                QueueEstimate(
                    eta_seconds=90.0,
                    queue_position=8,
                    priority_depth=2,
                    standard_depth=5,
                )
            ],
            "gpt-5-nano": [
                QueueEstimate(
                    eta_seconds=0.0,
                    queue_position=1,
                    priority_depth=0,
                    standard_depth=0,
                )
            ],
        },
        snapshots_by_model={
            "gpt-5-mini": [
                ModelSnapshot(
                    model="gpt-5-mini",
                    priority_depth=2,
                    standard_depth=5,
                    running_count=3,
                    next_request_free_in_seconds=12.0,
                    next_token_free_in_seconds=45.0,
                    next_day_free_in_seconds=0.0,
                    adaptive_window_constrained_successes=2,
                )
            ],
            "gpt-5-nano": [
                ModelSnapshot(
                    model="gpt-5-nano",
                    priority_depth=0,
                    standard_depth=0,
                    running_count=1,
                    next_request_free_in_seconds=0.0,
                    next_token_free_in_seconds=0.0,
                    next_day_free_in_seconds=0.0,
                )
            ],
        },
    )
    limiter = DistributedRateLimiter(backend)
    requests = [
        ModelQueueMonitorRequest(
            model="gpt-5-mini",
            limits=ModelLimits(rpm=600),
            estimated_tokens=900,
            warning_queue_length=5,
            warning_eta_seconds=60.0,
        ),
        ModelQueueMonitorRequest(
            model="gpt-5-nano",
            limits=ModelLimits(rpm=1_200),
            estimated_tokens=300,
        ),
    ]

    stats_by_model = await collect_model_queue_stats(limiter, requests)

    mini = stats_by_model["gpt-5-mini"]
    assert isinstance(mini, ModelQueueStats)
    assert mini.queue_length == 7
    assert mini.running_count == 3
    assert mini.eta_seconds == pytest.approx(90.0)
    assert mini.next_token_free_in_seconds == pytest.approx(45.0)
    assert mini.adaptive_window_constrained_successes == 2
    assert [warning.kind for warning in mini.warnings] == [
        QueueWarningKind.QUEUE_LENGTH,
        QueueWarningKind.ETA_SECONDS,
    ]

    nano = stats_by_model["gpt-5-nano"]
    assert nano.queue_length == 0
    assert nano.running_count == 1
    assert nano.warnings == ()
    assert backend.estimate_calls == ["gpt-5-mini", "gpt-5-nano"]
    assert backend.snapshot_calls == ["gpt-5-mini", "gpt-5-nano"]


@pytest.mark.asyncio
async def test_collect_model_queue_stats_prefers_combined_stats_backend() -> None:
    backend = _CombinedStatsBackendStub(
        stats_by_model={
            "gpt-5-mini": (
                QueueEstimate(
                    eta_seconds=30.0,
                    queue_position=4,
                    priority_depth=1,
                    standard_depth=2,
                ),
                ModelSnapshot(
                    model="gpt-5-mini",
                    priority_depth=1,
                    standard_depth=2,
                    running_count=2,
                    next_request_free_in_seconds=4.0,
                    next_token_free_in_seconds=9.0,
                    next_day_free_in_seconds=0.0,
                    adaptive_window_constrained_successes=1,
                ),
            )
        }
    )
    limiter = DistributedRateLimiter(backend)

    stats_by_model = await collect_model_queue_stats(
        limiter,
        [
            ModelQueueMonitorRequest(
                model="gpt-5-mini",
                limits=ModelLimits(rpm=600),
                estimated_tokens=900,
            )
        ],
    )

    mini = stats_by_model["gpt-5-mini"]
    assert mini.queue_length == 3
    assert mini.running_count == 2
    assert mini.eta_seconds == pytest.approx(30.0)
    assert mini.next_token_free_in_seconds == pytest.approx(9.0)
    assert mini.adaptive_window_constrained_successes == 1
    assert backend.stats_calls == ["gpt-5-mini"]


@pytest.mark.asyncio
async def test_poll_model_queue_stats_repeats_until_max_polls() -> None:
    backend = _MonitoringBackendStub(
        estimates_by_model={
            "gpt-5-mini": [
                QueueEstimate(
                    eta_seconds=10.0,
                    queue_position=3,
                    priority_depth=1,
                    standard_depth=1,
                ),
                QueueEstimate(
                    eta_seconds=0.0,
                    queue_position=1,
                    priority_depth=0,
                    standard_depth=0,
                ),
            ]
        },
        snapshots_by_model={
            "gpt-5-mini": [
                ModelSnapshot(
                    model="gpt-5-mini",
                    priority_depth=1,
                    standard_depth=1,
                    running_count=2,
                    next_request_free_in_seconds=3.0,
                    next_token_free_in_seconds=5.0,
                    next_day_free_in_seconds=0.0,
                ),
                ModelSnapshot(
                    model="gpt-5-mini",
                    priority_depth=0,
                    standard_depth=0,
                    running_count=1,
                    next_request_free_in_seconds=0.0,
                    next_token_free_in_seconds=0.0,
                    next_day_free_in_seconds=0.0,
                ),
            ]
        },
    )
    limiter = DistributedRateLimiter(backend)
    requests = [
        ModelQueueMonitorRequest(
            model="gpt-5-mini",
            limits=ModelLimits(rpm=600),
            estimated_tokens=900,
        )
    ]

    poller = poll_model_queue_stats(limiter, requests, interval_seconds=0.01, max_polls=2)
    first = await anext(poller)
    second = await anext(poller)

    assert first["gpt-5-mini"].queue_length == 2
    assert first["gpt-5-mini"].running_count == 2
    assert second["gpt-5-mini"].queue_length == 0
    assert second["gpt-5-mini"].running_count == 1

    with pytest.raises(StopAsyncIteration):
        await anext(poller)


@pytest.mark.asyncio
async def test_poll_model_queue_stats_validates_inputs() -> None:
    backend = _MonitoringBackendStub(
        estimates_by_model={
            "gpt-5-mini": [
                QueueEstimate(
                    eta_seconds=0.0,
                    queue_position=1,
                    priority_depth=0,
                    standard_depth=0,
                )
            ]
        },
        snapshots_by_model={
            "gpt-5-mini": [
                ModelSnapshot(
                    model="gpt-5-mini",
                    priority_depth=0,
                    standard_depth=0,
                    running_count=0,
                    next_request_free_in_seconds=0.0,
                    next_token_free_in_seconds=0.0,
                    next_day_free_in_seconds=0.0,
                )
            ]
        },
    )
    limiter = DistributedRateLimiter(backend)
    request = ModelQueueMonitorRequest(
        model="gpt-5-mini",
        limits=ModelLimits(rpm=600),
        estimated_tokens=900,
    )

    with pytest.raises(ValueError, match="requests must contain at least one model"):
        await collect_model_queue_stats(limiter, [])

    with pytest.raises(ValueError, match="requests must contain unique model names"):
        await collect_model_queue_stats(limiter, [request, request])

    with pytest.raises(ValueError, match="warning_queue_length must be > 0"):
        await collect_model_queue_stats(
            limiter,
            [
                ModelQueueMonitorRequest(
                    model="gpt-5-mini",
                    limits=ModelLimits(rpm=600),
                    estimated_tokens=900,
                    warning_queue_length=0,
                )
            ],
        )

    with pytest.raises(ValueError, match="warning_eta_seconds must be > 0"):
        await collect_model_queue_stats(
            limiter,
            [
                ModelQueueMonitorRequest(
                    model="gpt-5-mini",
                    limits=ModelLimits(rpm=600),
                    estimated_tokens=900,
                    warning_eta_seconds=0.0,
                )
            ],
        )

    with pytest.raises(ValueError, match="interval_seconds must be > 0"):
        poller = poll_model_queue_stats(limiter, [request], interval_seconds=0.0)
        await anext(poller)

    with pytest.raises(ValueError, match="max_polls must be > 0"):
        poller = poll_model_queue_stats(limiter, [request], interval_seconds=1.0, max_polls=0)
        await anext(poller)
