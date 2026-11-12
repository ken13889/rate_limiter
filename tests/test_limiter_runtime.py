from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import ClassVar

import pytest

from essential_rate_limiter import (
    CleanupFailureError,
    CompletionFeedback,
    CompletionStatus,
    DistributedRateLimiter,
    ErrorClassification,
    LeaseInfo,
    LeaseLostError,
    ModelLimits,
    ModelQueueEstimateRequest,
    QueueEstimate,
    QueuePriority,
    RedisLimiterSettings,
)
from essential_rate_limiter.redis_backend import RedisLease


@dataclass(slots=True)
class _LeaseStub:
    job_id: str = "job-1"
    model: str = "gpt-5-mini"
    waited_seconds: float = 0.0
    release_delay_seconds: float = 0.0
    release_exception: Exception | None = None
    release_started: asyncio.Event = field(default_factory=asyncio.Event)
    release_finished: asyncio.Event = field(default_factory=asyncio.Event)

    async def release(self) -> bool:
        self.release_started.set()
        try:
            if self.release_delay_seconds > 0:
                await asyncio.sleep(self.release_delay_seconds)
            if self.release_exception is not None:
                raise self.release_exception
            return True
        finally:
            self.release_finished.set()


@dataclass(slots=True)
class _CompletionLeaseStub(_LeaseStub):
    complete_calls: list[CompletionFeedback | None] = field(default_factory=list)

    async def complete(self, feedback: CompletionFeedback | None = None) -> bool:
        self.complete_calls.append(feedback)
        self.release_finished.set()
        return True


@dataclass(slots=True)
class _CleanupCompletionLeaseStub(_LeaseStub):
    cleanup_calls: list[CompletionFeedback | None] = field(default_factory=list)
    cleanup_started: asyncio.Event = field(default_factory=asyncio.Event)
    allow_cleanup_finish: asyncio.Event = field(default_factory=asyncio.Event)
    cleanup_finished: asyncio.Event = field(default_factory=asyncio.Event)

    async def cleanup_complete(self, feedback: CompletionFeedback | None = None) -> bool:
        self.cleanup_calls.append(feedback)
        self.cleanup_started.set()
        try:
            await self.allow_cleanup_finish.wait()
            return True
        finally:
            self.cleanup_finished.set()


@dataclass(slots=True)
class _BackendStub:
    lease: _LeaseStub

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
    ) -> _LeaseStub:
        del (
            tenant,
            model,
            limits,
            estimated_tokens,
            priority,
            retry_to_front,
            busy_threshold_seconds,
            timeout,
            job_id,
        )
        return self.lease

    async def aclose(self) -> None:
        return None


@dataclass(slots=True)
class _RetryingHeartbeatBackendStub:
    heartbeat_calls: int = 0
    release_calls: int = 0
    settings: RedisLimiterSettings = field(
        default_factory=lambda: RedisLimiterSettings(
            queued_lease_seconds=0.2,
            running_lease_seconds=1.0,
            heartbeat_interval_seconds=0.05,
            max_poll_seconds=0.05,
        )
    )

    async def heartbeat(self, job_id: str, *, model: str | None = None) -> bool:
        del job_id, model
        self.heartbeat_calls += 1
        if self.heartbeat_calls == 1:
            raise RuntimeError("transient heartbeat failure")
        return True

    async def release(self, job_id: str, *, model: str | None = None) -> bool:
        del job_id, model
        self.release_calls += 1
        return True


@dataclass(slots=True)
class _RetryingReleaseBackendStub:
    release_calls: int = 0
    settings: RedisLimiterSettings = field(default_factory=RedisLimiterSettings)

    async def heartbeat(self, job_id: str, *, model: str | None = None) -> bool:
        del job_id, model
        return True

    async def release(self, job_id: str, *, model: str | None = None) -> bool:
        del job_id, model
        self.release_calls += 1
        if self.release_calls == 1:
            raise RuntimeError("transient release failure")
        return True


@dataclass(slots=True)
class _LostLeaseBackendStub:
    heartbeat_calls: int = 0
    release_calls: int = 0
    settings: RedisLimiterSettings = field(
        default_factory=lambda: RedisLimiterSettings(
            queued_lease_seconds=0.2,
            running_lease_seconds=1.0,
            heartbeat_interval_seconds=0.05,
            max_poll_seconds=0.05,
        )
    )

    async def heartbeat(self, job_id: str, *, model: str | None = None) -> bool:
        del job_id, model
        self.heartbeat_calls += 1
        return False

    async def release(self, job_id: str, *, model: str | None = None) -> bool:
        del job_id, model
        self.release_calls += 1
        return False


@dataclass(slots=True)
class _ExpiredHeartbeatBackendStub:
    heartbeat_calls: int = 0
    release_calls: int = 0
    settings: RedisLimiterSettings = field(
        default_factory=lambda: RedisLimiterSettings(
            queued_lease_seconds=0.2,
            running_lease_seconds=0.16,
            heartbeat_interval_seconds=0.05,
            max_poll_seconds=0.05,
        )
    )

    async def heartbeat(self, job_id: str, *, model: str | None = None) -> bool:
        del job_id, model
        self.heartbeat_calls += 1
        raise RuntimeError("redis unavailable")

    async def release(self, job_id: str, *, model: str | None = None) -> bool:
        del job_id, model
        self.release_calls += 1
        return True


@dataclass(slots=True)
class _PollingBackendStub:
    estimates_by_model: dict[str, list[QueueEstimate]]
    settings: RedisLimiterSettings = field(default_factory=RedisLimiterSettings)
    estimate_calls: list[str] = field(default_factory=list)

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
        index = min(len(self.estimate_calls_for_model(model)) - 1, len(estimates) - 1)
        return estimates[index]

    def estimate_calls_for_model(self, model: str) -> list[str]:
        return [call for call in self.estimate_calls if call == model]

    async def aclose(self) -> None:
        return None


@dataclass(slots=True)
class _CleanupReleaseFailureBackendStub:
    heartbeat_calls: int = 0
    release_calls: int = 0
    lease: RedisLease | None = None
    settings: RedisLimiterSettings = field(
        default_factory=lambda: RedisLimiterSettings(
            queued_lease_seconds=0.2,
            running_lease_seconds=0.3,
            heartbeat_interval_seconds=0.05,
            max_poll_seconds=0.05,
        )
    )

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
        del (
            tenant,
            model,
            limits,
            estimated_tokens,
            priority,
            retry_to_front,
            busy_threshold_seconds,
            timeout,
        )
        if self.lease is None:
            self.lease = _lease_for_backend(self, job_id=job_id or "job-1")
        self.lease.start_heartbeat()
        return self.lease

    async def heartbeat(self, job_id: str, *, model: str | None = None) -> bool:
        del job_id, model
        self.heartbeat_calls += 1
        return True

    async def release(self, job_id: str, *, model: str | None = None) -> bool:
        del job_id, model
        self.release_calls += 1
        raise RuntimeError("transient release failure")

    async def aclose(self) -> None:
        return None


@dataclass(slots=True)
class _CleanupRetryBackendStub:
    heartbeat_calls: int = 0
    release_calls: int = 0
    lease: RedisLease | None = None
    settings: RedisLimiterSettings = field(
        default_factory=lambda: RedisLimiterSettings(
            queued_lease_seconds=0.2,
            running_lease_seconds=0.4,
            heartbeat_interval_seconds=0.05,
            max_poll_seconds=0.05,
        )
    )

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
        del (
            tenant,
            model,
            limits,
            estimated_tokens,
            priority,
            retry_to_front,
            busy_threshold_seconds,
            timeout,
        )
        if self.lease is None:
            self.lease = _lease_for_backend(self, job_id=job_id or "job-1")
        self.lease.start_heartbeat()
        return self.lease

    async def heartbeat(self, job_id: str, *, model: str | None = None) -> bool:
        del job_id, model
        self.heartbeat_calls += 1
        return True

    async def release(self, job_id: str, *, model: str | None = None) -> bool:
        del job_id, model
        self.release_calls += 1
        if self.release_calls == 1:
            raise RuntimeError("transient release failure")
        return True

    async def aclose(self) -> None:
        return None


@dataclass(slots=True)
class _ReleaseRaceBackendStub:
    heartbeat_calls: int = 0
    release_calls: int = 0
    release_started: asyncio.Event = field(default_factory=asyncio.Event)
    allow_release_finish: asyncio.Event = field(default_factory=asyncio.Event)
    settings: RedisLimiterSettings = field(
        default_factory=lambda: RedisLimiterSettings(
            queued_lease_seconds=0.2,
            running_lease_seconds=1.0,
            heartbeat_interval_seconds=0.05,
            max_poll_seconds=0.05,
        )
    )

    async def heartbeat(self, job_id: str, *, model: str | None = None) -> bool:
        del job_id, model
        self.heartbeat_calls += 1
        if self.release_started.is_set():
            return False
        return True

    async def release(self, job_id: str, *, model: str | None = None) -> bool:
        del job_id, model
        self.release_calls += 1
        self.release_started.set()
        await self.allow_release_finish.wait()
        return True


@dataclass(slots=True)
class _CancellationSafeReleaseBackendStub:
    heartbeat_calls: int = 0
    release_calls: int = 0
    release_started: asyncio.Event = field(default_factory=asyncio.Event)
    allow_release_finish: asyncio.Event = field(default_factory=asyncio.Event)
    settings: RedisLimiterSettings = field(
        default_factory=lambda: RedisLimiterSettings(
            queued_lease_seconds=0.2,
            running_lease_seconds=1.0,
            heartbeat_interval_seconds=0.05,
            max_poll_seconds=0.05,
        )
    )

    async def heartbeat(self, job_id: str, *, model: str | None = None) -> bool:
        del job_id, model
        self.heartbeat_calls += 1
        return True

    async def release(self, job_id: str, *, model: str | None = None) -> bool:
        del job_id, model
        self.release_calls += 1
        self.release_started.set()
        await self.allow_release_finish.wait()
        return True


@dataclass(slots=True)
class _CancellationSafeCompleteBackendStub:
    heartbeat_calls: int = 0
    complete_calls: int = 0
    release_calls: int = 0
    complete_started: asyncio.Event = field(default_factory=asyncio.Event)
    allow_complete_finish: asyncio.Event = field(default_factory=asyncio.Event)
    settings: RedisLimiterSettings = field(
        default_factory=lambda: RedisLimiterSettings(
            queued_lease_seconds=0.2,
            running_lease_seconds=1.0,
            heartbeat_interval_seconds=0.05,
            max_poll_seconds=0.05,
        )
    )

    async def heartbeat(self, job_id: str, *, model: str | None = None) -> bool:
        del job_id, model
        self.heartbeat_calls += 1
        return True

    async def complete(
        self,
        job_id: str,
        *,
        model: str | None = None,
        feedback: CompletionFeedback | None = None,
    ) -> bool:
        del job_id, model, feedback
        self.complete_calls += 1
        self.complete_started.set()
        await self.allow_complete_finish.wait()
        return True

    async def release(self, job_id: str, *, model: str | None = None) -> bool:
        del job_id, model
        self.release_calls += 1
        return True


def _lease_for_backend(backend: object, *, job_id: str = "job-1") -> RedisLease:
    return RedisLease(
        backend=backend,
        info=LeaseInfo(
            job_id=job_id,
            model="gpt-5-mini",
            estimated_tokens=1,
            priority=QueuePriority.STANDARD,
            waited_seconds=0.0,
        ),
    )


def _cleanup_warning_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [
        record
        for record in caplog.records
        if record.name == "essential_rate_limiter"
        and record.getMessage() == "lease release failed during cleanup"
    ]


@pytest.mark.asyncio
async def test_run_preserves_operation_error_and_aclose_surfaces_release_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING, logger="essential_rate_limiter")
    lease = _LeaseStub(release_exception=RuntimeError("release backend failed"))
    limiter = DistributedRateLimiter(_BackendStub(lease))

    async def operation() -> None:
        raise ValueError("provider boom")

    with pytest.raises(ValueError, match="provider boom"):
        await limiter.run(
            model="gpt-5-mini",
            limits=ModelLimits(rpm=60),
            estimated_tokens=1,
            operation=operation,
        )

    await asyncio.wait_for(lease.release_finished.wait(), timeout=1.0)

    records: list[logging.LogRecord] = []
    for _ in range(10):
        records = _cleanup_warning_records(caplog)
        if records:
            break
        await asyncio.sleep(0)
    assert len(records) == 1

    with pytest.raises(CleanupFailureError, match="lease cleanup failed"):
        await limiter.aclose()


@pytest.mark.asyncio
async def test_run_operation_error_does_not_wait_for_slow_release() -> None:
    lease = _LeaseStub(release_delay_seconds=0.2)
    limiter = DistributedRateLimiter(_BackendStub(lease))

    async def operation() -> None:
        raise ValueError("provider boom")

    started = time.perf_counter()
    with pytest.raises(ValueError, match="provider boom"):
        await limiter.run(
            model="gpt-5-mini",
            limits=ModelLimits(rpm=60),
            estimated_tokens=1,
            operation=operation,
        )
    elapsed_seconds = time.perf_counter() - started

    assert elapsed_seconds < 0.1
    await asyncio.wait_for(lease.release_finished.wait(), timeout=1.0)


@pytest.mark.asyncio
async def test_aclose_waits_for_background_cleanup_tasks() -> None:
    lease = _CleanupCompletionLeaseStub()
    limiter = DistributedRateLimiter(_BackendStub(lease))

    async def operation() -> None:
        raise ValueError("provider boom")

    with pytest.raises(ValueError, match="provider boom"):
        await limiter.run(
            model="gpt-5-mini",
            limits=ModelLimits(rpm=60),
            estimated_tokens=1,
            operation=operation,
        )

    await asyncio.wait_for(lease.cleanup_started.wait(), timeout=1.0)
    close_task = asyncio.create_task(limiter.aclose())
    await asyncio.sleep(0)

    assert close_task.done() is False

    lease.allow_cleanup_finish.set()
    await close_task

    assert lease.cleanup_finished.is_set()
    assert lease.cleanup_calls == [
        CompletionFeedback(
            status=CompletionStatus.ERROR,
            elapsed_seconds=0.0,
            error_classification=ErrorClassification.CALLER,
        )
    ]


@pytest.mark.asyncio
async def test_aclose_preserves_provider_error_classification_for_background_cleanup() -> None:
    lease = _CleanupCompletionLeaseStub()
    limiter = DistributedRateLimiter(_BackendStub(lease))

    async def operation() -> None:
        raise ConnectionError("provider boom")

    with pytest.raises(ConnectionError, match="provider boom"):
        await limiter.run(
            model="gpt-5-mini",
            limits=ModelLimits(rpm=60),
            estimated_tokens=1,
            operation=operation,
        )

    await asyncio.wait_for(lease.cleanup_started.wait(), timeout=1.0)
    lease.allow_cleanup_finish.set()
    await limiter.aclose()

    assert lease.cleanup_calls == [
        CompletionFeedback(
            status=CompletionStatus.ERROR,
            elapsed_seconds=0.0,
            error_classification=ErrorClassification.PROVIDER_TRANSIENT,
        )
    ]


@pytest.mark.asyncio
async def test_run_preserves_provider_retry_after_for_background_cleanup() -> None:
    lease = _CleanupCompletionLeaseStub()
    limiter = DistributedRateLimiter(_BackendStub(lease))

    class _ResponseStub:
        status_code = 429
        headers: ClassVar[dict[str, str]] = {"retry-after": "3.5"}

        def json(self) -> dict[str, object]:
            return {"error": {"message": "retry later"}}

    class _HTTPStatusErrorStub(Exception):
        def __init__(self) -> None:
            super().__init__("http 429")
            self.response = _ResponseStub()
            self.status_code = 429

    async def operation() -> None:
        raise _HTTPStatusErrorStub()

    with pytest.raises(_HTTPStatusErrorStub):
        await limiter.run(
            model="gpt-5-mini",
            limits=ModelLimits(rpm=60),
            estimated_tokens=1,
            operation=operation,
        )

    await asyncio.wait_for(lease.cleanup_started.wait(), timeout=1.0)
    lease.allow_cleanup_finish.set()
    await limiter.aclose()

    assert lease.cleanup_calls == [
        CompletionFeedback(
            status=CompletionStatus.RATE_LIMITED,
            elapsed_seconds=0.0,
            rate_limit_retry_after_seconds=3.5,
            error_classification=ErrorClassification.PROVIDER_OVERLOADED,
        )
    ]


@pytest.mark.asyncio
async def test_slot_operation_error_does_not_wait_for_slow_release() -> None:
    lease = _LeaseStub(release_delay_seconds=0.2)
    limiter = DistributedRateLimiter(_BackendStub(lease))
    started = time.perf_counter()

    with pytest.raises(ValueError, match="provider boom"):
        async with limiter.slot(
            model="gpt-5-mini",
            limits=ModelLimits(rpm=60),
            estimated_tokens=1,
        ):
            raise ValueError("provider boom")

    elapsed_seconds = time.perf_counter() - started

    assert elapsed_seconds < 0.1
    await asyncio.wait_for(lease.release_finished.wait(), timeout=1.0)


@pytest.mark.asyncio
async def test_run_success_propagates_release_failure() -> None:
    lease = _LeaseStub(release_exception=RuntimeError("release backend failed"))
    limiter = DistributedRateLimiter(_BackendStub(lease))

    async def operation() -> str:
        return "ok"

    with pytest.raises(RuntimeError, match="release backend failed"):
        await limiter.run(
            model="gpt-5-mini",
            limits=ModelLimits(rpm=60),
            estimated_tokens=1,
            operation=operation,
        )


@pytest.mark.asyncio
async def test_run_success_prefers_completion_feedback_when_available() -> None:
    lease = _CompletionLeaseStub()
    limiter = DistributedRateLimiter(_BackendStub(lease))

    async def operation() -> str:
        return "ok"

    assert (
        await limiter.run(
            model="gpt-5-mini",
            limits=ModelLimits(rpm=60),
            estimated_tokens=1,
            operation=operation,
        )
        == "ok"
    )
    assert lease.complete_calls == [None]
    assert lease.release_started.is_set() is False


@pytest.mark.asyncio
async def test_heartbeat_retries_after_transient_failure() -> None:
    backend = _RetryingHeartbeatBackendStub()
    lease = _lease_for_backend(backend)

    lease.start_heartbeat()
    for _ in range(20):
        if backend.heartbeat_calls >= 2:
            break
        await asyncio.sleep(0.02)

    assert backend.heartbeat_calls >= 2
    assert lease.lost is False
    assert lease._heartbeat_task is not None
    assert lease._heartbeat_task.done() is False

    await lease.release()
    assert backend.release_calls == 1


@pytest.mark.asyncio
async def test_release_can_be_retried_after_transient_failure() -> None:
    backend = _RetryingReleaseBackendStub()
    lease = _lease_for_backend(backend)

    with pytest.raises(RuntimeError, match="transient release failure"):
        await lease.release()

    assert await lease.release() is True
    assert backend.release_calls == 2


@pytest.mark.asyncio
async def test_release_does_not_mark_lease_lost_during_release_race() -> None:
    backend = _ReleaseRaceBackendStub()
    lease = _lease_for_backend(backend)

    lease.start_heartbeat()
    await asyncio.sleep(0.06)

    release_task = asyncio.create_task(lease.release())
    await asyncio.sleep(0.08)
    backend.allow_release_finish.set()

    assert await release_task is True
    await asyncio.sleep(0.02)

    assert lease.lost is False
    assert lease._released is True
    assert backend.release_calls == 1


@pytest.mark.asyncio
async def test_release_continues_in_background_after_caller_cancellation() -> None:
    backend = _CancellationSafeReleaseBackendStub()
    lease = _lease_for_backend(backend)

    lease.start_heartbeat()
    for _ in range(20):
        if backend.heartbeat_calls >= 2:
            break
        await asyncio.sleep(0.02)

    release_task = asyncio.create_task(lease.release())
    await asyncio.wait_for(backend.release_started.wait(), timeout=1.0)
    release_task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await release_task

    heartbeat_calls_after_cancel = backend.heartbeat_calls
    await asyncio.sleep(0.12)
    assert backend.heartbeat_calls == heartbeat_calls_after_cancel

    backend.allow_release_finish.set()
    for _ in range(20):
        if lease._released:
            break
        await asyncio.sleep(0.02)

    assert lease._released is True
    assert lease.lost is False
    assert lease._heartbeat_task is None
    assert backend.release_calls == 1


@pytest.mark.asyncio
async def test_cleanup_release_continues_in_background_after_caller_cancellation() -> None:
    backend = _CancellationSafeReleaseBackendStub()
    lease = _lease_for_backend(backend)

    lease.start_heartbeat()
    cleanup_task = asyncio.create_task(lease.cleanup_release())
    await asyncio.wait_for(backend.release_started.wait(), timeout=1.0)
    cleanup_task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await cleanup_task

    heartbeat_calls_after_cancel = backend.heartbeat_calls
    await asyncio.sleep(0.12)
    assert backend.heartbeat_calls == heartbeat_calls_after_cancel

    backend.allow_release_finish.set()
    for _ in range(20):
        if lease._released:
            break
        await asyncio.sleep(0.02)

    assert lease._released is True
    assert lease.lost is False
    assert lease._heartbeat_task is None
    assert backend.release_calls == 1


@pytest.mark.asyncio
async def test_cleanup_complete_continues_in_background_after_caller_cancellation() -> None:
    backend = _CancellationSafeCompleteBackendStub()
    lease = _lease_for_backend(backend)

    lease.start_heartbeat()
    cleanup_task = asyncio.create_task(lease.cleanup_complete())
    await asyncio.wait_for(backend.complete_started.wait(), timeout=1.0)
    cleanup_task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await cleanup_task

    heartbeat_calls_after_cancel = backend.heartbeat_calls
    await asyncio.sleep(0.12)
    assert backend.heartbeat_calls == heartbeat_calls_after_cancel

    backend.allow_complete_finish.set()
    for _ in range(20):
        if lease._released:
            break
        await asyncio.sleep(0.02)

    assert lease._released is True
    assert lease.lost is False
    assert lease._heartbeat_task is None
    assert backend.complete_calls == 1
    assert backend.release_calls == 0


@pytest.mark.asyncio
async def test_run_cleanup_release_retries_transient_release_failure() -> None:
    backend = _CleanupRetryBackendStub()
    limiter = DistributedRateLimiter(backend)

    async def operation() -> None:
        raise ValueError("provider boom")

    with pytest.raises(ValueError, match="provider boom"):
        await limiter.run(
            model="gpt-5-mini",
            limits=ModelLimits(rpm=60),
            estimated_tokens=1,
            operation=operation,
        )

    assert backend.lease is not None
    for _ in range(30):
        if backend.lease._released and backend.release_calls >= 2:
            break
        await asyncio.sleep(0.02)

    assert backend.release_calls >= 2
    assert backend.lease._released is True
    assert backend.lease.lost is False
    assert backend.lease._heartbeat_task is None


@pytest.mark.asyncio
async def test_run_success_cleanup_release_retries_transient_failure() -> None:
    backend = _CleanupRetryBackendStub()
    limiter = DistributedRateLimiter(backend)

    async def operation() -> str:
        return "ok"

    assert (
        await limiter.run(
            model="gpt-5-mini",
            limits=ModelLimits(rpm=60),
            estimated_tokens=1,
            operation=operation,
        )
        == "ok"
    )

    assert backend.lease is not None
    assert backend.release_calls >= 2
    assert backend.lease._released is True
    assert backend.lease.lost is False
    assert backend.lease._heartbeat_task is None


@pytest.mark.asyncio
async def test_run_cleanup_release_failure_stops_heartbeat() -> None:
    backend = _CleanupReleaseFailureBackendStub()
    limiter = DistributedRateLimiter(backend)

    async def operation() -> None:
        raise ValueError("provider boom")

    with pytest.raises(ValueError, match="provider boom"):
        await limiter.run(
            model="gpt-5-mini",
            limits=ModelLimits(rpm=60),
            estimated_tokens=1,
            operation=operation,
        )

    assert backend.lease is not None
    for _ in range(20):
        heartbeat_task = backend.lease._heartbeat_task
        if heartbeat_task is not None and heartbeat_task.done():
            break
        await asyncio.sleep(0.02)

    for _ in range(20):
        if backend.release_calls >= 1:
            break
        await asyncio.sleep(0.02)

    assert backend.release_calls >= 1
    assert backend.lease._heartbeat_task is None

    heartbeat_calls = backend.heartbeat_calls
    await asyncio.sleep(0.12)
    assert backend.heartbeat_calls == heartbeat_calls


@pytest.mark.asyncio
async def test_slot_success_cleanup_release_failure_stops_heartbeat() -> None:
    backend = _CleanupReleaseFailureBackendStub()
    limiter = DistributedRateLimiter(backend)

    with pytest.raises(RuntimeError, match="transient release failure"):
        async with limiter.slot(
            model="gpt-5-mini",
            limits=ModelLimits(rpm=60),
            estimated_tokens=1,
        ):
            pass

    assert backend.lease is not None
    assert backend.release_calls >= 1
    assert backend.lease._heartbeat_task is None

    heartbeat_calls = backend.heartbeat_calls
    await asyncio.sleep(0.12)
    assert backend.heartbeat_calls == heartbeat_calls


@pytest.mark.asyncio
async def test_release_raises_when_lease_is_lost() -> None:
    backend = _LostLeaseBackendStub()
    lease = _lease_for_backend(backend)

    lease.start_heartbeat()
    for _ in range(20):
        if lease.lost:
            break
        await asyncio.sleep(0.02)

    assert lease.lost is True
    with pytest.raises(LeaseLostError, match="was lost before release"):
        await lease.release()
    assert backend.release_calls == 0


@pytest.mark.asyncio
async def test_release_raises_when_heartbeat_failures_outlast_running_lease() -> None:
    backend = _ExpiredHeartbeatBackendStub()
    lease = _lease_for_backend(backend)

    lease.start_heartbeat()
    for _ in range(20):
        if lease.lost:
            break
        await asyncio.sleep(0.03)

    assert backend.heartbeat_calls >= 2
    assert lease.lost is True
    with pytest.raises(LeaseLostError, match="was lost before release"):
        await lease.release()
    assert backend.release_calls == 0


@pytest.mark.asyncio
async def test_poll_queue_estimates_yields_queue_length_and_eta_per_model() -> None:
    backend = _PollingBackendStub(
        estimates_by_model={
            "gpt-5-mini": [
                QueueEstimate(
                    eta_seconds=2.5,
                    queue_position=3,
                    priority_depth=1,
                    standard_depth=2,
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
        }
    )
    limiter = DistributedRateLimiter(backend)
    requests = [
        ModelQueueEstimateRequest(
            model="gpt-5-mini",
            limits=ModelLimits(rpm=600),
            estimated_tokens=900,
        ),
        ModelQueueEstimateRequest(
            model="gpt-5-nano",
            limits=ModelLimits(rpm=1_200),
            estimated_tokens=300,
        ),
    ]

    poller = limiter.poll_queue_estimates(requests, interval_seconds=0.01, max_polls=1)
    update = await anext(poller)

    assert update["gpt-5-mini"].queue_length == 3
    assert update["gpt-5-mini"].eta_seconds == pytest.approx(2.5)
    assert update["gpt-5-mini"].queue_position == 3
    assert update["gpt-5-nano"].queue_length == 0
    assert update["gpt-5-nano"].eta_seconds == pytest.approx(0.0)
    assert backend.estimate_calls == ["gpt-5-mini", "gpt-5-nano"]

    with pytest.raises(StopAsyncIteration):
        await anext(poller)


@pytest.mark.asyncio
async def test_poll_queue_estimates_repeats_until_max_polls() -> None:
    backend = _PollingBackendStub(
        estimates_by_model={
            "gpt-5-mini": [
                QueueEstimate(
                    eta_seconds=1.0,
                    queue_position=2,
                    priority_depth=0,
                    standard_depth=1,
                ),
                QueueEstimate(
                    eta_seconds=0.0,
                    queue_position=1,
                    priority_depth=0,
                    standard_depth=0,
                ),
            ]
        }
    )
    limiter = DistributedRateLimiter(backend)
    requests = [
        ModelQueueEstimateRequest(
            model="gpt-5-mini",
            limits=ModelLimits(rpm=600),
            estimated_tokens=900,
        )
    ]

    poller = limiter.poll_queue_estimates(requests, interval_seconds=0.01, max_polls=2)
    first_update = await anext(poller)
    second_update = await anext(poller)

    assert first_update["gpt-5-mini"].queue_length == 1
    assert first_update["gpt-5-mini"].eta_seconds == pytest.approx(1.0)
    assert second_update["gpt-5-mini"].queue_length == 0
    assert second_update["gpt-5-mini"].eta_seconds == pytest.approx(0.0)

    with pytest.raises(StopAsyncIteration):
        await anext(poller)


@pytest.mark.asyncio
async def test_poll_queue_estimates_validates_requests_and_options() -> None:
    backend = _PollingBackendStub(
        estimates_by_model={
            "gpt-5-mini": [
                QueueEstimate(
                    eta_seconds=0.0,
                    queue_position=1,
                    priority_depth=0,
                    standard_depth=0,
                )
            ]
        }
    )
    limiter = DistributedRateLimiter(backend)
    request = ModelQueueEstimateRequest(
        model="gpt-5-mini",
        limits=ModelLimits(rpm=600),
        estimated_tokens=900,
    )

    with pytest.raises(ValueError, match="requests must contain at least one model"):
        poller = limiter.poll_queue_estimates([], interval_seconds=1.0)
        await anext(poller)

    with pytest.raises(ValueError, match="interval_seconds must be > 0"):
        poller = limiter.poll_queue_estimates([request], interval_seconds=0.0)
        await anext(poller)

    with pytest.raises(ValueError, match="max_polls must be > 0"):
        poller = limiter.poll_queue_estimates([request], interval_seconds=1.0, max_polls=0)
        await anext(poller)

    with pytest.raises(ValueError, match="requests must contain unique model names"):
        poller = limiter.poll_queue_estimates([request, request], interval_seconds=1.0)
        await anext(poller)
