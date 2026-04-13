from __future__ import annotations

import asyncio

import pytest

from model_rate_semaphore import (
    AcquireTimeoutError,
    DailyRequestLimitExceededError,
    InMemoryCoordinator,
    JobNotFoundError,
    JobState,
    RateSemaphore,
    RateSemaphoreError,
)


class FakeClock:
    def __init__(self) -> None:
        self.current_us = 0

    def now_us(self) -> int:
        return self.current_us

    async def sleep(self, delay_seconds: float) -> None:
        self.current_us += int(delay_seconds * 1_000_000)
        await asyncio.sleep(0)


class ManualClock:
    def __init__(self) -> None:
        self.current_us = 0
        self._waiters: list[tuple[int, asyncio.Event]] = []

    def now_us(self) -> int:
        return self.current_us

    async def sleep(self, delay_seconds: float) -> None:
        target_us = self.current_us + int(delay_seconds * 1_000_000)
        event = asyncio.Event()
        self._waiters.append((target_us, event))
        await event.wait()

    def advance(self, seconds: float) -> None:
        self.current_us += int(seconds * 1_000_000)
        ready_waiters = [
            (target_us, event)
            for target_us, event in self._waiters
            if target_us <= self.current_us
        ]
        self._waiters = [
            (target_us, event)
            for target_us, event in self._waiters
            if target_us > self.current_us
        ]
        for _, event in ready_waiters:
            event.set()


class FakeWallClock:
    def __init__(self, epoch_seconds: int = 0) -> None:
        self.current_epoch_seconds = epoch_seconds

    def now_epoch_seconds(self) -> int:
        return self.current_epoch_seconds


@pytest.mark.asyncio
async def test_request_rate_is_smoothed_without_bursts() -> None:
    coordinator = InMemoryCoordinator(clock=FakeClock())

    first = await coordinator.acquire(
        model_family="gpt-5",
        model_limits={"RPM": 60, "TPM": 1_000_000},
        estimated_tokens=1,
    )
    second = await coordinator.acquire(
        model_family="gpt-5",
        model_limits={"RPM": 60, "TPM": 1_000_000},
        estimated_tokens=1,
    )
    third = await coordinator.acquire(
        model_family="gpt-5",
        model_limits={"RPM": 60, "TPM": 1_000_000},
        estimated_tokens=1,
    )

    assert first.waited_seconds == pytest.approx(0.0)
    assert second.waited_seconds == pytest.approx(1.0)
    assert third.waited_seconds == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_token_rate_can_dominate_request_rate() -> None:
    coordinator = InMemoryCoordinator(clock=FakeClock())

    first = await coordinator.acquire(
        model_family="gpt-5",
        model_limits={"RPM": 10_000, "TPM": 6_000},
        estimated_tokens=3_000,
    )
    second = await coordinator.acquire(
        model_family="gpt-5",
        model_limits={"RPM": 10_000, "TPM": 6_000},
        estimated_tokens=3_000,
    )

    assert first.waited_seconds == pytest.approx(0.0)
    assert second.waited_seconds == pytest.approx(30.0)


@pytest.mark.asyncio
async def test_none_rpm_disables_request_shaping_but_keeps_tpm() -> None:
    coordinator = InMemoryCoordinator(clock=FakeClock())

    first = await coordinator.acquire(
        model_family="gpt-5",
        model_limits={"RPM": None, "TPM": 6_000},
        estimated_tokens=100,
    )
    second = await coordinator.acquire(
        model_family="gpt-5",
        model_limits={"RPM": None, "TPM": 6_000},
        estimated_tokens=100,
    )

    assert first.waited_seconds == pytest.approx(0.0)
    assert second.waited_seconds == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_none_tpm_disables_token_shaping_but_keeps_rpm() -> None:
    coordinator = InMemoryCoordinator(clock=FakeClock())

    first = await coordinator.acquire(
        model_family="gpt-5",
        model_limits={"RPM": 60, "TPM": None},
        estimated_tokens=3_000,
    )
    second = await coordinator.acquire(
        model_family="gpt-5",
        model_limits={"RPM": 60, "TPM": None},
        estimated_tokens=3_000,
    )

    assert first.waited_seconds == pytest.approx(0.0)
    assert second.waited_seconds == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_all_none_rate_fields_admit_immediately() -> None:
    coordinator = InMemoryCoordinator(clock=FakeClock())

    first = await coordinator.acquire(
        model_family="gpt-5",
        model_limits={"RPM": None, "TPM": None, "RPD": None},
        estimated_tokens=1,
    )
    second = await coordinator.acquire(
        model_family="gpt-5",
        model_limits={"RPM": None, "TPM": None, "RPD": None},
        estimated_tokens=1,
    )

    assert first.waited_seconds == pytest.approx(0.0)
    assert second.waited_seconds == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_burst_window_allows_controlled_credit() -> None:
    coordinator = InMemoryCoordinator(clock=FakeClock())

    first = await coordinator.acquire(
        model_family="gpt-5",
        model_limits={"RPM": 60, "TPM": 1_000_000, "burst_seconds": 1.0},
        estimated_tokens=1,
    )
    second = await coordinator.acquire(
        model_family="gpt-5",
        model_limits={"RPM": 60, "TPM": 1_000_000, "burst_seconds": 1.0},
        estimated_tokens=1,
    )
    third = await coordinator.acquire(
        model_family="gpt-5",
        model_limits={"RPM": 60, "TPM": 1_000_000, "burst_seconds": 1.0},
        estimated_tokens=1,
    )

    assert first.waited_seconds == pytest.approx(0.0)
    assert second.waited_seconds == pytest.approx(0.0)
    assert third.waited_seconds == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_timeout_is_enforced() -> None:
    coordinator = InMemoryCoordinator(clock=FakeClock())
    await coordinator.acquire(
        model_family="gpt-5",
        model_limits={"RPM": 60, "TPM": 1_000_000},
        estimated_tokens=1,
        job_id="first",
    )

    with pytest.raises(AcquireTimeoutError):
        await coordinator.acquire(
            model_family="gpt-5",
            model_limits={"RPM": 60, "TPM": 1_000_000},
            estimated_tokens=1,
            job_id="timed-out",
            timeout=0.5,
        )

    status = await coordinator.get_job_status("timed-out")
    assert status.state is JobState.FAILED
    assert status.failure_message is not None


@pytest.mark.asyncio
async def test_model_name_is_required_when_rpd_is_configured() -> None:
    limiter = RateSemaphore.memory(clock=FakeClock())

    with pytest.raises(ValueError, match="model_name"):
        await limiter.wait(
            model_family="google:gemini",
            model_limits={"RPM": 60, "TPM": 1_000_000, "RPD": 1},
            estimated_tokens=1,
        )


@pytest.mark.asyncio
async def test_none_rpd_does_not_require_model_name() -> None:
    limiter = RateSemaphore.memory(clock=FakeClock())

    permit = await limiter.wait(
        model_family="google:gemini",
        model_limits={"RPM": None, "TPM": None, "RPD": None},
        estimated_tokens=1,
        job_id="no-rpd-model-name-needed",
    )

    assert permit.model_name is None
    await limiter.release(permit.job_id, actual_tokens=1)


@pytest.mark.asyncio
async def test_rpd_is_scoped_per_model_and_resets_next_day_in_memory() -> None:
    wall_clock = FakeWallClock(epoch_seconds=0)
    limiter = RateSemaphore.memory(clock=FakeClock(), wall_clock=wall_clock)
    limits = {"RPM": 10_000, "TPM": 1_000_000, "RPD": 1}

    first = await limiter.wait(
        model_family="google:gemini",
        model_name="gemini-2.5-pro",
        model_limits=limits,
        estimated_tokens=1,
        job_id="rpd-first",
    )
    assert first.model_name == "gemini-2.5-pro"
    await limiter.release(first.job_id, actual_tokens=1)

    first_status = await limiter.get_job_status(first.job_id)
    assert first_status.model_name == "gemini-2.5-pro"

    other_model = await limiter.wait(
        model_family="google:gemini",
        model_name="gemini-2.5-flash",
        model_limits=limits,
        estimated_tokens=1,
        job_id="rpd-other-model",
    )
    await limiter.release(other_model.job_id, actual_tokens=1)

    with pytest.raises(DailyRequestLimitExceededError) as exc_info:
        await limiter.wait(
            model_family="google:gemini",
            model_name="gemini-2.5-pro",
            model_limits=limits,
            estimated_tokens=1,
            job_id="rpd-exhausted",
        )

    assert exc_info.value.model_name == "gemini-2.5-pro"
    assert exc_info.value.limit == 1
    assert exc_info.value.retry_after_seconds == pytest.approx(86_400.0)

    exhausted_status = await limiter.get_job_status("rpd-exhausted")
    assert exhausted_status.state is JobState.FAILED
    assert exhausted_status.model_name == "gemini-2.5-pro"

    wall_clock.current_epoch_seconds += 86_400

    next_day = await limiter.wait(
        model_family="google:gemini",
        model_name="gemini-2.5-pro",
        model_limits=limits,
        estimated_tokens=1,
        job_id="rpd-next-day",
    )
    await limiter.release(next_day.job_id, actual_tokens=1)


@pytest.mark.asyncio
async def test_daily_limit_failure_unblocks_other_models_in_same_family() -> None:
    wall_clock = FakeWallClock(epoch_seconds=0)
    limiter = RateSemaphore.memory(clock=FakeClock(), wall_clock=wall_clock)
    limits = {"RPM": 10_000, "TPM": 1_000_000, "RPD": 1}

    exhausted = await limiter.wait(
        model_family="google:gemini",
        model_name="gemini-exhausted",
        model_limits=limits,
        estimated_tokens=1,
        job_id="rpd-used-up",
    )
    await limiter.release(exhausted.job_id, actual_tokens=1)

    with pytest.raises(DailyRequestLimitExceededError):
        await limiter.wait(
            model_family="google:gemini",
            model_name="gemini-exhausted",
            model_limits=limits,
            estimated_tokens=1,
            job_id="rpd-exhausted",
        )

    failed_status = await limiter.get_job_status("rpd-exhausted")
    assert failed_status.state is JobState.FAILED

    available = await limiter.wait(
        model_family="google:gemini",
        model_name="gemini-available",
        model_limits=limits,
        estimated_tokens=1,
        job_id="rpd-available",
    )
    assert available.model_name == "gemini-available"
    await limiter.release(available.job_id, actual_tokens=1)


@pytest.mark.asyncio
async def test_in_memory_rejects_mismatched_limits_for_active_family() -> None:
    limiter = RateSemaphore.memory(clock=FakeClock())

    permit = await limiter.wait(
        model_family="gpt-5",
        model_limits={"RPM": 60, "TPM": 1_000_000},
        estimated_tokens=1,
        job_id="stable-config",
    )

    with pytest.raises(RateSemaphoreError):
        await limiter.wait(
            model_family="gpt-5",
            model_limits={"RPM": 120, "TPM": 1_000_000},
            estimated_tokens=1,
            job_id="bad-config",
        )

    await limiter.release(permit.job_id, actual_tokens=1)


@pytest.mark.asyncio
async def test_idle_state_is_cleaned_up() -> None:
    clock = FakeClock()
    coordinator = InMemoryCoordinator(clock=clock, cleanup_interval_seconds=0.1)
    first = await coordinator.acquire(
        model_family="gpt-5",
        model_limits={"RPM": 60, "TPM": 1_000_000, "idle_ttl_seconds": 1.0},
        estimated_tokens=1,
    )
    await coordinator.complete_job(first.job_id)
    assert coordinator.snapshot().families == ("gpt-5",)

    clock.current_us += 3_000_000
    await coordinator.acquire(
        model_family="gpt-4.1",
        model_limits={"RPM": 60, "TPM": 1_000_000, "idle_ttl_seconds": 1.0},
        estimated_tokens=1,
    )
    assert coordinator.snapshot().families == ("gpt-4.1",)


@pytest.mark.asyncio
async def test_rate_semaphore_context_manager() -> None:
    limiter = RateSemaphore.memory(clock=FakeClock())
    async with limiter.acquire(
        model_family="gpt-5",
        model_limits={"RPM": 60, "TPM": 1_000_000},
        estimated_tokens=10,
        job_id="job-1",
    ) as permit:
        assert permit.job_id == "job-1"
        assert permit.model_family == "gpt-5"
        assert permit.estimated_tokens == 10
        status = await limiter.get_job_status("job-1")
        assert status.state is JobState.RUNNING

    status = await limiter.get_job_status("job-1")
    assert status.state is JobState.COMPLETED


@pytest.mark.asyncio
async def test_rate_semaphore_context_manager_can_settle_actual_tokens() -> None:
    limiter = RateSemaphore.memory(clock=FakeClock())

    async with limiter.acquire(
        model_family="gpt-5",
        model_limits={"RPM": 60, "TPM": 1_000_000},
        estimated_tokens=10,
        job_id="job-2",
    ) as permit:
        status = await permit.complete(actual_tokens=12)
        assert status.state is JobState.COMPLETED
        assert status.actual_tokens == 12

    status = await limiter.get_job_status("job-2")
    assert status.state is JobState.COMPLETED
    assert status.actual_tokens == 12


@pytest.mark.asyncio
async def test_rate_semaphore_context_manager_can_report_rate_limit_feedback() -> None:
    limiter = RateSemaphore.memory(clock=FakeClock())
    limits = {"RPM": 10_000, "TPM": 1_000_000}

    async with limiter.acquire(
        model_family="gpt-5",
        model_limits=limits,
        estimated_tokens=1,
        job_id="ctx-429",
    ) as permit:
        status = await permit.fail(
            "429",
            actual_tokens=1,
            rate_limited=True,
            retry_after_seconds=5.0,
        )
        assert status.state is JobState.FAILED
        assert status.failure_message == "429"

    second = await limiter.wait(
        model_family="gpt-5",
        model_limits=limits,
        estimated_tokens=1,
        job_id="after-ctx-429",
    )

    assert second.waited_seconds == pytest.approx(5.0)
    await limiter.release(second.job_id, actual_tokens=1)


@pytest.mark.asyncio
async def test_fifo_queue_preserves_family_order() -> None:
    clock = ManualClock()
    limiter = RateSemaphore.memory(clock=clock)
    release = asyncio.Event()
    entered_events = {
        "job-1": asyncio.Event(),
        "job-2": asyncio.Event(),
        "job-3": asyncio.Event(),
    }
    entered_order: list[str] = []

    async def worker(job_id: str) -> None:
        async with limiter.acquire(
            model_family="gpt-5",
            model_limits={"RPM": 60, "TPM": 1_000_000},
            estimated_tokens=1,
            job_id=job_id,
        ) as permit:
            entered_order.append(permit.job_id)
            entered_events[job_id].set()
            await release.wait()

    first = asyncio.create_task(worker("job-1"))
    await entered_events["job-1"].wait()

    second = asyncio.create_task(worker("job-2"))
    third = asyncio.create_task(worker("job-3"))
    await asyncio.sleep(0)

    second_status = await limiter.get_job_status("job-2")
    third_status = await limiter.get_job_status("job-3")
    assert second_status.state is JobState.QUEUED
    assert second_status.queue_position == 1
    assert third_status.state is JobState.QUEUED
    assert third_status.queue_position == 2

    clock.advance(1.0)
    await asyncio.sleep(0)
    await entered_events["job-2"].wait()

    second_status = await limiter.get_job_status("job-2")
    third_status = await limiter.get_job_status("job-3")
    assert second_status.state is JobState.RUNNING
    assert third_status.state is JobState.QUEUED
    assert third_status.queue_position == 1

    clock.advance(1.0)
    await asyncio.sleep(0)
    await entered_events["job-3"].wait()

    assert entered_order == ["job-1", "job-2", "job-3"]

    release.set()
    await asyncio.gather(first, second, third)


@pytest.mark.asyncio
async def test_different_families_do_not_share_a_queue() -> None:
    clock = ManualClock()
    limiter = RateSemaphore.memory(clock=clock)
    release = asyncio.Event()
    waits: dict[str, float] = {}

    async def worker(job_id: str, family: str) -> None:
        async with limiter.acquire(
            model_family=family,
            model_limits={"RPM": 60, "TPM": 1_000_000},
            estimated_tokens=1,
            job_id=job_id,
        ) as permit:
            waits[job_id] = permit.waited_seconds
            await release.wait()

    first = asyncio.create_task(worker("family-a", "gpt-5"))
    second = asyncio.create_task(worker("family-b", "gpt-4.1"))
    await asyncio.sleep(0)

    status_a = await limiter.get_job_status("family-a")
    status_b = await limiter.get_job_status("family-b")
    assert status_a.state is JobState.RUNNING
    assert status_b.state is JobState.RUNNING
    assert waits["family-a"] == pytest.approx(0.0)
    assert waits["family-b"] == pytest.approx(0.0)

    release.set()
    await asyncio.gather(first, second)


@pytest.mark.asyncio
async def test_utilization_fraction_adds_headroom() -> None:
    coordinator = InMemoryCoordinator(clock=FakeClock())

    first = await coordinator.acquire(
        model_family="gpt-5",
        model_limits={"RPM": 60, "TPM": 1_000_000, "utilization_fraction": 0.5},
        estimated_tokens=1,
    )
    second = await coordinator.acquire(
        model_family="gpt-5",
        model_limits={"RPM": 60, "TPM": 1_000_000, "utilization_fraction": 0.5},
        estimated_tokens=1,
    )

    assert first.waited_seconds == pytest.approx(0.0)
    assert second.waited_seconds == pytest.approx(2.0)


@pytest.mark.asyncio
async def test_finished_job_status_expires() -> None:
    clock = FakeClock()
    limiter = RateSemaphore.memory(
        clock=clock,
        cleanup_interval_seconds=0.1,
        finished_job_ttl_seconds=0.2,
    )

    async with limiter.acquire(
        model_family="gpt-5",
        model_limits={"RPM": 60, "TPM": 1_000_000},
        estimated_tokens=1,
        job_id="expiring-job",
    ):
        pass

    status = await limiter.get_job_status("expiring-job")
    assert status.state is JobState.COMPLETED

    clock.current_us += 400_000
    permit = await limiter.wait(
        model_family="gpt-4.1",
        model_limits={"RPM": 60, "TPM": 1_000_000},
        estimated_tokens=1,
    )
    await limiter.release(permit.job_id)

    with pytest.raises(JobNotFoundError):
        await limiter.get_job_status("expiring-job")


@pytest.mark.asyncio
async def test_running_job_expiry_releases_in_memory_capacity() -> None:
    clock = FakeClock()
    limiter = RateSemaphore.memory(
        clock=clock,
        cleanup_interval_seconds=0.05,
        active_job_ttl_seconds=0.2,
    )
    limits = {"RPM": 10_000, "TPM": 1_000_000, "max_concurrency": 1}

    first = await limiter.wait(
        model_family="gpt-5",
        model_limits=limits,
        estimated_tokens=1,
        job_id="stale-running-job",
    )

    clock.current_us += 250_000

    second = await limiter.wait(
        model_family="gpt-5",
        model_limits=limits,
        estimated_tokens=1,
        job_id="after-stale-running-job",
    )

    first_status = await limiter.get_job_status(first.job_id)
    assert first_status.state is JobState.FAILED
    assert first_status.failure_message == "job expired before release"

    await limiter.release(second.job_id, actual_tokens=1)


@pytest.mark.asyncio
async def test_release_can_complete_after_active_ttl_if_job_was_not_reaped() -> None:
    clock = FakeClock()
    limiter = RateSemaphore.memory(
        clock=clock,
        cleanup_interval_seconds=10.0,
        active_job_ttl_seconds=0.2,
    )

    permit = await limiter.wait(
        model_family="gpt-5",
        model_limits={"RPM": 10_000, "TPM": 1_000_000},
        estimated_tokens=1,
        job_id="slow-but-live-job",
    )

    clock.current_us += 300_000

    status = await limiter.release(permit.job_id, actual_tokens=1)
    assert status.state is JobState.COMPLETED


@pytest.mark.asyncio
async def test_release_updates_actual_token_debt() -> None:
    limiter = RateSemaphore.memory(clock=FakeClock())

    first = await limiter.wait(
        model_family="gpt-5",
        model_limits={"RPM": 10_000, "TPM": 6_000},
        estimated_tokens=100,
        job_id="settle-up",
    )
    status = await limiter.release(first.job_id, actual_tokens=200)
    assert status.actual_tokens == 200

    second = await limiter.wait(
        model_family="gpt-5",
        model_limits={"RPM": 10_000, "TPM": 6_000},
        estimated_tokens=100,
        job_id="after-settle-up",
    )

    assert second.waited_seconds == pytest.approx(2.0)
    await limiter.release(second.job_id, actual_tokens=100)


@pytest.mark.asyncio
async def test_release_can_credit_unused_tokens() -> None:
    limiter = RateSemaphore.memory(clock=FakeClock())

    first = await limiter.wait(
        model_family="gpt-5",
        model_limits={"RPM": 10_000, "TPM": 6_000},
        estimated_tokens=200,
        job_id="settle-down",
    )
    await limiter.release(first.job_id, actual_tokens=100)

    second = await limiter.wait(
        model_family="gpt-5",
        model_limits={"RPM": 10_000, "TPM": 6_000},
        estimated_tokens=100,
        job_id="after-settle-down",
    )

    assert second.waited_seconds == pytest.approx(1.0)
    await limiter.release(second.job_id, actual_tokens=100)


@pytest.mark.asyncio
async def test_max_concurrency_caps_family_in_memory() -> None:
    clock = ManualClock()
    limiter = RateSemaphore.memory(clock=clock)

    first = await limiter.wait(
        model_family="gpt-5",
        model_limits={"RPM": 10_000, "TPM": 1_000_000, "max_concurrency": 1},
        estimated_tokens=1,
        job_id="concurrency-1",
    )

    second_task = asyncio.create_task(
        limiter.wait(
            model_family="gpt-5",
            model_limits={"RPM": 10_000, "TPM": 1_000_000, "max_concurrency": 1},
            estimated_tokens=1,
            job_id="concurrency-2",
        )
    )
    await asyncio.sleep(0)

    queued_status = await limiter.get_job_status("concurrency-2")
    assert queued_status.state is JobState.QUEUED
    assert queued_status.queue_position == 1

    await limiter.release(first.job_id, actual_tokens=1)
    clock.advance(0.05)
    await asyncio.sleep(0)

    second = await asyncio.wait_for(second_task, timeout=1.0)
    assert second.waited_seconds == pytest.approx(0.05)
    await limiter.release(second.job_id, actual_tokens=1)


@pytest.mark.asyncio
async def test_rate_limited_release_slows_only_that_family() -> None:
    limiter = RateSemaphore.memory(clock=FakeClock())
    limits = {
        "RPM": 60,
        "TPM": 1_000_000,
        "adaptive_limit_range_fraction": 0.2,
        "adaptive_adjustment_step_fraction": 0.1,
    }

    first = await limiter.wait(
        model_family="gpt-5",
        model_limits=limits,
        estimated_tokens=1,
        job_id="429-job",
    )
    status = await limiter.release(
        first.job_id,
        actual_tokens=1,
        rate_limited=True,
        failure_message="429",
    )

    assert status.state is JobState.FAILED
    assert status.adaptive_multiplier == pytest.approx(0.9)

    second = await limiter.wait(
        model_family="gpt-5",
        model_limits=limits,
        estimated_tokens=1,
        job_id="after-429",
    )
    other_family = await limiter.wait(
        model_family="gpt-4.1",
        model_limits=limits,
        estimated_tokens=1,
        job_id="other-family",
    )

    assert second.waited_seconds == pytest.approx(2.0)
    assert other_family.waited_seconds == pytest.approx(0.0)
    await limiter.release(second.job_id, actual_tokens=1)
    await limiter.release(other_family.job_id, actual_tokens=1)


@pytest.mark.asyncio
async def test_rate_limited_release_honors_retry_after_seconds() -> None:
    limiter = RateSemaphore.memory(clock=FakeClock())
    limits = {"RPM": 10_000, "TPM": 1_000_000}

    first = await limiter.wait(
        model_family="gpt-5",
        model_limits=limits,
        estimated_tokens=1,
        job_id="retry-after-base",
    )
    await limiter.release(
        first.job_id,
        actual_tokens=1,
        rate_limited=True,
        retry_after_seconds=5.0,
    )

    second = await limiter.wait(
        model_family="gpt-5",
        model_limits=limits,
        estimated_tokens=1,
        job_id="retry-after-next",
    )

    assert second.waited_seconds == pytest.approx(5.0)
    await limiter.release(second.job_id, actual_tokens=1)


@pytest.mark.asyncio
async def test_rate_limited_release_with_burst_enforces_cooldown() -> None:
    limiter = RateSemaphore.memory(clock=FakeClock())
    limits = {
        "RPM": 60,
        "TPM": 1_000_000,
        "burst_seconds": 1.0,
        "adaptive_limit_range_fraction": 0.2,
        "adaptive_adjustment_step_fraction": 0.1,
    }

    first = await limiter.wait(
        model_family="gpt-5",
        model_limits=limits,
        estimated_tokens=1,
        job_id="burst-429-job",
    )
    status = await limiter.release(
        first.job_id,
        actual_tokens=1,
        rate_limited=True,
    )

    assert status.state is JobState.FAILED
    assert status.failure_message == "rate limited"

    second = await limiter.wait(
        model_family="gpt-5",
        model_limits=limits,
        estimated_tokens=1,
        job_id="after-burst-429",
    )

    assert second.waited_seconds == pytest.approx(1.0)
    await limiter.release(second.job_id, actual_tokens=1)


@pytest.mark.asyncio
async def test_queued_job_failure_unblocks_waiter() -> None:
    clock = ManualClock()
    limiter = RateSemaphore.memory(clock=clock)

    running = await limiter.wait(
        model_family="gpt-5",
        model_limits={"RPM": 60, "TPM": 1_000_000},
        estimated_tokens=1,
        job_id="running-job",
    )

    queued_task = asyncio.create_task(
        limiter.wait(
            model_family="gpt-5",
            model_limits={"RPM": 60, "TPM": 1_000_000},
            estimated_tokens=1,
            job_id="queued-job",
        )
    )
    await asyncio.sleep(0)

    queued_status = await limiter.get_job_status("queued-job")
    assert queued_status.state is JobState.QUEUED

    failed_status = await limiter.release("queued-job", rate_limited=True)
    assert failed_status.state is JobState.FAILED
    assert failed_status.failure_message == "rate limited"
    assert failed_status.actual_tokens == 1

    clock.advance(1.0)
    await asyncio.sleep(0)

    with pytest.raises(RateSemaphoreError):
        await asyncio.wait_for(queued_task, timeout=1.0)

    await limiter.release(running.job_id, actual_tokens=1)


@pytest.mark.asyncio
async def test_cancelled_waiter_is_removed_from_in_memory_queue() -> None:
    clock = ManualClock()
    limiter = RateSemaphore.memory(clock=clock)

    running = await limiter.wait(
        model_family="gpt-5",
        model_limits={"RPM": 60, "TPM": 1_000_000},
        estimated_tokens=1,
        job_id="running-job",
    )

    queued_task = asyncio.create_task(
        limiter.wait(
            model_family="gpt-5",
            model_limits={"RPM": 60, "TPM": 1_000_000},
            estimated_tokens=1,
            job_id="cancelled-job",
        )
    )
    await asyncio.sleep(0)

    queued_status = await limiter.get_job_status("cancelled-job")
    assert queued_status.state is JobState.QUEUED
    assert queued_status.queue_position == 1

    queued_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await queued_task

    cancelled_status = await limiter.get_job_status("cancelled-job")
    assert cancelled_status.state is JobState.FAILED
    assert cancelled_status.failure_message == "acquire cancelled"

    next_task = asyncio.create_task(
        limiter.wait(
            model_family="gpt-5",
            model_limits={"RPM": 60, "TPM": 1_000_000},
            estimated_tokens=1,
            job_id="next-job",
        )
    )
    await asyncio.sleep(0)

    next_status = await limiter.get_job_status("next-job")
    assert next_status.state is JobState.QUEUED
    assert next_status.queue_position == 1

    await limiter.release(running.job_id, actual_tokens=1)
    clock.advance(1.0)
    await asyncio.sleep(0)

    next_permit = await asyncio.wait_for(next_task, timeout=1.0)
    assert next_permit.waited_seconds == pytest.approx(1.0)
    await limiter.release(next_permit.job_id, actual_tokens=1)


@pytest.mark.asyncio
async def test_context_manager_cancellation_releases_running_slot() -> None:
    limiter = RateSemaphore.memory(clock=FakeClock())
    entered = asyncio.Event()

    async def worker() -> None:
        async with limiter.acquire(
            model_family="gpt-5",
            model_limits={"RPM": 10_000, "TPM": 1_000_000, "max_concurrency": 1},
            estimated_tokens=1,
            job_id="cancelled-running-job",
        ):
            entered.set()
            await asyncio.Event().wait()

    task = asyncio.create_task(worker())
    await entered.wait()

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    cancelled_status = await limiter.get_job_status("cancelled-running-job")
    assert cancelled_status.state is JobState.FAILED
    assert cancelled_status.failure_message == "CancelledError"

    next_permit = await limiter.wait(
        model_family="gpt-5",
        model_limits={"RPM": 10_000, "TPM": 1_000_000, "max_concurrency": 1},
        estimated_tokens=1,
        job_id="after-cancelled-running-job",
    )
    await limiter.release(next_permit.job_id, actual_tokens=1)


@pytest.mark.asyncio
async def test_slow_jobs_reduce_family_multiplier() -> None:
    clock = ManualClock()
    limiter = RateSemaphore.memory(clock=clock)
    limits = {
        "RPM": 10_000,
        "TPM": 1_000_000,
        "adaptive_limit_range_fraction": 0.2,
        "adaptive_adjustment_step_fraction": 0.1,
        "slow_job_ratio_threshold": 0.8,
        "slow_job_penalty_count": 2,
        "recovery_job_count": 2,
    }

    baseline = await limiter.wait(
        model_family="gpt-5",
        model_limits=limits,
        estimated_tokens=100,
        job_id="baseline",
    )
    clock.advance(2.0)
    await limiter.release(baseline.job_id, actual_tokens=100)

    slow_one = await limiter.wait(
        model_family="gpt-5",
        model_limits=limits,
        estimated_tokens=100,
        job_id="slow-one",
    )
    clock.advance(10.0)
    await limiter.release(slow_one.job_id, actual_tokens=100)

    slow_two = await limiter.wait(
        model_family="gpt-5",
        model_limits=limits,
        estimated_tokens=100,
        job_id="slow-two",
    )
    clock.advance(10.0)
    status = await limiter.release(slow_two.job_id, actual_tokens=100)

    assert status.adaptive_multiplier == pytest.approx(0.9)


@pytest.mark.asyncio
async def test_statistics_snapshot_tracks_wait_run_and_outcomes() -> None:
    clock = FakeClock()
    limiter = RateSemaphore.memory(clock=clock)

    first = await limiter.wait(
        model_family="gpt-5",
        model_limits={"RPM": 60, "TPM": 1_000_000},
        estimated_tokens=1,
        job_id="stats-1",
    )
    second = await limiter.wait(
        model_family="gpt-5",
        model_limits={"RPM": 60, "TPM": 1_000_000},
        estimated_tokens=1,
        job_id="stats-2",
    )

    clock.current_us = 3_000_000
    await limiter.release(first.job_id, actual_tokens=1)
    clock.current_us = 5_000_000
    await limiter.release(
        second.job_id,
        actual_tokens=1,
        rate_limited=True,
        failure_message="simulated 429",
    )

    stats = await limiter.get_statistics()

    assert stats.submitted_jobs == 2
    assert stats.started_jobs == 2
    assert stats.finished_running_jobs == 2
    assert stats.completed_jobs == 1
    assert stats.failed_jobs == 1
    assert stats.rate_limited_jobs == 1
    assert stats.total_wait_seconds == pytest.approx(1.0)
    assert stats.average_wait_seconds == pytest.approx(0.5)
    assert stats.total_running_seconds == pytest.approx(7.0)
    assert stats.average_running_seconds == pytest.approx(3.5)

    family = stats.families[0]
    assert family.model_family == "gpt-5"
    assert family.completed_jobs == 1
    assert family.failed_jobs == 1


@pytest.mark.asyncio
async def test_recovery_never_exceeds_provider_limit() -> None:
    limiter = RateSemaphore.memory(clock=FakeClock())
    limits = {
        "RPM": 60,
        "TPM": 1_000_000,
        "adaptive_limit_range_fraction": 0.2,
        "adaptive_adjustment_step_fraction": 0.1,
        "recovery_job_count": 1,
    }

    throttled = await limiter.wait(
        model_family="gpt-5",
        model_limits=limits,
        estimated_tokens=1,
        job_id="recover-base",
    )
    await limiter.release(
        throttled.job_id,
        actual_tokens=1,
        rate_limited=True,
        failure_message="429",
    )

    recovering_one = await limiter.wait(
        model_family="gpt-5",
        model_limits=limits,
        estimated_tokens=1,
        job_id="recover-one",
    )
    status_one = await limiter.release(recovering_one.job_id, actual_tokens=1)
    assert status_one.adaptive_multiplier == pytest.approx(1.0)

    recovering_two = await limiter.wait(
        model_family="gpt-5",
        model_limits=limits,
        estimated_tokens=1,
        job_id="recover-two",
    )
    status_two = await limiter.release(recovering_two.job_id, actual_tokens=1)
    assert status_two.adaptive_multiplier == pytest.approx(1.0)
