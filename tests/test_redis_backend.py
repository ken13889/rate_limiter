from __future__ import annotations

import asyncio
import os
import uuid

import pytest

from model_rate_semaphore import (
    DailyRequestLimitExceededError,
    DuplicateJobError,
    JobState,
    RateSemaphore,
    RateSemaphoreError,
)
from model_rate_semaphore.redis_backend import _compute_queued_sleep_us

REDIS_URL = os.getenv("TEST_REDIS_URL", "redis://localhost:6379/15")
redis_asyncio = pytest.importorskip("redis.asyncio")


def test_position_aware_queue_polling_caps_deep_waiters() -> None:
    assert _compute_queued_sleep_us(
        retry_after_us=50_000,
        queue_position=1,
        min_poll_us=50_000,
        max_poll_us=1_000_000,
    ) == 50_000
    assert _compute_queued_sleep_us(
        retry_after_us=50_000,
        queue_position=2,
        min_poll_us=50_000,
        max_poll_us=1_000_000,
    ) == 100_000
    assert _compute_queued_sleep_us(
        retry_after_us=50_000,
        queue_position=10,
        min_poll_us=50_000,
        max_poll_us=1_000_000,
    ) == 500_000
    assert _compute_queued_sleep_us(
        retry_after_us=50_000,
        queue_position=200,
        min_poll_us=50_000,
        max_poll_us=1_000_000,
    ) == 1_000_000


async def _delete_namespace(client: object, namespace: str) -> None:
    cursor = 0
    pattern = f"{namespace}:*"
    while True:
        cursor, keys = await client.scan(cursor=cursor, match=pattern, count=100)
        if keys:
            await client.delete(*keys)
        if cursor == 0:
            return


@pytest.fixture
async def redis_limiters() -> tuple[RateSemaphore, RateSemaphore, str, object]:
    client = redis_asyncio.from_url(REDIS_URL, decode_responses=True)
    try:
        await client.ping()
    except Exception as exc:  # pragma: no cover - depends on local Redis availability
        await client.aclose()
        pytest.skip(f"Redis not available at {REDIS_URL}: {exc}")

    namespace = f"mrs-test-{uuid.uuid4().hex}"
    limiter_one = RateSemaphore.redis_from_url(REDIS_URL, namespace=namespace)
    limiter_two = RateSemaphore.redis_from_url(REDIS_URL, namespace=namespace)

    try:
        yield limiter_one, limiter_two, namespace, client
    finally:
        await limiter_one.aclose()
        await limiter_two.aclose()
        await _delete_namespace(client, namespace)
        await client.aclose()


@pytest.mark.asyncio
async def test_redis_status_and_release_are_visible_across_clients(
    redis_limiters: tuple[RateSemaphore, RateSemaphore, str, object],
) -> None:
    limiter_one, limiter_two, _, _ = redis_limiters

    permit = await limiter_one.wait(
        model_family="gpt-5",
        model_limits={"RPM": 120, "TPM": 1_000_000},
        estimated_tokens=80,
        job_id="redis-job",
    )

    status = await limiter_two.get_job_status("redis-job")
    assert status.state is JobState.RUNNING
    assert status.running_jobs_in_family == 1

    released = await limiter_two.release(permit.job_id, actual_tokens=120)
    assert released.state is JobState.COMPLETED
    assert released.actual_tokens == 120

    final_status = await limiter_one.get_job_status("redis-job")
    assert final_status.state is JobState.COMPLETED
    assert final_status.actual_tokens == 120


@pytest.mark.asyncio
async def test_redis_none_tpm_disables_token_shaping_but_keeps_rpm(
    redis_limiters: tuple[RateSemaphore, RateSemaphore, str, object],
) -> None:
    limiter_one, limiter_two, _, _ = redis_limiters

    first = await limiter_one.wait(
        model_family="gpt-5",
        model_limits={"RPM": 60, "TPM": None},
        estimated_tokens=3_000,
        job_id="redis-none-tpm-1",
    )
    second = await limiter_two.wait(
        model_family="gpt-5",
        model_limits={"RPM": 60, "TPM": None},
        estimated_tokens=3_000,
        job_id="redis-none-tpm-2",
    )

    assert first.waited_seconds == pytest.approx(0.0, abs=0.15)
    assert second.waited_seconds == pytest.approx(1.0, rel=0.35, abs=0.2)

    await limiter_one.release(first.job_id, actual_tokens=3_000)
    await limiter_two.release(second.job_id, actual_tokens=3_000)


@pytest.mark.asyncio
async def test_redis_none_rpm_disables_request_shaping_but_keeps_tpm(
    redis_limiters: tuple[RateSemaphore, RateSemaphore, str, object],
) -> None:
    limiter_one, limiter_two, _, _ = redis_limiters

    first = await limiter_one.wait(
        model_family="gpt-5",
        model_limits={"RPM": None, "TPM": 6_000},
        estimated_tokens=100,
        job_id="redis-none-rpm-1",
    )
    second = await limiter_two.wait(
        model_family="gpt-5",
        model_limits={"RPM": None, "TPM": 6_000},
        estimated_tokens=100,
        job_id="redis-none-rpm-2",
    )

    assert first.waited_seconds == pytest.approx(0.0, abs=0.15)
    assert second.waited_seconds == pytest.approx(1.0, rel=0.35, abs=0.2)

    await limiter_one.release(first.job_id, actual_tokens=100)
    await limiter_two.release(second.job_id, actual_tokens=100)


@pytest.mark.asyncio
async def test_redis_fifo_is_preserved_across_multiple_coordinators(
    redis_limiters: tuple[RateSemaphore, RateSemaphore, str, object],
) -> None:
    limiter_one, limiter_two, _, _ = redis_limiters
    release_gate = asyncio.Event()
    entered_events = {
        "job-1": asyncio.Event(),
        "job-2": asyncio.Event(),
        "job-3": asyncio.Event(),
    }
    entered_order: list[str] = []

    async def worker(job_id: str, limiter: RateSemaphore) -> None:
        permit = await limiter.wait(
            model_family="gpt-5",
            model_limits={"RPM": 120, "TPM": 1_000_000},
            estimated_tokens=1,
            job_id=job_id,
        )
        entered_order.append(permit.job_id)
        entered_events[job_id].set()
        await release_gate.wait()
        await limiter.release(permit.job_id, actual_tokens=1)

    first = asyncio.create_task(worker("job-1", limiter_one))
    await asyncio.wait_for(entered_events["job-1"].wait(), timeout=1.0)

    second = asyncio.create_task(worker("job-2", limiter_two))
    await asyncio.sleep(0.05)

    second_status = await limiter_one.get_job_status("job-2")
    assert second_status.state is JobState.QUEUED
    assert second_status.queue_position == 1

    third = asyncio.create_task(worker("job-3", limiter_one))
    await asyncio.sleep(0.05)

    third_status = await limiter_two.get_job_status("job-3")
    assert third_status.state is JobState.QUEUED
    assert third_status.queue_position == 2

    await asyncio.wait_for(entered_events["job-2"].wait(), timeout=2.0)
    third_status = await limiter_one.get_job_status("job-3")
    assert third_status.state is JobState.QUEUED
    assert third_status.queue_position == 1

    await asyncio.wait_for(entered_events["job-3"].wait(), timeout=2.0)
    assert entered_order == ["job-1", "job-2", "job-3"]

    release_gate.set()
    await asyncio.gather(first, second, third)


@pytest.mark.asyncio
async def test_redis_rate_limit_feedback_only_penalizes_one_family(
    redis_limiters: tuple[RateSemaphore, RateSemaphore, str, object],
) -> None:
    limiter_one, limiter_two, _, _ = redis_limiters
    limits = {
        "RPM": 60,
        "TPM": 1_000_000,
        "adaptive_limit_range_fraction": 0.2,
        "adaptive_adjustment_step_fraction": 0.1,
    }

    first = await limiter_one.wait(
        model_family="gpt-5",
        model_limits=limits,
        estimated_tokens=1,
        job_id="family-429",
    )
    throttled = await limiter_one.release(
        first.job_id,
        actual_tokens=1,
        rate_limited=True,
        failure_message="429",
    )

    assert throttled.state is JobState.FAILED
    assert throttled.adaptive_multiplier == pytest.approx(0.9)

    same_family = await limiter_two.wait(
        model_family="gpt-5",
        model_limits=limits,
        estimated_tokens=1,
        job_id="family-after-429",
    )
    other_family = await limiter_one.wait(
        model_family="gpt-4.1",
        model_limits=limits,
        estimated_tokens=1,
        job_id="other-family",
    )

    assert same_family.waited_seconds == pytest.approx(2.0, rel=0.15)
    assert other_family.waited_seconds == pytest.approx(0.0, abs=0.15)

    await limiter_two.release(same_family.job_id, actual_tokens=1)
    await limiter_one.release(other_family.job_id, actual_tokens=1)


@pytest.mark.asyncio
async def test_redis_max_concurrency_caps_family(
    redis_limiters: tuple[RateSemaphore, RateSemaphore, str, object],
) -> None:
    limiter_one, limiter_two, _, _ = redis_limiters
    release_gate = asyncio.Event()
    entered = {
        "job-1": asyncio.Event(),
        "job-2": asyncio.Event(),
    }

    async def worker(job_id: str, limiter: RateSemaphore) -> None:
        permit = await limiter.wait(
            model_family="gpt-5",
            model_limits={"RPM": 10_000, "TPM": 1_000_000, "max_concurrency": 1},
            estimated_tokens=1,
            job_id=job_id,
        )
        entered[job_id].set()
        await release_gate.wait()
        await limiter.release(permit.job_id, actual_tokens=1)

    first = asyncio.create_task(worker("job-1", limiter_one))
    await asyncio.wait_for(entered["job-1"].wait(), timeout=1.0)

    second = asyncio.create_task(worker("job-2", limiter_two))
    await asyncio.sleep(0.05)

    second_status = await limiter_one.get_job_status("job-2")
    assert second_status.state is JobState.QUEUED
    assert second_status.queue_position == 1

    release_gate.set()
    await asyncio.wait_for(entered["job-2"].wait(), timeout=1.0)
    await asyncio.gather(first, second)


@pytest.mark.asyncio
async def test_redis_cancelled_waiter_is_removed_from_queue(
    redis_limiters: tuple[RateSemaphore, RateSemaphore, str, object],
) -> None:
    limiter_one, limiter_two, _, _ = redis_limiters
    limits = {"RPM": 10_000, "TPM": 1_000_000, "max_concurrency": 1}

    first = await limiter_one.wait(
        model_family="gpt-5",
        model_limits=limits,
        estimated_tokens=1,
        job_id="job-1",
    )

    queued_task = asyncio.create_task(
        limiter_two.wait(
            model_family="gpt-5",
            model_limits=limits,
            estimated_tokens=1,
            job_id="cancelled-job",
        )
    )
    await asyncio.sleep(0.05)

    queued_status = await limiter_one.get_job_status("cancelled-job")
    assert queued_status.state is JobState.QUEUED
    assert queued_status.queue_position == 1

    queued_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await queued_task

    cancelled_status = await limiter_one.get_job_status("cancelled-job")
    assert cancelled_status.state is JobState.FAILED
    assert cancelled_status.failure_message == "acquire cancelled"

    next_task = asyncio.create_task(
        limiter_one.wait(
            model_family="gpt-5",
            model_limits=limits,
            estimated_tokens=1,
            job_id="job-3",
        )
    )
    await asyncio.sleep(0.05)

    next_status = await limiter_two.get_job_status("job-3")
    assert next_status.state is JobState.QUEUED
    assert next_status.queue_position == 1

    await limiter_one.release(first.job_id, actual_tokens=1)
    next_permit = await asyncio.wait_for(next_task, timeout=1.0)
    await limiter_two.release(next_permit.job_id, actual_tokens=1)


@pytest.mark.asyncio
async def test_redis_rate_limited_release_honors_retry_after_seconds(
    redis_limiters: tuple[RateSemaphore, RateSemaphore, str, object],
) -> None:
    limiter_one, limiter_two, _, _ = redis_limiters
    limits = {"RPM": 10_000, "TPM": 1_000_000}

    first = await limiter_one.wait(
        model_family="gpt-5",
        model_limits=limits,
        estimated_tokens=1,
        job_id="retry-after-base",
    )
    await limiter_one.release(
        first.job_id,
        actual_tokens=1,
        rate_limited=True,
        retry_after_seconds=0.35,
    )

    second = await limiter_two.wait(
        model_family="gpt-5",
        model_limits=limits,
        estimated_tokens=1,
        job_id="retry-after-next",
    )

    assert second.waited_seconds == pytest.approx(0.35, rel=0.35, abs=0.15)
    await limiter_two.release(second.job_id, actual_tokens=1)


@pytest.mark.asyncio
async def test_redis_rpd_is_scoped_per_model_across_clients(
    redis_limiters: tuple[RateSemaphore, RateSemaphore, str, object],
) -> None:
    limiter_one, limiter_two, _, _ = redis_limiters
    limits = {"RPM": 10_000, "TPM": 1_000_000, "RPD": 1}

    first = await limiter_one.wait(
        model_family="google:gemini",
        model_name="gemini-2.5-pro",
        model_limits=limits,
        estimated_tokens=1,
        job_id="redis-rpd-first",
    )
    assert first.model_name == "gemini-2.5-pro"
    await limiter_one.release(first.job_id, actual_tokens=1)

    with pytest.raises(DailyRequestLimitExceededError):
        await limiter_two.wait(
            model_family="google:gemini",
            model_name="gemini-2.5-pro",
            model_limits=limits,
            estimated_tokens=1,
            job_id="redis-rpd-exhausted",
        )

    failed_status = await limiter_one.get_job_status("redis-rpd-exhausted")
    assert failed_status.state is JobState.FAILED
    assert failed_status.model_name == "gemini-2.5-pro"

    other_model = await limiter_two.wait(
        model_family="google:gemini",
        model_name="gemini-2.5-flash",
        model_limits=limits,
        estimated_tokens=1,
        job_id="redis-rpd-other-model",
    )
    assert other_model.model_name == "gemini-2.5-flash"
    await limiter_two.release(other_model.job_id, actual_tokens=1)


@pytest.mark.asyncio
async def test_redis_rate_limited_release_with_burst_enforces_cooldown(
    redis_limiters: tuple[RateSemaphore, RateSemaphore, str, object],
) -> None:
    limiter_one, limiter_two, _, _ = redis_limiters
    limits = {
        "RPM": 60,
        "TPM": 1_000_000,
        "burst_seconds": 1.0,
        "adaptive_limit_range_fraction": 0.2,
        "adaptive_adjustment_step_fraction": 0.1,
    }

    first = await limiter_one.wait(
        model_family="gpt-5",
        model_limits=limits,
        estimated_tokens=1,
        job_id="burst-429",
    )
    status = await limiter_one.release(
        first.job_id,
        actual_tokens=1,
        rate_limited=True,
    )

    assert status.state is JobState.FAILED
    assert status.failure_message == "rate limited"

    second = await limiter_two.wait(
        model_family="gpt-5",
        model_limits=limits,
        estimated_tokens=1,
        job_id="burst-after-429",
    )

    assert second.waited_seconds == pytest.approx(1.0, rel=0.25, abs=0.25)
    await limiter_two.release(second.job_id, actual_tokens=1)


@pytest.mark.asyncio
async def test_redis_rejects_mismatched_limits_for_active_family(
    redis_limiters: tuple[RateSemaphore, RateSemaphore, str, object],
) -> None:
    limiter_one, limiter_two, _, _ = redis_limiters

    permit = await limiter_one.wait(
        model_family="gpt-5",
        model_limits={"RPM": 60, "TPM": 1_000_000},
        estimated_tokens=1,
        job_id="stable-config",
    )

    with pytest.raises(RateSemaphoreError):
        await limiter_two.wait(
            model_family="gpt-5",
            model_limits={"RPM": 120, "TPM": 1_000_000},
            estimated_tokens=1,
            job_id="bad-config",
        )

    await limiter_one.release(permit.job_id, actual_tokens=1)


@pytest.mark.asyncio
async def test_redis_statistics_are_visible_across_clients(
    redis_limiters: tuple[RateSemaphore, RateSemaphore, str, object],
) -> None:
    limiter_one, limiter_two, _, _ = redis_limiters

    first = await limiter_one.wait(
        model_family="gpt-5",
        model_limits={"RPM": 120, "TPM": 1_000_000},
        estimated_tokens=1,
        job_id="stats-ok",
    )
    await limiter_one.release(first.job_id, actual_tokens=1)

    second = await limiter_two.wait(
        model_family="gpt-5",
        model_limits={"RPM": 120, "TPM": 1_000_000},
        estimated_tokens=1,
        job_id="stats-failed",
    )
    await limiter_two.release(
        second.job_id,
        actual_tokens=1,
        rate_limited=True,
        failure_message="429",
    )

    stats = await limiter_one.get_statistics()

    assert stats.submitted_jobs == 2
    assert stats.started_jobs == 2
    assert stats.finished_running_jobs == 2
    assert stats.completed_jobs == 1
    assert stats.failed_jobs == 1
    assert stats.rate_limited_jobs == 1
    assert stats.families[0].model_family == "gpt-5"


@pytest.mark.asyncio
async def test_redis_statistics_do_not_fall_back_to_scan_after_registry_exists(
    redis_limiters: tuple[RateSemaphore, RateSemaphore, str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    limiter_one, _, _, _ = redis_limiters
    coordinator = limiter_one._coordinator

    permit = await limiter_one.wait(
        model_family="gpt-5",
        model_limits={"RPM": 120, "TPM": 1_000_000},
        estimated_tokens=1,
        job_id="stats-registry",
    )
    await limiter_one.release(permit.job_id, actual_tokens=1)

    original_scan_keys = coordinator._scan_keys

    async def guarded_scan_keys(pattern: str) -> list[str]:
        if pattern == f"{coordinator._base_prefix}:stats:*":
            raise AssertionError(
                "legacy stats-key scan should not be used once registry keys exist"
            )
        return await original_scan_keys(pattern)

    monkeypatch.setattr(coordinator, "_scan_keys", guarded_scan_keys)

    stats = await limiter_one.get_statistics()
    assert stats.submitted_jobs == 1
    assert stats.completed_jobs == 1


@pytest.mark.asyncio
async def test_redis_statistics_cache_coalesces_back_to_back_reads(
    redis_limiters: tuple[RateSemaphore, RateSemaphore, str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    limiter_one, _, _, _ = redis_limiters
    coordinator = limiter_one._coordinator

    permit = await limiter_one.wait(
        model_family="gpt-5",
        model_limits={"RPM": 120, "TPM": 1_000_000},
        estimated_tokens=1,
        job_id="stats-cache",
    )
    await limiter_one.release(permit.job_id, actual_tokens=1)

    first = await limiter_one.get_statistics()

    async def fail_scan_keys(pattern: str) -> list[str]:
        raise AssertionError("cached statistics should avoid another registry scan")

    monkeypatch.setattr(coordinator, "_scan_keys", fail_scan_keys)

    second = await limiter_one.get_statistics()
    assert second == first


@pytest.mark.asyncio
async def test_redis_rejects_duplicate_job_id_while_running(
    redis_limiters: tuple[RateSemaphore, RateSemaphore, str, object],
) -> None:
    limiter_one, limiter_two, _, _ = redis_limiters

    permit = await limiter_one.wait(
        model_family="gpt-5",
        model_limits={"RPM": 120, "TPM": 1_000_000},
        estimated_tokens=1,
        job_id="duplicate-running-job",
    )

    with pytest.raises(DuplicateJobError):
        await limiter_two.wait(
            model_family="gpt-5",
            model_limits={"RPM": 120, "TPM": 1_000_000},
            estimated_tokens=1,
            job_id="duplicate-running-job",
        )

    await limiter_one.release(permit.job_id, actual_tokens=1)


@pytest.mark.asyncio
async def test_redis_running_job_lease_is_renewed_while_in_flight() -> None:
    client = redis_asyncio.from_url(REDIS_URL, decode_responses=True)
    try:
        await client.ping()
    except Exception as exc:  # pragma: no cover - depends on local Redis availability
        await client.aclose()
        pytest.skip(f"Redis not available at {REDIS_URL}: {exc}")

    namespace = f"mrs-lease-{uuid.uuid4().hex}"
    limiter = RateSemaphore.redis_from_url(
        REDIS_URL,
        namespace=namespace,
        active_job_ttl_seconds=0.2,
        lease_refresh_interval_seconds=0.05,
    )
    observer = RateSemaphore.redis_from_url(
        REDIS_URL,
        namespace=namespace,
        active_job_ttl_seconds=0.2,
        lease_refresh_interval_seconds=0.05,
    )

    try:
        permit = await limiter.wait(
            model_family="gpt-5",
            model_limits={"RPM": 120, "TPM": 1_000_000},
            estimated_tokens=1,
            job_id="long-running-job",
        )

        await asyncio.sleep(0.45)

        status = await observer.get_job_status(permit.job_id)
        assert status.state is JobState.RUNNING
        assert status.running_jobs_in_family == 1

        released = await limiter.release(permit.job_id, actual_tokens=1)
        assert released.state is JobState.COMPLETED
    finally:
        await limiter.aclose()
        await observer.aclose()
        await _delete_namespace(client, namespace)
        await client.aclose()


@pytest.mark.asyncio
async def test_redis_idle_family_registry_entry_expires() -> None:
    client = redis_asyncio.from_url(REDIS_URL, decode_responses=True)
    try:
        await client.ping()
    except Exception as exc:  # pragma: no cover - depends on local Redis availability
        await client.aclose()
        pytest.skip(f"Redis not available at {REDIS_URL}: {exc}")

    namespace = f"mrs-idle-family-{uuid.uuid4().hex}"
    limiter = RateSemaphore.redis_from_url(
        REDIS_URL,
        namespace=namespace,
        family_registry_idle_ttl_seconds=0.15,
        statistics_cache_ttl_seconds=0.0,
    )

    try:
        permit = await limiter.wait(
            model_family="gpt-5",
            model_limits={
                "RPM": 120,
                "TPM": 1_000_000,
                "idle_ttl_seconds": 0.05,
            },
            estimated_tokens=1,
            job_id="idle-family-job",
        )
        await limiter.release(permit.job_id, actual_tokens=1)

        first_stats = await limiter.get_statistics()
        assert first_stats.families[0].model_family == "gpt-5"

        await asyncio.sleep(0.25)

        registry_keys = await client.keys(f"{namespace}:v2:family_registry:*")
        assert registry_keys == []

        final_stats = await limiter.get_statistics()
        assert final_stats.families == ()
    finally:
        await limiter.aclose()
        await _delete_namespace(client, namespace)
        await client.aclose()
