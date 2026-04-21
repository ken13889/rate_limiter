from __future__ import annotations

import asyncio
import time
import uuid

import pytest

import essential_rate_limiter.redis_backend as redis_backend_module
from essential_rate_limiter import (
    CompletionFeedback,
    CompletionStatus,
    ConfigurationMismatchError,
    CoordinationStateLostError,
    DistributedRateLimiter,
    ModelBusyError,
    ModelLimits,
    RedisLimiterSettings,
)
from essential_rate_limiter.redis_backend import RedisBackend


@pytest.mark.asyncio
async def test_same_model_limits_are_shared_across_clients(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
) -> None:
    limiter_one, limiter_two, _, _ = redis_limiters
    limits = ModelLimits(rpm=600, tpm=1_000_000)

    first = await limiter_one.acquire(
        model="gpt-5-mini",
        limits=limits,
        estimated_tokens=1,
        job_id="shared-1",
    )
    second = await limiter_two.acquire(
        model="gpt-5-mini",
        limits=limits,
        estimated_tokens=1,
        job_id="shared-2",
    )

    assert first.waited_seconds == pytest.approx(0.0, abs=0.1)
    assert second.waited_seconds == pytest.approx(0.1, rel=0.7, abs=0.05)

    await first.release()
    await second.release()


@pytest.mark.asyncio
async def test_priority_queue_runs_before_standard_queue_for_same_model(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
) -> None:
    limiter_one, limiter_two, _, _ = redis_limiters
    limits = ModelLimits(rpm=120, tpm=1_000_000)
    order: list[str] = []

    base = await limiter_one.acquire(
        model="gpt-5-mini",
        limits=limits,
        estimated_tokens=1,
        job_id="base",
    )

    async def acquire_standard() -> object:
        lease = await limiter_one.acquire(
            model="gpt-5-mini",
            limits=limits,
            estimated_tokens=1,
            job_id="standard",
        )
        order.append("standard")
        return lease

    async def acquire_priority() -> object:
        lease = await limiter_two.acquire(
            model="gpt-5-mini",
            limits=limits,
            estimated_tokens=1,
            priority=True,
            job_id="priority",
        )
        order.append("priority")
        return lease

    standard_task = asyncio.create_task(acquire_standard())
    await asyncio.sleep(0.05)
    priority_task = asyncio.create_task(acquire_priority())

    priority = await asyncio.wait_for(priority_task, timeout=2.0)
    standard = await asyncio.wait_for(standard_task, timeout=2.0)

    assert order == ["priority", "standard"]
    assert priority.waited_seconds < standard.waited_seconds

    await base.release()
    await priority.release()
    await standard.release()


@pytest.mark.asyncio
async def test_busy_error_is_raised_when_eta_exceeds_threshold(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
) -> None:
    limiter_one, limiter_two, _, _ = redis_limiters
    limits = ModelLimits(rpd=2)

    first = await limiter_one.acquire(
        model="gpt-5-mini",
        limits=limits,
        estimated_tokens=1,
        job_id="rpd-1",
    )

    with pytest.raises(ModelBusyError) as exc_info:
        await limiter_two.acquire(
            model="gpt-5-mini",
            limits=limits,
            estimated_tokens=1,
            busy_threshold_seconds=1_800,
            job_id="rpd-2",
        )

    assert exc_info.value.eta_seconds > 1_800
    await first.release()


@pytest.mark.asyncio
async def test_acquire_cancellation_removes_queued_job_immediately(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
) -> None:
    limiter_one, limiter_two, namespace, redis_client = redis_limiters
    limits = ModelLimits(rpm=1, tpm=1_000_000)
    _, _, standard_key, queued_lease_key, _ = limiter_one._backend._keys("gpt-5-mini")
    job_key = f"{namespace}:job:queued-cancel"

    first = await limiter_one.acquire(
        model="gpt-5-mini",
        limits=limits,
        estimated_tokens=1,
        job_id="base-cancel",
    )

    queued_task = asyncio.create_task(
        limiter_two.acquire(
            model="gpt-5-mini",
            limits=limits,
            estimated_tokens=1,
            job_id="queued-cancel",
        )
    )
    try:
        for _ in range(20):
            if await redis_client.exists(job_key):
                break
            await asyncio.sleep(0.02)

        assert await redis_client.exists(job_key) == 1

        queued_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await queued_task

        for _ in range(20):
            if await redis_client.exists(job_key) == 0:
                break
            await asyncio.sleep(0.02)

        assert await redis_client.exists(job_key) == 0
        assert await redis_client.zrange(standard_key, 0, -1) == []
        assert await redis_client.zrange(queued_lease_key, 0, -1) == []
    finally:
        await first.release()


@pytest.mark.asyncio
async def test_release_removes_finished_jobs_from_redis(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
) -> None:
    limiter_one, _, namespace, redis_client = redis_limiters
    limits = ModelLimits(rpm=600, tpm=1_000_000)

    lease = await limiter_one.acquire(
        model="gpt-5-mini",
        limits=limits,
        estimated_tokens=1,
        job_id="cleanup-target",
    )

    keys_before = await redis_client.keys(f"{namespace}:job:*")
    assert f"{namespace}:job:cleanup-target" in keys_before

    await lease.release()

    keys_after = await redis_client.keys(f"{namespace}:job:*")
    assert keys_after == []


@pytest.mark.asyncio
async def test_mismatched_limits_are_rejected_while_model_is_active(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
) -> None:
    limiter_one, limiter_two, _, _ = redis_limiters

    lease = await limiter_one.acquire(
        model="gpt-5-mini",
        limits=ModelLimits(rpm=60),
        estimated_tokens=1,
        job_id="stable-config",
    )

    with pytest.raises(ConfigurationMismatchError):
        await limiter_two.acquire(
            model="gpt-5-mini",
            limits=ModelLimits(rpm=120),
            estimated_tokens=1,
            job_id="bad-config",
        )

    await lease.release()


@pytest.mark.asyncio
async def test_active_model_keeps_existing_idle_ttl_until_queue_drains(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
) -> None:
    limiter_one, limiter_two, _, redis_client = redis_limiters
    long_ttl_limits = ModelLimits(rpm=240, idle_ttl_seconds=180.0)
    short_ttl_limits = ModelLimits(rpm=240, idle_ttl_seconds=95.0)
    state_key = limiter_one._backend._keys("gpt-5-mini")[0]

    first = await limiter_one.acquire(
        model="gpt-5-mini",
        limits=long_ttl_limits,
        estimated_tokens=1,
        job_id="long-ttl-first",
    )

    await limiter_two.cleanup_model(model="gpt-5-mini", limits=short_ttl_limits)
    assert await redis_client.hget(state_key, "idle_ttl_ms") == "180000"

    second_task = asyncio.create_task(
        limiter_two.acquire(
            model="gpt-5-mini",
            limits=short_ttl_limits,
            estimated_tokens=1,
            job_id="short-ttl-second",
        )
    )
    try:
        await asyncio.sleep(0.05)

        assert await redis_client.hget(state_key, "idle_ttl_ms") == "180000"
        assert await redis_client.pttl(state_key) > 120_000

        await first.release()
        second = await asyncio.wait_for(second_task, timeout=2.0)

        assert await redis_client.hget(state_key, "idle_ttl_ms") == "180000"
        await second.release()

        third = await limiter_two.acquire(
            model="gpt-5-mini",
            limits=short_ttl_limits,
            estimated_tokens=1,
            job_id="short-ttl-third",
        )

        assert await redis_client.hget(state_key, "idle_ttl_ms") == "95000"
        await third.release()
    finally:
        if not second_task.done():
            second_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await second_task


@pytest.mark.asyncio
async def test_expired_running_entries_do_not_block_limit_change(
    redis_client: object,
) -> None:
    namespace = f"erl-stale-running-config-{uuid.uuid4().hex}"
    settings = RedisLimiterSettings(
        namespace=namespace,
        queued_lease_seconds=0.2,
        running_lease_seconds=1.0,
        heartbeat_interval_seconds=0.1,
        min_poll_seconds=0.01,
        max_poll_seconds=0.05,
        reaper_batch_size=2,
    )
    backend = RedisBackend.from_url(
        "redis://localhost:6379/15",
        settings=settings,
    )
    limiter = DistributedRateLimiter(backend)
    old_limits = ModelLimits(rpm=60)
    new_limits = ModelLimits(rpm=120)
    state_key, _, _, _, running_key = backend._keys("gpt-5-mini")
    now_ms = int(time.time() * 1000)

    try:
        await redis_client.hset(
            state_key,
            mapping={
                "model": "gpt-5-mini",
                "config_signature": old_limits.config_signature,
                "idle_ttl_ms": 60_000,
                "request_next_free_ms": 0,
                "token_next_free_ms": 0,
                "day_next_free_ms": 0,
                "queue_seq": 3,
            },
        )
        for index in range(1, 4):
            await redis_client.hset(
                f"{namespace}:job:stale-running-{index}",
                mapping={
                    "model": "gpt-5-mini",
                    "estimated_tokens": 1,
                    "priority": "0",
                    "submitted_at_ms": now_ms - 2_000,
                    "started_at_ms": now_ms - 1_500,
                    "state": "running",
                    "seq": index,
                },
            )
            await redis_client.zadd(running_key, {f"stale-running-{index}": now_ms - 1})

        lease = await limiter.acquire(
            model="gpt-5-mini",
            limits=new_limits,
            estimated_tokens=1,
            job_id="new-job",
        )

        assert lease.waited_seconds < 0.1
        assert await redis_client.zrange(running_key, 0, -1) == ["new-job"]
        for index in range(1, 4):
            assert await redis_client.exists(f"{namespace}:job:stale-running-{index}") == 0
        await lease.release()
    finally:
        await limiter.aclose()
        cursor = 0
        while True:
            cursor, keys = await redis_client.scan(cursor=cursor, match=f"{namespace}:*", count=100)
            if keys:
                await redis_client.delete(*keys)
            if cursor == 0:
                break


@pytest.mark.asyncio
async def test_cleanup_reaps_stale_queued_head(
    redis_client: object,
) -> None:
    namespace = f"erl-stale-{uuid.uuid4().hex}"
    settings = RedisLimiterSettings(
        namespace=namespace,
        queued_lease_seconds=0.2,
        running_lease_seconds=1.0,
        heartbeat_interval_seconds=0.2,
        min_poll_seconds=0.01,
        max_poll_seconds=0.05,
    )
    backend = RedisBackend.from_url(
        "redis://localhost:6379/15",
        settings=settings,
    )
    limiter = DistributedRateLimiter(backend)
    limits = ModelLimits(rpm=1_000)
    state_key, priority_key, _, queued_lease_key, _ = backend._keys("gpt-5-mini")
    now_ms = int(time.time() * 1000)

    try:
        await redis_client.hset(
            state_key,
            mapping={
                "model": "gpt-5-mini",
                "config_signature": limits.config_signature,
                "request_next_free_ms": 0,
                "token_next_free_ms": 0,
                "day_next_free_ms": 0,
                "queue_seq": 1,
            },
        )
        await redis_client.hset(
            f"{namespace}:job:stale-head",
            mapping={
                "model": "gpt-5-mini",
                "estimated_tokens": 1,
                "priority": "1",
                "submitted_at_ms": now_ms - 500,
                "state": "queued",
                "seq": 1,
            },
        )
        await redis_client.zadd(priority_key, {"stale-head": 1})
        await redis_client.zadd(queued_lease_key, {"stale-head": now_ms - 1})

        live = await limiter.acquire(
            model="gpt-5-mini",
            limits=limits,
            estimated_tokens=1,
            priority=True,
            job_id="live-job",
        )

        assert live.waited_seconds < 0.1
        assert await redis_client.exists(f"{namespace}:job:stale-head") == 0
        await live.release()
    finally:
        await limiter.aclose()
        cursor = 0
        while True:
            cursor, keys = await redis_client.scan(cursor=cursor, match=f"{namespace}:*", count=100)
            if keys:
                await redis_client.delete(*keys)
            if cursor == 0:
                break


@pytest.mark.asyncio
async def test_acquire_ignores_stale_backlog_beyond_single_reaper_batch(
    redis_client: object,
) -> None:
    namespace = f"erl-stale-backlog-{uuid.uuid4().hex}"
    settings = RedisLimiterSettings(
        namespace=namespace,
        queued_lease_seconds=1.0,
        running_lease_seconds=3.0,
        heartbeat_interval_seconds=1.0,
        min_poll_seconds=0.01,
        max_poll_seconds=0.05,
        reaper_batch_size=2,
        busy_threshold_seconds=30.0,
    )
    backend = RedisBackend.from_url(
        "redis://localhost:6379/15",
        settings=settings,
    )
    limiter = DistributedRateLimiter(backend)
    limits = ModelLimits(rpm=1)
    state_key, priority_key, _, queued_lease_key, _ = backend._keys("gpt-5-mini")
    now_ms = int(time.time() * 1000)

    try:
        await redis_client.hset(
            state_key,
            mapping={
                "model": "gpt-5-mini",
                "config_signature": limits.config_signature,
                "idle_ttl_ms": 60_000,
                "request_next_free_ms": 0,
                "token_next_free_ms": 0,
                "day_next_free_ms": 0,
                "queue_seq": 3,
            },
        )
        for index in range(1, 4):
            await redis_client.hset(
                f"{namespace}:job:stale-{index}",
                mapping={
                    "model": "gpt-5-mini",
                    "estimated_tokens": 1,
                    "priority": "1",
                    "submitted_at_ms": now_ms - 1_000,
                    "state": "queued",
                    "seq": index,
                },
            )
            await redis_client.zadd(priority_key, {f"stale-{index}": index})
            await redis_client.zadd(queued_lease_key, {f"stale-{index}": now_ms - 1})

        live = await limiter.acquire(
            model="gpt-5-mini",
            limits=limits,
            estimated_tokens=1,
            priority=True,
            job_id="live-job",
        )

        assert live.waited_seconds < 0.1
        assert await redis_client.zrange(priority_key, 0, -1) == []
        assert await redis_client.exists(f"{namespace}:job:stale-3") == 0
        await live.release()
    finally:
        await limiter.aclose()
        cursor = 0
        while True:
            cursor, keys = await redis_client.scan(cursor=cursor, match=f"{namespace}:*", count=100)
            if keys:
                await redis_client.delete(*keys)
            if cursor == 0:
                break


@pytest.mark.asyncio
async def test_release_removes_seeded_queued_job_state(
    redis_client: object,
) -> None:
    namespace = f"erl-release-queued-{uuid.uuid4().hex}"
    limiter = DistributedRateLimiter.redis_from_url(
        "redis://localhost:6379/15",
        namespace=namespace,
    )
    _, _, standard_key, queued_lease_key, _ = limiter._backend._keys("gpt-5-mini")
    now_ms = int(time.time() * 1000)

    try:
        await redis_client.hset(
            f"{namespace}:job:queued-job",
            mapping={
                "model": "gpt-5-mini",
                "estimated_tokens": 1,
                "priority": "0",
                "submitted_at_ms": now_ms,
                "state": "queued",
                "seq": 1,
            },
        )
        await redis_client.zadd(standard_key, {"queued-job": 1})
        await redis_client.zadd(queued_lease_key, {"queued-job": now_ms + 10_000})

        released = await limiter.release("queued-job")

        assert released is True
        assert await redis_client.exists(f"{namespace}:job:queued-job") == 0
        assert await redis_client.zrange(standard_key, 0, -1) == []
        assert await redis_client.zrange(queued_lease_key, 0, -1) == []
    finally:
        await limiter.aclose()
        cursor = 0
        while True:
            cursor, keys = await redis_client.scan(cursor=cursor, match=f"{namespace}:*", count=100)
            if keys:
                await redis_client.delete(*keys)
            if cursor == 0:
                break


@pytest.mark.asyncio
async def test_snapshot_reaps_stale_entries_across_multiple_batches(
    redis_client: object,
) -> None:
    namespace = f"erl-snapshot-reap-{uuid.uuid4().hex}"
    settings = RedisLimiterSettings(
        namespace=namespace,
        queued_lease_seconds=0.2,
        running_lease_seconds=1.0,
        heartbeat_interval_seconds=0.1,
        min_poll_seconds=0.01,
        max_poll_seconds=0.05,
        reaper_batch_size=2,
    )
    backend = RedisBackend.from_url(
        "redis://localhost:6379/15",
        settings=settings,
    )
    limiter = DistributedRateLimiter(backend)
    limits = ModelLimits(rpm=60)
    state_key, priority_key, standard_key, queued_lease_key, running_key = backend._keys(
        "gpt-5-mini"
    )
    now_ms = int(time.time() * 1000)

    try:
        await redis_client.hset(
            state_key,
            mapping={
                "model": "gpt-5-mini",
                "config_signature": limits.config_signature,
                "idle_ttl_ms": 60_000,
                "request_next_free_ms": 0,
                "token_next_free_ms": 0,
                "day_next_free_ms": 0,
                "queue_seq": 3,
            },
        )
        for index in range(1, 4):
            await redis_client.hset(
                f"{namespace}:job:queued-{index}",
                mapping={
                    "model": "gpt-5-mini",
                    "estimated_tokens": 1,
                    "priority": "0",
                    "submitted_at_ms": now_ms - 1_000,
                    "state": "queued",
                    "seq": index,
                },
            )
            await redis_client.zadd(standard_key, {f"queued-{index}": index})
            await redis_client.zadd(queued_lease_key, {f"queued-{index}": now_ms - 1})

        for index in range(1, 4):
            await redis_client.hset(
                f"{namespace}:job:running-{index}",
                mapping={
                    "model": "gpt-5-mini",
                    "estimated_tokens": 1,
                    "priority": "0",
                    "submitted_at_ms": now_ms - 2_000,
                    "started_at_ms": now_ms - 1_500,
                    "state": "running",
                    "seq": 100 + index,
                },
            )
            await redis_client.zadd(running_key, {f"running-{index}": now_ms - 1})

        snapshot = await limiter.snapshot(model="gpt-5-mini")

        assert snapshot.priority_depth == 0
        assert snapshot.standard_depth == 0
        assert snapshot.running_count == 0
        assert await redis_client.zrange(priority_key, 0, -1) == []
        assert await redis_client.zrange(standard_key, 0, -1) == []
        assert await redis_client.zrange(queued_lease_key, 0, -1) == []
        assert await redis_client.zrange(running_key, 0, -1) == []
    finally:
        await limiter.aclose()
        cursor = 0
        while True:
            cursor, keys = await redis_client.scan(cursor=cursor, match=f"{namespace}:*", count=100)
            if keys:
                await redis_client.delete(*keys)
            if cursor == 0:
                break


@pytest.mark.asyncio
async def test_snapshot_uses_redis_clock_for_next_free_calculation(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    limiter_one, _, _, _ = redis_limiters
    limits = ModelLimits(rpm=60, tpm=1_000_000)

    lease = await limiter_one.acquire(
        model="gpt-5-mini",
        limits=limits,
        estimated_tokens=1,
        job_id="snapshot-clock",
    )
    monkeypatch.setattr(redis_backend_module.time, "time", lambda: 10_000_000_000.0)

    try:
        snapshot = await limiter_one.snapshot(model="gpt-5-mini")
    finally:
        await lease.release()

    assert snapshot.next_request_free_in_seconds > 0.5


@pytest.mark.asyncio
async def test_snapshot_does_not_shorten_model_ttl(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
) -> None:
    limiter_one, _, _, redis_client = redis_limiters
    limits = ModelLimits(rpm=60, idle_ttl_seconds=120.0)

    lease = await limiter_one.acquire(
        model="gpt-5-mini",
        limits=limits,
        estimated_tokens=1,
        job_id="snapshot-ttl",
    )
    await lease.release()

    state_key = limiter_one._backend._keys("gpt-5-mini")[0]
    ttl_before_snapshot_ms = await redis_client.pttl(state_key)
    await limiter_one.snapshot(model="gpt-5-mini")
    ttl_after_snapshot_ms = await redis_client.pttl(state_key)

    assert ttl_before_snapshot_ms > 60_000
    assert ttl_after_snapshot_ms >= ttl_before_snapshot_ms - 5_000


@pytest.mark.asyncio
async def test_estimate_is_read_only_and_does_not_consume_capacity(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
) -> None:
    limiter_one, _, namespace, redis_client = redis_limiters
    limits = ModelLimits(rpm=60, tpm=1_000_000)

    estimate = await limiter_one.estimate(
        model="gpt-5-mini",
        limits=limits,
        estimated_tokens=1,
    )

    snapshot = await limiter_one.snapshot(model="gpt-5-mini")
    state_key = limiter_one._backend._keys("gpt-5-mini")[0]

    assert estimate.eta_seconds == pytest.approx(0.0, abs=0.01)
    assert estimate.queue_position == 1
    assert snapshot.next_request_free_in_seconds == pytest.approx(0.0, abs=0.01)
    assert await redis_client.exists(state_key) == 0
    assert await redis_client.keys(f"{namespace}:job:*") == []

    lease = await limiter_one.acquire(
        model="gpt-5-mini",
        limits=limits,
        estimated_tokens=1,
        job_id="post-estimate",
    )

    assert lease.waited_seconds == pytest.approx(0.0, abs=0.1)
    await lease.release()


@pytest.mark.asyncio
async def test_estimate_ignores_inactive_mismatched_state_clocks(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
) -> None:
    limiter_one, _, _, redis_client = redis_limiters
    old_limits = ModelLimits(rpm=1)
    new_limits = ModelLimits(rpm=600)
    state_key = limiter_one._backend._keys("gpt-5-mini")[0]
    now_ms = int(time.time() * 1000)

    await redis_client.hset(
        state_key,
        mapping={
            "model": "gpt-5-mini",
            "config_signature": old_limits.config_signature,
            "idle_ttl_ms": 60_000,
            "request_next_free_ms": now_ms + 60_000,
            "token_next_free_ms": 0,
            "day_next_free_ms": 0,
            "queue_seq": 0,
        },
    )

    estimate = await limiter_one.estimate(
        model="gpt-5-mini",
        limits=new_limits,
        estimated_tokens=1,
    )

    assert estimate.eta_seconds == pytest.approx(0.0, abs=0.05)
    assert estimate.queue_position == 1


@pytest.mark.asyncio
async def test_release_uses_job_model_when_caller_passes_wrong_model(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
) -> None:
    limiter_one, _, namespace, redis_client = redis_limiters
    limits = ModelLimits(rpm=60)

    await limiter_one.acquire(
        model="model-a",
        limits=limits,
        estimated_tokens=1,
        job_id="wrong-model-release",
    )

    released = await limiter_one.release("wrong-model-release", model="model-b")

    assert released is True
    assert await redis_client.exists(f"{namespace}:job:wrong-model-release") == 0
    assert await redis_client.zrange(limiter_one._backend._keys("model-a")[4], 0, -1) == []
    assert await redis_client.zrange(limiter_one._backend._keys("model-b")[4], 0, -1) == []


@pytest.mark.asyncio
async def test_running_heartbeat_keeps_model_state_alive(
    redis_client: object,
) -> None:
    namespace = f"erl-running-heartbeat-{uuid.uuid4().hex}"
    settings = RedisLimiterSettings(
        namespace=namespace,
        queued_lease_seconds=0.2,
        running_lease_seconds=1.0,
        heartbeat_interval_seconds=0.1,
        min_poll_seconds=0.01,
        max_poll_seconds=0.05,
    )
    backend = RedisBackend.from_url(
        "redis://localhost:6379/15",
        settings=settings,
    )
    limiter = DistributedRateLimiter(backend)
    limits = ModelLimits(tpm=30, idle_ttl_seconds=1.2)
    state_key = backend._keys("gpt-5-mini")[0]

    try:
        first = await limiter.acquire(
            model="gpt-5-mini",
            limits=limits,
            estimated_tokens=1,
            job_id="first-running",
        )

        await asyncio.sleep(1.4)

        assert await redis_client.exists(state_key) == 1

        second = await limiter.acquire(
            model="gpt-5-mini",
            limits=limits,
            estimated_tokens=1,
            job_id="second-running",
        )

        assert second.waited_seconds > 0.4
        await second.release()
        await first.release()
    finally:
        await limiter.aclose()
        cursor = 0
        while True:
            cursor, keys = await redis_client.scan(cursor=cursor, match=f"{namespace}:*", count=100)
            if keys:
                await redis_client.delete(*keys)
            if cursor == 0:
                break


@pytest.mark.asyncio
async def test_acquire_fails_closed_when_state_hash_is_missing_with_live_running_work(
    redis_client: object,
) -> None:
    namespace = f"erl-missing-state-acquire-{uuid.uuid4().hex}"
    settings = RedisLimiterSettings(
        namespace=namespace,
        queued_lease_seconds=0.2,
        running_lease_seconds=1.0,
        heartbeat_interval_seconds=0.1,
        min_poll_seconds=0.01,
        max_poll_seconds=0.05,
    )
    backend = RedisBackend.from_url(
        "redis://localhost:6379/15",
        settings=settings,
    )
    limiter = DistributedRateLimiter(backend)
    limits = ModelLimits(rpm=60)
    running_key = backend._keys("gpt-5-mini")[4]
    now_ms = int(time.time() * 1000)

    try:
        await redis_client.hset(
            f"{namespace}:job:active-running",
            mapping={
                "model": "gpt-5-mini",
                "estimated_tokens": 1,
                "priority": "0",
                "submitted_at_ms": now_ms - 2_000,
                "started_at_ms": now_ms - 1_000,
                "state": "running",
                "seq": 1,
            },
        )
        await redis_client.zadd(running_key, {"active-running": now_ms + 5_000})

        with pytest.raises(CoordinationStateLostError, match="coordination state"):
            await limiter.acquire(
                model="gpt-5-mini",
                limits=limits,
                estimated_tokens=1,
                job_id="new-job",
            )

        assert await redis_client.zrange(running_key, 0, -1) == ["active-running"]
    finally:
        await limiter.aclose()
        cursor = 0
        while True:
            cursor, keys = await redis_client.scan(cursor=cursor, match=f"{namespace}:*", count=100)
            if keys:
                await redis_client.delete(*keys)
            if cursor == 0:
                break


@pytest.mark.asyncio
async def test_estimate_fails_closed_when_state_hash_is_missing_with_live_running_work(
    redis_client: object,
) -> None:
    namespace = f"erl-missing-state-estimate-{uuid.uuid4().hex}"
    settings = RedisLimiterSettings(
        namespace=namespace,
        queued_lease_seconds=0.2,
        running_lease_seconds=1.0,
        heartbeat_interval_seconds=0.1,
        min_poll_seconds=0.01,
        max_poll_seconds=0.05,
    )
    backend = RedisBackend.from_url(
        "redis://localhost:6379/15",
        settings=settings,
    )
    limiter = DistributedRateLimiter(backend)
    limits = ModelLimits(rpm=60)
    running_key = backend._keys("gpt-5-mini")[4]
    now_ms = int(time.time() * 1000)

    try:
        await redis_client.hset(
            f"{namespace}:job:active-running",
            mapping={
                "model": "gpt-5-mini",
                "estimated_tokens": 1,
                "priority": "0",
                "submitted_at_ms": now_ms - 2_000,
                "started_at_ms": now_ms - 1_000,
                "state": "running",
                "seq": 1,
            },
        )
        await redis_client.zadd(running_key, {"active-running": now_ms + 5_000})

        with pytest.raises(CoordinationStateLostError, match="coordination state"):
            await limiter.estimate(
                model="gpt-5-mini",
                limits=limits,
                estimated_tokens=1,
            )
    finally:
        await limiter.aclose()
        cursor = 0
        while True:
            cursor, keys = await redis_client.scan(cursor=cursor, match=f"{namespace}:*", count=100)
            if keys:
                await redis_client.delete(*keys)
            if cursor == 0:
                break


@pytest.mark.asyncio
async def test_snapshot_fails_closed_when_state_hash_is_missing_with_live_running_work(
    redis_client: object,
) -> None:
    namespace = f"erl-missing-state-snapshot-{uuid.uuid4().hex}"
    settings = RedisLimiterSettings(
        namespace=namespace,
        queued_lease_seconds=0.2,
        running_lease_seconds=1.0,
        heartbeat_interval_seconds=0.1,
        min_poll_seconds=0.01,
        max_poll_seconds=0.05,
    )
    backend = RedisBackend.from_url(
        "redis://localhost:6379/15",
        settings=settings,
    )
    limiter = DistributedRateLimiter(backend)
    running_key = backend._keys("gpt-5-mini")[4]
    now_ms = int(time.time() * 1000)

    try:
        await redis_client.hset(
            f"{namespace}:job:active-running",
            mapping={
                "model": "gpt-5-mini",
                "estimated_tokens": 1,
                "priority": "0",
                "submitted_at_ms": now_ms - 2_000,
                "started_at_ms": now_ms - 1_000,
                "state": "running",
                "seq": 1,
            },
        )
        await redis_client.zadd(running_key, {"active-running": now_ms + 5_000})

        with pytest.raises(CoordinationStateLostError, match="coordination state"):
            await limiter.snapshot(model="gpt-5-mini")
    finally:
        await limiter.aclose()
        cursor = 0
        while True:
            cursor, keys = await redis_client.scan(cursor=cursor, match=f"{namespace}:*", count=100)
            if keys:
                await redis_client.delete(*keys)
            if cursor == 0:
                break


@pytest.mark.asyncio
async def test_idle_ttl_must_exceed_active_lease_and_poll_intervals() -> None:
    settings = RedisLimiterSettings(
        namespace=f"erl-idle-ttl-{uuid.uuid4().hex}",
        queued_lease_seconds=1.0,
        running_lease_seconds=1.0,
        heartbeat_interval_seconds=0.05,
        min_poll_seconds=0.2,
        max_poll_seconds=0.2,
    )
    limiter = DistributedRateLimiter.redis_from_url(
        "redis://localhost:6379/15",
        settings=settings,
    )

    try:
        with pytest.raises(
            ValueError,
            match=(
                "idle_ttl_seconds must be greater than "
                "max\\(max_poll_seconds, heartbeat_interval_seconds, "
                "queued_lease_seconds, running_lease_seconds\\)"
            ),
        ):
            await limiter.estimate(
                model="gpt-5-mini",
                limits=ModelLimits(rpm=60, idle_ttl_seconds=0.9),
                estimated_tokens=1,
            )
    finally:
        await limiter.aclose()


@pytest.mark.asyncio
async def test_adaptive_mode_estimates_queue_time_without_explicit_vendor_limits(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
) -> None:
    limiter_one, limiter_two, _, _ = redis_limiters
    limits = ModelLimits()

    first = await limiter_one.acquire(
        model="gpt-5-adaptive-estimate",
        limits=limits,
        estimated_tokens=600,
        job_id="adaptive-estimate-1",
    )
    try:
        estimate = await limiter_two.estimate(
            model="gpt-5-adaptive-estimate",
            limits=limits,
            estimated_tokens=600,
        )

        assert estimate.queue_position == 1
        assert estimate.eta_seconds > 0.0

        snapshot = await limiter_one.snapshot(model="gpt-5-adaptive-estimate")
        assert snapshot.next_request_free_in_seconds > 0.0
    finally:
        await first.complete(CompletionFeedback(output_tokens=600, elapsed_seconds=12.0))


@pytest.mark.asyncio
async def test_adaptive_success_feedback_updates_service_profile_and_reduces_rpm_after_slowdown(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
) -> None:
    limiter_one, _, _, redis_client = redis_limiters
    limits = ModelLimits()
    model = "gpt-5-adaptive-slow"
    state_key = limiter_one._backend._keys(model)[0]

    lease = await limiter_one.acquire(
        model=model,
        limits=limits,
        estimated_tokens=10,
        job_id="adaptive-slow-1",
    )
    initial_rpm = float(await redis_client.hget(state_key, "adaptive_rpm"))

    await lease.complete(CompletionFeedback(output_tokens=10, elapsed_seconds=12.0))

    slowed_rpm = float(await redis_client.hget(state_key, "adaptive_rpm"))
    learned_ms_per_token = float(
        await redis_client.hget(state_key, "adaptive_avg_ms_per_token")
    )
    learned_output_tokens = float(
        await redis_client.hget(state_key, "adaptive_avg_output_tokens")
    )

    assert slowed_rpm < initial_rpm
    assert learned_ms_per_token > 25.0
    assert 10.0 < learned_output_tokens < 256.0


@pytest.mark.asyncio
async def test_adaptive_rate_limit_feedback_reduces_rpm_and_extends_request_clock(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
) -> None:
    limiter_one, _, _, redis_client = redis_limiters
    limits = ModelLimits()
    model = "gpt-5-adaptive-rate-limit"
    state_key = limiter_one._backend._keys(model)[0]

    lease = await limiter_one.acquire(
        model=model,
        limits=limits,
        estimated_tokens=10,
        job_id="adaptive-rate-limit-1",
    )
    before_rpm = float(await redis_client.hget(state_key, "adaptive_rpm"))
    before_next_free_ms = float(await redis_client.hget(state_key, "request_next_free_ms"))

    await lease.complete(
        CompletionFeedback(
            status=CompletionStatus.RATE_LIMITED,
            elapsed_seconds=0.5,
        )
    )

    after_rpm = float(await redis_client.hget(state_key, "adaptive_rpm"))
    after_next_free_ms = float(await redis_client.hget(state_key, "request_next_free_ms"))

    assert after_rpm < before_rpm
    assert after_next_free_ms >= before_next_free_ms
