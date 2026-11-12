from __future__ import annotations

import asyncio
import math
import time
import uuid
from typing import Any

import pytest

import essential_rate_limiter.redis_backend as redis_backend_module
from essential_rate_limiter import (
    AdaptivePolicySettings,
    CompletionFeedback,
    CompletionStatus,
    ConfigurationMismatchError,
    CoordinationStateLostError,
    DistributedRateLimiter,
    ErrorClassification,
    JobResolutionError,
    ModelBusyError,
    ModelLimits,
    RateLimitBackoffSettings,
    RateLimitedRequest,
    RateLimitedRetryExecutor,
    RedisLimiterSettings,
    RetryPolicy,
)
from essential_rate_limiter.redis_backend import RedisBackend


async def _redis_now_ms(redis_client: object) -> int:
    seconds, microseconds = await redis_client.time()
    return (int(seconds) * 1000) + int(microseconds // 1000)


async def _seed_fixed_rpd_backlog(
    limiter: DistributedRateLimiter,
    redis_client: object,
    *,
    model: str,
    limits: ModelLimits,
    queued_jobs: int,
    reset_delay_ms: int = 150,
) -> None:
    namespace = limiter._backend.settings.namespace
    state_key, _, standard_key, queued_lease_key, _ = limiter._backend._keys(model)
    now_ms = await _redis_now_ms(redis_client)
    reset_at_ms = now_ms + reset_delay_ms

    await redis_client.hset(
        state_key,
        mapping={
            "model": model,
            "mode": "fixed",
            "config_signature": limiter._backend._config_signature(limits),
            "idle_ttl_ms": 120_000,
            "rpd": limits.rpd,
            "request_next_free_ms": 0,
            "token_next_free_ms": 0,
            "day_bucket": 1,
            "day_count": limits.rpd,
            "day_reset_at_ms": reset_at_ms,
            "day_next_free_ms": reset_at_ms,
            "queue_seq": queued_jobs,
            "retry_queue_seq": 0,
        },
    )

    for index in range(1, queued_jobs + 1):
        job_id = f"ahead-{index}"
        job_key = f"{namespace}:job:{model}:{job_id}"
        await redis_client.hset(
            job_key,
            mapping={
                "model": model,
                "estimated_tokens": 1,
                "priority": "0",
                "submitted_at_ms": now_ms - 1_000,
                "state": "queued",
                "seq": index,
            },
        )
        await redis_client.zadd(standard_key, {job_id: index})
        await redis_client.zadd(queued_lease_key, {job_id: now_ms + 10_000})
        await redis_client.pexpire(job_key, 120_000)


async def _delete_namespace(redis_client: object, namespace: str) -> None:
    cursor = 0
    while True:
        cursor, keys = await redis_client.scan(cursor=cursor, match=f"{namespace}:*", count=100)
        if keys:
            await redis_client.delete(*keys)
        if cursor == 0:
            return


def _make_fast_adaptive_settings(
    namespace: str,
    **policy_overrides: Any,
) -> RedisLimiterSettings:
    policy_kwargs: dict[str, Any] = {
        "cooldown_after_rate_limit_seconds": 0.2,
        "increase_interval_seconds": 0.05,
        "increase_factor_per_window": 1.2,
        "min_successes_per_window": 1,
        "min_window_tokens": 1,
        "max_upward_step_fraction_per_interval": 0.02,
        "min_upward_step_rpm": 0.5,
    }
    policy_kwargs.update(policy_overrides)
    return RedisLimiterSettings(
        namespace=namespace,
        adaptive_policy=AdaptivePolicySettings(**policy_kwargs),
        rate_limit_backoff=RateLimitBackoffSettings(
            base_seconds=0.05,
            max_seconds=0.5,
            multiplier=2.0,
            decay_step_seconds=1.0,
            min_increase_interval_seconds=0.0,
        ),
    )


def _make_fast_backoff_settings(
    namespace: str,
    **backoff_overrides: Any,
) -> RedisLimiterSettings:
    backoff_kwargs: dict[str, Any] = {
        "base_seconds": 0.05,
        "max_seconds": 0.5,
        "multiplier": 2.0,
        "decay_step_seconds": 1.0,
        "min_increase_interval_seconds": 0.0,
    }
    backoff_kwargs.update(backoff_overrides)
    return RedisLimiterSettings(
        namespace=namespace,
        rate_limit_backoff=RateLimitBackoffSettings(**backoff_kwargs),
    )


def test_rate_limit_backoff_defaults_are_production_ready() -> None:
    settings = RateLimitBackoffSettings()

    assert settings.base_seconds == pytest.approx(10.0)
    assert settings.max_seconds == pytest.approx(60.0)
    assert settings.min_increase_interval_seconds == pytest.approx(10.0)


def test_normalize_redis_url_rewrites_windows_localhost() -> None:
    original_name = redis_backend_module.os.name
    redis_backend_module.os.name = "nt"
    try:
        assert (
            redis_backend_module._normalize_redis_url(
                "redis://user:pass@localhost:6379/15?decode_responses=true"
            )
            == "redis://user:pass@127.0.0.1:6379/15?decode_responses=true"
        )
    finally:
        redis_backend_module.os.name = original_name


def test_normalize_redis_url_leaves_non_windows_urls_unchanged() -> None:
    original_name = redis_backend_module.os.name
    redis_backend_module.os.name = "posix"
    try:
        assert (
            redis_backend_module._normalize_redis_url("redis://localhost:6379/15")
            == "redis://localhost:6379/15"
        )
    finally:
        redis_backend_module.os.name = original_name


@pytest.mark.asyncio
async def test_redis_from_url_explicit_namespace_overrides_settings_namespace() -> None:
    limiter = DistributedRateLimiter.redis_from_url(
        "redis://localhost:6379/15",
        settings=RedisLimiterSettings(namespace="settings-namespace", busy_threshold_seconds=12.0),
        namespace="explicit-namespace",
    )

    try:
        assert limiter._backend.settings.namespace == "explicit-namespace"
        assert limiter._backend.settings.busy_threshold_seconds == pytest.approx(12.0)
    finally:
        await limiter.aclose()


@pytest.mark.parametrize(
    ("rpd", "expected_exception", "message"),
    [
        pytest.param(1.5, TypeError, "rpd must be an integer", id="fractional-float"),
        pytest.param(float("inf"), TypeError, "rpd must be an integer", id="infinite-float"),
        pytest.param("3", TypeError, "rpd must be an integer", id="string"),
        pytest.param(True, TypeError, "rpd must be an integer", id="bool"),
        pytest.param(0, ValueError, "rpd must be > 0", id="zero"),
    ],
)
def test_model_limits_reject_invalid_rpd_values(
    rpd: object,
    expected_exception: type[Exception],
    message: str,
) -> None:
    with pytest.raises(expected_exception, match=message):
        ModelLimits(rpd=rpd)  # type: ignore[arg-type]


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
    second = await limiter_one.acquire(
        model="gpt-5-mini",
        limits=limits,
        estimated_tokens=1,
        job_id="rpd-2",
    )

    try:
        with pytest.raises(ModelBusyError) as exc_info:
            await limiter_two.acquire(
                model="gpt-5-mini",
                limits=limits,
                estimated_tokens=1,
                busy_threshold_seconds=1_800,
                job_id="rpd-3",
            )

        assert exc_info.value.eta_seconds > 1_800
    finally:
        await first.release()
        await second.release()


@pytest.mark.asyncio
async def test_busy_rejection_does_not_apply_shared_backoff_or_request_clock(
    redis_client: object,
) -> None:
    namespace = f"erl-busy-backoff-{uuid.uuid4().hex}"
    settings = _make_fast_backoff_settings(namespace)
    backend = RedisBackend.from_url("redis://localhost:6379/15", settings=settings)
    limiter = DistributedRateLimiter(backend)
    limits = ModelLimits(rpd=1)
    model = "gpt-5-busy-backoff"
    state_key = backend._keys(model)[0]

    try:
        seed = await limiter.acquire(
            model=model,
            limits=limits,
            estimated_tokens=1,
            job_id="busy-backoff-seed",
        )

        try:
            before_request_next_free_ms = int(
                await redis_client.hget(state_key, "request_next_free_ms")
            )

            with pytest.raises(ModelBusyError):
                await limiter.acquire(
                    model=model,
                    limits=limits,
                    estimated_tokens=1,
                    busy_threshold_seconds=1.0,
                    job_id="busy-backoff-1",
                )

            first_penalty_ms = await redis_client.hget(state_key, "busy_backoff_last_penalty_ms")
            first_until_ms = await redis_client.hget(state_key, "busy_backoff_until_ms")
            first_level = await redis_client.hget(state_key, "busy_backoff_level")
            request_next_free_ms = int(await redis_client.hget(state_key, "request_next_free_ms"))

            with pytest.raises(ModelBusyError):
                await limiter.acquire(
                    model=model,
                    limits=limits,
                    estimated_tokens=1,
                    busy_threshold_seconds=1.0,
                    job_id="busy-backoff-2",
                )

            second_penalty_ms = await redis_client.hget(state_key, "busy_backoff_last_penalty_ms")
            second_until_ms = await redis_client.hget(state_key, "busy_backoff_until_ms")
            second_level = await redis_client.hget(state_key, "busy_backoff_level")

            assert first_penalty_ms is None
            assert first_until_ms is None
            assert first_level is None
            assert request_next_free_ms == before_request_next_free_ms
            assert second_penalty_ms is None
            assert second_until_ms is None
            assert second_level is None
        finally:
            await seed.release()
    finally:
        await limiter.aclose()
        await _delete_namespace(redis_client, namespace)


@pytest.mark.asyncio
async def test_rpd_queue_waits_for_next_reset_when_eta_is_within_threshold(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
) -> None:
    limiter_one, _, _, redis_client = redis_limiters
    limits = ModelLimits(rpd=1)
    model = "gpt-5-rpd-reset-wait"
    state_key = limiter_one._backend._keys(model)[0]
    now_ms = await _redis_now_ms(redis_client)
    reset_at_ms = now_ms + 150

    await redis_client.hset(
        state_key,
        mapping={
            "model": model,
            "config_signature": limiter_one._backend._config_signature(limits),
            "idle_ttl_ms": 60_000,
            "rpd": 1,
            "request_next_free_ms": 0,
            "token_next_free_ms": 0,
            "day_bucket": 1,
            "day_count": 1,
            "day_reset_at_ms": reset_at_ms,
            "day_next_free_ms": reset_at_ms,
            "queue_seq": 0,
        },
    )

    started_at = time.perf_counter()
    lease = await limiter_one.acquire(
        model=model,
        limits=limits,
        estimated_tokens=1,
        busy_threshold_seconds=1.0,
        job_id="rpd-reset-job",
    )
    elapsed_seconds = time.perf_counter() - started_at

    try:
        assert elapsed_seconds >= 0.1
        assert lease.waited_seconds >= 0.1
    finally:
        await lease.release()


@pytest.mark.asyncio
async def test_rpd_only_backlog_spans_multiple_days_for_estimate_and_busy_rejection(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
) -> None:
    limiter_one, limiter_two, _, redis_client = redis_limiters
    limits = ModelLimits(rpd=1, idle_ttl_seconds=120.0)
    model = "gpt-5-rpd-multiday-backlog"

    await _seed_fixed_rpd_backlog(
        limiter_one,
        redis_client,
        model=model,
        limits=limits,
        queued_jobs=2,
    )

    estimate = await limiter_two.estimate(
        model=model,
        limits=limits,
        estimated_tokens=1,
        busy_threshold_seconds=300_000.0,
    )

    assert estimate.queue_position == 3
    assert estimate.eta_seconds > 172_799.0

    with pytest.raises(ModelBusyError) as exc_info:
        await limiter_two.acquire(
            model=model,
            limits=limits,
            estimated_tokens=1,
            busy_threshold_seconds=1.0,
            job_id="rpd-multiday-caller",
        )

    assert exc_info.value.queue_position == 3
    assert exc_info.value.eta_seconds > 1.0


@pytest.mark.asyncio
async def test_stats_accounts_for_multi_day_rpd_only_backlog(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
) -> None:
    limiter_one, _, _, redis_client = redis_limiters
    limits = ModelLimits(rpd=1, idle_ttl_seconds=120.0)
    model = "gpt-5-rpd-multiday-stats"

    await _seed_fixed_rpd_backlog(
        limiter_one,
        redis_client,
        model=model,
        limits=limits,
        queued_jobs=2,
    )

    estimate, snapshot = await limiter_one.stats(
        model=model,
        limits=limits,
        estimated_tokens=1,
        busy_threshold_seconds=300_000.0,
    )

    assert snapshot.standard_depth == 2
    assert estimate.queue_position == 3
    assert estimate.eta_seconds > 172_799.0


@pytest.mark.asyncio
async def test_acquire_cancellation_removes_queued_job_immediately(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
) -> None:
    limiter_one, limiter_two, namespace, redis_client = redis_limiters
    limits = ModelLimits(rpm=1, tpm=1_000_000)
    _, _, standard_key, queued_lease_key, _ = limiter_one._backend._keys("gpt-5-mini")
    job_key = f"{namespace}:job:gpt-5-mini:queued-cancel"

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
    assert f"{namespace}:job:gpt-5-mini:cleanup-target" in keys_before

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
                "config_signature": backend._config_signature(old_limits),
                "idle_ttl_ms": 60_000,
                "request_next_free_ms": 0,
                "token_next_free_ms": 0,
                "day_next_free_ms": 0,
                "queue_seq": 3,
            },
        )
        for index in range(1, 4):
            await redis_client.hset(
                f"{namespace}:job:gpt-5-mini:stale-running-{index}",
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
            assert (
                await redis_client.exists(f"{namespace}:job:gpt-5-mini:stale-running-{index}") == 0
            )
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
                "config_signature": backend._config_signature(limits),
                "request_next_free_ms": 0,
                "token_next_free_ms": 0,
                "day_next_free_ms": 0,
                "queue_seq": 1,
            },
        )
        await redis_client.hset(
            f"{namespace}:job:gpt-5-mini:stale-head",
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
        assert await redis_client.exists(f"{namespace}:job:gpt-5-mini:stale-head") == 0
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
                "config_signature": backend._config_signature(limits),
                "idle_ttl_ms": 60_000,
                "request_next_free_ms": 0,
                "token_next_free_ms": 0,
                "day_next_free_ms": 0,
                "queue_seq": 3,
            },
        )
        for index in range(1, 4):
            await redis_client.hset(
                f"{namespace}:job:gpt-5-mini:stale-{index}",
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
        assert await redis_client.exists(f"{namespace}:job:gpt-5-mini:stale-3") == 0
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
            f"{namespace}:job:gpt-5-mini:queued-job",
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

        await redis_client.sadd(f"{namespace}:job:index:queued-job", "gpt-5-mini")
        released = await limiter.release("queued-job")

        assert released is True
        assert await redis_client.exists(f"{namespace}:job:gpt-5-mini:queued-job") == 0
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
                "config_signature": backend._config_signature(limits),
                "idle_ttl_ms": 60_000,
                "request_next_free_ms": 0,
                "token_next_free_ms": 0,
                "day_next_free_ms": 0,
                "queue_seq": 3,
            },
        )
        for index in range(1, 4):
            await redis_client.hset(
                f"{namespace}:job:gpt-5-mini:queued-{index}",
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
                f"{namespace}:job:gpt-5-mini:running-{index}",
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
async def test_snapshot_uses_dedicated_script_without_cleanup_or_client_pipeline(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    limiter_one, _, _, _ = redis_limiters
    limits = ModelLimits(rpm=60, tpm=1_000_000)
    lease = await limiter_one.acquire(
        model="gpt-5-mini",
        limits=limits,
        estimated_tokens=1,
        job_id="snapshot-fast-path",
    )

    async def _unexpected_cleanup(*args: object, **kwargs: object) -> list[object]:
        del args, kwargs
        raise AssertionError("snapshot should not call cleanup script")

    def _unexpected_pipeline(*args: object, **kwargs: object) -> object:
        del args, kwargs
        raise AssertionError("snapshot should not build a client pipeline")

    monkeypatch.setattr(limiter_one._backend, "_cleanup_script", _unexpected_cleanup)
    monkeypatch.setattr(limiter_one._backend._client, "pipeline", _unexpected_pipeline)

    try:
        snapshot = await limiter_one.snapshot(model="gpt-5-mini")
    finally:
        await lease.release()

    assert snapshot.running_count == 1
    assert snapshot.next_request_free_in_seconds > 0.0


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
async def test_stats_uses_snapshot_based_monitoring_without_exact_estimate_script(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    limiter_one, _, _, _ = redis_limiters
    limits = ModelLimits(rpm=60, tpm=1_000_000)

    lease = await limiter_one.acquire(
        model="gpt-5-mini",
        limits=limits,
        estimated_tokens=1,
        job_id="stats-snapshot-path",
    )

    async def _unexpected_estimate_once(**kwargs: object) -> list[object]:
        del kwargs
        raise AssertionError("stats() should not call the exact estimate script")

    monkeypatch.setattr(limiter_one._backend, "_estimate_once", _unexpected_estimate_once)

    try:
        estimate, snapshot = await limiter_one.stats(
            model="gpt-5-mini",
            limits=limits,
            estimated_tokens=1,
        )
    finally:
        await lease.release()

    assert snapshot.running_count == 1
    assert estimate.queue_position == 1
    assert estimate.eta_seconds > 0.0


@pytest.mark.asyncio
async def test_stats_uses_single_snapshot_payload_without_follow_up_state_read(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    limiter_one, _, _, _ = redis_limiters
    limits = ModelLimits()
    backend = limiter_one._backend
    hgetall_calls = 0

    async def _mutating_snapshot_script(
        *, keys: list[str], args: list[str], client: object
    ) -> list[object]:
        del keys, args, client
        return [
            "snapshot",
            1_000_000,
            0,
            1,
            0,
            0,
            0,
            0,
            "adaptive",
            0,
            0,
            30.0,
            24.0,
            25.0,
            256.0,
            1_086_400,
            1_005_000,
            1_000_100,
            8,
            3,
            1,
            0,
            4096,
            500,
            1_000_050,
            1_000_000,
            999_000,
            "rate_limited",
            1.5,
            1_003_000,
            2_000,
            77,
        ]

    async def _unexpected_hgetall(*args: object, **kwargs: object) -> dict[str, object]:
        del args, kwargs
        nonlocal hgetall_calls
        hgetall_calls += 1
        return {
            "adaptive_rpm": "2",
            "adaptive_avg_ms_per_token": "1000",
            "adaptive_avg_service_tokens": "1000",
        }

    monkeypatch.setattr(backend, "_snapshot_script", _mutating_snapshot_script)
    monkeypatch.setattr(backend._client, "hgetall", _unexpected_hgetall)

    estimate, snapshot = await limiter_one.stats(
        model="gpt-5-mini",
        limits=limits,
        estimated_tokens=1,
    )

    assert hgetall_calls == 0
    assert snapshot.priority_depth == 0
    assert snapshot.standard_depth == 1
    assert snapshot.adaptive_target_rpm == pytest.approx(30.0)
    assert snapshot.adaptive_effective_rpm == pytest.approx(24.0)
    assert snapshot.adaptive_cooldown_remaining_seconds == pytest.approx(5.0)
    assert snapshot.adaptive_window_successes == 8
    assert snapshot.adaptive_window_constrained_successes == 3
    assert snapshot.adaptive_window_rate_limits == 1
    assert snapshot.adaptive_window_slowdowns == 0
    assert snapshot.adaptive_last_transition_reason == "rate_limited"
    assert snapshot.rate_limit_backoff_level == pytest.approx(1.5)
    assert snapshot.rate_limit_backoff_remaining_seconds == pytest.approx(3.0)
    assert snapshot.rate_limit_backoff_last_penalty_seconds == pytest.approx(2.0)
    assert estimate.queue_position == 2
    assert estimate.eta_seconds == pytest.approx(2.5)


@pytest.mark.asyncio
async def test_cleanup_model_returns_script_snapshot_without_follow_up_snapshot_read(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    limiter_one, _, namespace, redis_client = redis_limiters
    limits = ModelLimits(rpm=60, tpm=1_000_000)
    backend = limiter_one._backend
    _, _, standard_key, queued_lease_key, running_key = backend._keys("gpt-5-mini")
    now_ms = await _redis_now_ms(redis_client)

    lease = await limiter_one.acquire(
        model="gpt-5-mini",
        limits=limits,
        estimated_tokens=1,
        job_id="cleanup-live-running",
    )

    await redis_client.hset(
        f"{namespace}:job:gpt-5-mini:cleanup-expired-queued",
        mapping={
            "model": "gpt-5-mini",
            "estimated_tokens": 1,
            "priority": "0",
            "submitted_at_ms": now_ms - 1000,
            "state": "queued",
            "seq": 999,
        },
    )
    await redis_client.zadd(standard_key, {"cleanup-expired-queued": 999})
    await redis_client.zadd(queued_lease_key, {"cleanup-expired-queued": now_ms - 1})
    await redis_client.expire(f"{namespace}:job:gpt-5-mini:cleanup-expired-queued", 60)

    async def _unexpected_snapshot_once(*, model: str) -> list[object]:
        raise AssertionError(f"cleanup_model should not call snapshot after cleanup for {model}")

    monkeypatch.setattr(backend, "_snapshot_once", _unexpected_snapshot_once)

    try:
        snapshot = await limiter_one.cleanup_model(model="gpt-5-mini", limits=limits)
        assert snapshot.priority_depth == 0
        assert snapshot.standard_depth == 0
        assert snapshot.running_count == 1
        assert snapshot.next_request_free_in_seconds > 0.0
        assert await redis_client.zcard(standard_key) == 0
        assert await redis_client.zcard(queued_lease_key) == 0
        assert await redis_client.zcard(running_key) == 1
    finally:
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
            "config_signature": limiter_one._backend._config_signature(old_limits),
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
    assert await redis_client.exists(f"{namespace}:job:model-a:wrong-model-release") == 0
    assert await redis_client.zrange(limiter_one._backend._keys("model-a")[4], 0, -1) == []
    assert await redis_client.zrange(limiter_one._backend._keys("model-b")[4], 0, -1) == []


@pytest.mark.asyncio
async def test_same_job_id_can_be_reused_across_models_when_model_is_provided(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
) -> None:
    limiter_one, _, namespace, redis_client = redis_limiters
    limits = ModelLimits(rpm=60)

    await limiter_one.acquire(
        model="model-a",
        limits=limits,
        estimated_tokens=1,
        job_id="shared-job-id",
    )
    await limiter_one.acquire(
        model="model-b",
        limits=limits,
        estimated_tokens=1,
        job_id="shared-job-id",
    )

    assert await redis_client.exists(f"{namespace}:job:model-a:shared-job-id") == 1
    assert await redis_client.exists(f"{namespace}:job:model-b:shared-job-id") == 1

    with pytest.raises(JobResolutionError):
        await limiter_one.release("shared-job-id")

    assert await limiter_one.release("shared-job-id", model="model-a") is True
    assert await limiter_one.release("shared-job-id", model="model-b") is True
    assert await redis_client.exists(f"{namespace}:job:index:shared-job-id") == 0


@pytest.mark.asyncio
async def test_release_returns_false_for_missing_job(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
) -> None:
    limiter_one, _, _, _ = redis_limiters

    assert await limiter_one.release("missing-release-job") is False
    assert await limiter_one.release("missing-release-job", model="model-a") is False


@pytest.mark.asyncio
async def test_release_skips_model_lookup_when_caller_passes_correct_model(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    limiter_one, _, _, _ = redis_limiters
    limits = ModelLimits(rpm=60)

    await limiter_one.acquire(
        model="model-a",
        limits=limits,
        estimated_tokens=1,
        job_id="correct-model-release",
    )

    async def _unexpected_lookup(job_id: str) -> str | None:
        raise AssertionError(f"unexpected model lookup for {job_id}")

    monkeypatch.setattr(limiter_one._backend, "_find_model_for_job", _unexpected_lookup)

    assert await limiter_one.release("correct-model-release", model="model-a") is True


@pytest.mark.asyncio
async def test_complete_skips_model_lookup_when_caller_passes_correct_model(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    limiter_one, _, _, _ = redis_limiters
    limits = ModelLimits()
    lease = await limiter_one.acquire(
        model="model-a",
        limits=limits,
        estimated_tokens=10,
        job_id="correct-model-complete",
    )

    async def _unexpected_lookup(job_id: str) -> str | None:
        raise AssertionError(f"unexpected model lookup for {job_id}")

    monkeypatch.setattr(limiter_one._backend, "_find_model_for_job", _unexpected_lookup)

    assert await lease.complete(CompletionFeedback(output_tokens=10, elapsed_seconds=1.0)) is True


@pytest.mark.asyncio
async def test_complete_returns_false_for_missing_job(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
) -> None:
    limiter_one, _, _, _ = redis_limiters

    assert await limiter_one.complete("missing-complete-job") is False
    assert await limiter_one.complete("missing-complete-job", model="model-a") is False


@pytest.mark.asyncio
async def test_fixed_complete_extends_token_clock_when_actual_total_exceeds_estimate(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
) -> None:
    limiter_one, _, _, redis_client = redis_limiters
    limits = ModelLimits(tpm=600)
    model = "fixed-token-overrun"
    state_key = limiter_one._backend._keys(model)[0]

    lease = await limiter_one.acquire(
        model=model,
        limits=limits,
        estimated_tokens=10,
        job_id="fixed-token-overrun-1",
    )
    before_complete_ms = int(await redis_client.hget(state_key, "token_next_free_ms"))

    try:
        await lease.complete(CompletionFeedback(total_tokens=25, elapsed_seconds=1.0))
        after_complete_ms = int(await redis_client.hget(state_key, "token_next_free_ms"))
        assert after_complete_ms >= before_complete_ms + 1_400
    except Exception:
        await lease.release()
        raise


@pytest.mark.asyncio
async def test_fixed_complete_refunds_token_clock_when_actual_total_is_lower_than_estimate(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
) -> None:
    limiter_one, _, _, redis_client = redis_limiters
    limits = ModelLimits(tpm=600)
    model = "fixed-token-refund"
    state_key = limiter_one._backend._keys(model)[0]

    lease = await limiter_one.acquire(
        model=model,
        limits=limits,
        estimated_tokens=25,
        job_id="fixed-token-refund-1",
    )
    before_complete_ms = int(await redis_client.hget(state_key, "token_next_free_ms"))

    try:
        await lease.complete(CompletionFeedback(total_tokens=10, elapsed_seconds=1.0))
        after_complete_ms = int(await redis_client.hget(state_key, "token_next_free_ms"))
        assert after_complete_ms <= before_complete_ms - 1_400
    except Exception:
        await lease.release()
        raise


@pytest.mark.asyncio
async def test_fixed_complete_does_not_refund_token_clock_for_zero_total_tokens(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
) -> None:
    limiter_one, _, _, redis_client = redis_limiters
    limits = ModelLimits(tpm=600)
    model = "fixed-token-zero-total"
    state_key = limiter_one._backend._keys(model)[0]

    lease = await limiter_one.acquire(
        model=model,
        limits=limits,
        estimated_tokens=25,
        job_id="fixed-token-zero-total-1",
    )
    before_complete_ms = int(await redis_client.hget(state_key, "token_next_free_ms"))

    try:
        await lease.complete(CompletionFeedback(total_tokens=0, elapsed_seconds=1.0))
        after_complete_ms = int(await redis_client.hget(state_key, "token_next_free_ms"))
        assert after_complete_ms == before_complete_ms
    except Exception:
        await lease.release()
        raise


@pytest.mark.asyncio
async def test_heartbeat_uses_cached_idle_ttl_without_extra_model_reads(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    limiter_one, _, _, _ = redis_limiters
    limits = ModelLimits(rpm=60)
    lease = await limiter_one.acquire(
        model="model-a",
        limits=limits,
        estimated_tokens=1,
        job_id="correct-model-heartbeat",
    )

    assert lease._idle_ttl_ms is not None

    async def _unexpected_lookup(job_id: str) -> str | None:
        raise AssertionError(f"unexpected model lookup for {job_id}")

    async def _unexpected_idle_ttl_lookup(
        model: str,
        *,
        default_ms: int | None = None,
    ) -> int:
        del default_ms
        raise AssertionError(f"unexpected idle ttl lookup for {model}")

    monkeypatch.setattr(limiter_one._backend, "_find_model_for_job", _unexpected_lookup)
    monkeypatch.setattr(
        limiter_one._backend,
        "_model_idle_ttl_ms",
        _unexpected_idle_ttl_lookup,
    )

    try:
        assert (
            await limiter_one._backend.heartbeat(
                lease.job_id,
                model="model-a",
                idle_ttl_ms=lease._idle_ttl_ms,
            )
            is True
        )
    finally:
        await lease.release()


@pytest.mark.asyncio
async def test_heartbeat_returns_false_for_missing_job(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
) -> None:
    limiter_one, _, _, _ = redis_limiters

    assert await limiter_one._backend.heartbeat("missing-heartbeat-job") is False
    assert await limiter_one._backend.heartbeat("missing-heartbeat-job", model="model-a") is False


@pytest.mark.asyncio
async def test_release_raises_job_resolution_error_lookup_fails_after_missing_model_mismatch(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    limiter_one, _, _, _ = redis_limiters
    limits = ModelLimits(rpm=60)

    lease = await limiter_one.acquire(
        model="model-a",
        limits=limits,
        estimated_tokens=1,
        job_id="release-resolution-error",
    )

    async def _failing_lookup(job_id: str) -> tuple[str, ...]:
        raise RuntimeError(f"lookup failed for {job_id}")

    monkeypatch.setattr(limiter_one._backend, "_find_models_for_job", _failing_lookup)

    try:
        with pytest.raises(JobResolutionError):
            await limiter_one.release("release-resolution-error", model="model-b")
    finally:
        await lease.release()


@pytest.mark.asyncio
async def test_complete_raises_job_resolution_error_when_mismatch_cannot_be_verified(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    limiter_one, _, _, _ = redis_limiters
    limits = ModelLimits()
    lease = await limiter_one.acquire(
        model="model-a",
        limits=limits,
        estimated_tokens=10,
        job_id="complete-resolution-error",
    )

    async def _find_other_model(job_id: str) -> str | None:
        del job_id
        return "model-a"

    async def _missing_complete_for_model(
        *,
        job_id: str,
        model: str,
        feedback: CompletionFeedback | None,
    ) -> list[Any]:
        del job_id, feedback
        if model == "model-b":
            return ["model_mismatch"]
        return ["missing"]

    monkeypatch.setattr(limiter_one._backend, "_find_model_for_job", _find_other_model)
    monkeypatch.setattr(limiter_one._backend, "_complete_for_model", _missing_complete_for_model)

    try:
        with pytest.raises(JobResolutionError):
            await limiter_one.complete(
                "complete-resolution-error",
                model="model-b",
                feedback=CompletionFeedback(elapsed_seconds=1.0),
            )
    finally:
        await lease.release()


@pytest.mark.asyncio
async def test_heartbeat_raises_job_resolution_error_when_mismatch_cannot_be_verified(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    limiter_one, _, _, _ = redis_limiters
    limits = ModelLimits(rpm=60)
    lease = await limiter_one.acquire(
        model="model-a",
        limits=limits,
        estimated_tokens=1,
        job_id="heartbeat-resolution-error",
    )

    async def _find_other_model(job_id: str) -> str | None:
        del job_id
        return "model-a"

    async def _missing_heartbeat_for_model(
        *, job_id: str, model: str, idle_ttl_ms: int
    ) -> list[Any]:
        del job_id, idle_ttl_ms
        if model == "model-b":
            return ["model_mismatch"]
        return ["missing"]

    monkeypatch.setattr(limiter_one._backend, "_find_model_for_job", _find_other_model)
    monkeypatch.setattr(limiter_one._backend, "_heartbeat_for_model", _missing_heartbeat_for_model)

    try:
        with pytest.raises(JobResolutionError):
            assert lease._idle_ttl_ms is not None
            await limiter_one._backend.heartbeat(
                "heartbeat-resolution-error",
                model="model-b",
                idle_ttl_ms=lease._idle_ttl_ms,
            )
    finally:
        await lease.release()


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
            f"{namespace}:job:gpt-5-mini:active-running",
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
            f"{namespace}:job:gpt-5-mini:active-running",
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
            f"{namespace}:job:gpt-5-mini:active-running",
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
async def test_busy_threshold_must_be_finite_for_estimate_and_stats() -> None:
    limiter = DistributedRateLimiter.redis_from_url(
        "redis://localhost:6379/15",
        namespace=f"erl-finite-busy-threshold-{uuid.uuid4().hex}",
    )

    try:
        with pytest.raises(ValueError, match="busy_threshold_seconds must be finite"):
            await limiter.estimate(
                model="gpt-5-mini",
                limits=ModelLimits(rpm=60),
                estimated_tokens=1,
                busy_threshold_seconds=float("nan"),
            )

        with pytest.raises(ValueError, match="busy_threshold_seconds must be finite"):
            await limiter.stats(
                model="gpt-5-adaptive-estimate",
                limits=ModelLimits(),
                estimated_tokens=1,
                busy_threshold_seconds=float("inf"),
            )
    finally:
        await limiter.aclose()


@pytest.mark.asyncio
async def test_acquire_timeout_must_be_finite_and_nonnegative() -> None:
    limiter = DistributedRateLimiter.redis_from_url(
        "redis://localhost:6379/15",
        namespace=f"erl-finite-timeout-{uuid.uuid4().hex}",
    )

    try:
        with pytest.raises(ValueError, match="timeout must be finite"):
            await limiter.acquire(
                model="gpt-5-mini",
                limits=ModelLimits(),
                estimated_tokens=1,
                timeout=float("nan"),
                job_id="non-finite-timeout",
            )

        with pytest.raises(ValueError, match="timeout must be >= 0"):
            await limiter.acquire(
                model="gpt-5-mini",
                limits=ModelLimits(rpm=600),
                estimated_tokens=1,
                timeout=-1.0,
                job_id="negative-timeout",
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
async def test_adaptive_expected_duration_is_capped_by_learned_service_tokens(
    redis_client: object,
) -> None:
    namespace = f"erl-adaptive-expected-duration-cap-{uuid.uuid4().hex}"
    settings = _make_fast_adaptive_settings(
        namespace,
        initial_rpm=12.0,
        min_rpm=12.0,
        max_rpm=12.0,
        default_ms_per_token=25.0,
        default_service_tokens=256.0,
        min_service_seconds=0.1,
        min_successes_per_window=100,
        min_window_tokens=1_000_000,
    )
    backend = RedisBackend.from_url("redis://localhost:6379/15", settings=settings)
    limiter = DistributedRateLimiter(backend)
    model = "gpt-5-adaptive-expected-duration-cap"
    job_id = "adaptive-expected-duration-cap-1"
    job_key = f"{namespace}:job:{model}:{job_id}"

    try:
        lease = await limiter.acquire(
            model=model,
            limits=ModelLimits(),
            estimated_tokens=5_131,
            job_id=job_id,
        )

        expected_duration_ms = int(await redis_client.hget(job_key, "expected_duration_ms"))

        assert expected_duration_ms == math.ceil(25.0 * 256.0)

        await lease.complete(CompletionFeedback(total_tokens=40, elapsed_seconds=0.5))
    finally:
        await limiter.aclose()
        await _delete_namespace(redis_client, namespace)


@pytest.mark.asyncio
async def test_adaptive_running_expected_index_tracks_running_jobs(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
    redis_client: object,
) -> None:
    limiter_one, _, _, _ = redis_limiters
    limits = ModelLimits()
    model = "gpt-5-adaptive-running-index"
    running_expected_key = limiter_one._backend._running_expected_key(model)

    lease = await limiter_one.acquire(
        model=model,
        limits=limits,
        estimated_tokens=10,
        job_id="adaptive-running-index-1",
    )

    assert await redis_client.zrange(running_expected_key, 0, -1) == [lease.job_id]

    await lease.complete(CompletionFeedback(output_tokens=10, elapsed_seconds=0.5))

    assert await redis_client.zrange(running_expected_key, 0, -1) == []


@pytest.mark.asyncio
async def test_adaptive_running_heartbeat_extends_overdue_expected_finish(
    redis_client: object,
) -> None:
    namespace = f"erl-adaptive-running-heartbeat-{uuid.uuid4().hex}"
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
    model = "gpt-5-adaptive-heartbeat-extension"
    limits = ModelLimits(idle_ttl_seconds=1.2)
    running_expected_key = backend._running_expected_key(model)
    job_key = f"{namespace}:job:{model}:adaptive-heartbeat-extension-1"

    try:
        lease = await limiter.acquire(
            model=model,
            limits=limits,
            estimated_tokens=1,
            job_id="adaptive-heartbeat-extension-1",
        )
        await lease._stop_heartbeat_task()

        overdue_expected_finish_ms = (await _redis_now_ms(redis_client)) - 50
        await redis_client.hset(job_key, mapping={"expected_finish_ms": overdue_expected_finish_ms})
        await redis_client.zadd(running_expected_key, {lease.job_id: overdue_expected_finish_ms})

        initial_expected_finish_ms = float(
            await redis_client.zscore(running_expected_key, lease.job_id)
        )

        assert lease._idle_ttl_ms is not None
        assert (
            await backend.heartbeat(
                lease.job_id,
                model=model,
                idle_ttl_ms=lease._idle_ttl_ms,
            )
            is True
        )

        refreshed_expected_finish_ms = float(
            await redis_client.zscore(running_expected_key, lease.job_id)
        )

        assert refreshed_expected_finish_ms > initial_expected_finish_ms
        assert refreshed_expected_finish_ms > await _redis_now_ms(redis_client)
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
        estimated_tokens=200,
        job_id="adaptive-slow-1",
    )
    initial_target_rpm = float(await redis_client.hget(state_key, "adaptive_target_rpm"))
    initial_effective_rpm = float(await redis_client.hget(state_key, "adaptive_effective_rpm"))

    await lease.complete(
        CompletionFeedback(total_tokens=200, output_tokens=10, elapsed_seconds=12.0)
    )

    slowed_target_rpm = float(await redis_client.hget(state_key, "adaptive_target_rpm"))
    slowed_effective_rpm = float(await redis_client.hget(state_key, "adaptive_effective_rpm"))
    cooldown_until_ms = int(await redis_client.hget(state_key, "adaptive_cooldown_until_ms"))
    learned_ms_per_token = float(await redis_client.hget(state_key, "adaptive_avg_ms_per_token"))
    learned_service_tokens = float(
        await redis_client.hget(state_key, "adaptive_avg_service_tokens")
    )

    assert slowed_target_rpm < initial_target_rpm
    assert slowed_effective_rpm < initial_effective_rpm
    assert cooldown_until_ms > 0
    assert learned_ms_per_token > 25.0
    assert learned_ms_per_token < 100.0
    assert 150.0 < learned_service_tokens < 256.0


@pytest.mark.asyncio
async def test_adaptive_success_without_token_counts_uses_estimated_tokens_for_learning(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
) -> None:
    limiter_one, _, _, redis_client = redis_limiters
    limits = ModelLimits()
    model = "gpt-5-adaptive-partial-feedback"
    state_key = limiter_one._backend._keys(model)[0]

    lease = await limiter_one.acquire(
        model=model,
        limits=limits,
        estimated_tokens=10,
        job_id="adaptive-partial-feedback-1",
    )
    before_target_rpm = float(await redis_client.hget(state_key, "adaptive_target_rpm"))
    before_effective_rpm = float(await redis_client.hget(state_key, "adaptive_effective_rpm"))
    before_ms_per_token = float(await redis_client.hget(state_key, "adaptive_avg_ms_per_token"))
    before_service_tokens = float(await redis_client.hget(state_key, "adaptive_avg_service_tokens"))

    await lease.complete(CompletionFeedback(elapsed_seconds=0.1))

    after_target_rpm = float(await redis_client.hget(state_key, "adaptive_target_rpm"))
    after_effective_rpm = float(await redis_client.hget(state_key, "adaptive_effective_rpm"))
    after_ms_per_token = float(await redis_client.hget(state_key, "adaptive_avg_ms_per_token"))
    after_service_tokens = float(await redis_client.hget(state_key, "adaptive_avg_service_tokens"))

    assert after_target_rpm == pytest.approx(before_target_rpm)
    assert after_effective_rpm == pytest.approx(before_effective_rpm)
    assert after_ms_per_token < before_ms_per_token
    assert after_service_tokens < before_service_tokens


@pytest.mark.asyncio
async def test_adaptive_mode_learns_service_time_without_unpressured_promotion(
    redis_client: object,
) -> None:
    namespace = f"erl-adaptive-subsecond-{uuid.uuid4().hex}"
    settings = _make_fast_adaptive_settings(namespace)
    backend = RedisBackend.from_url(
        "redis://localhost:6379/15",
        settings=settings,
    )
    limiter = DistributedRateLimiter(backend)
    limits = ModelLimits()
    model = "gpt-5-adaptive-subsecond"
    state_key = backend._keys(model)[0]

    try:
        for attempt in range(4):
            lease = await limiter.acquire(
                model=model,
                limits=limits,
                estimated_tokens=10,
                job_id=f"adaptive-subsecond-{attempt + 1}",
            )
            if attempt == 0:
                initial_effective_rpm = float(
                    await redis_client.hget(state_key, "adaptive_effective_rpm")
                )

            await lease.complete(CompletionFeedback(total_tokens=10, elapsed_seconds=0.2))
            await redis_client.hset(state_key, mapping={"request_next_free_ms": 0})
            await asyncio.sleep(0.06)
            await limiter.snapshot(model=model)

        learned_target_rpm = float(await redis_client.hget(state_key, "adaptive_target_rpm"))
        learned_effective_rpm = float(await redis_client.hget(state_key, "adaptive_effective_rpm"))
        learned_ms_per_token = float(
            await redis_client.hget(state_key, "adaptive_avg_ms_per_token")
        )
        learned_service_tokens = float(
            await redis_client.hget(state_key, "adaptive_avg_service_tokens")
        )
        learned_job_duration_seconds = (learned_ms_per_token * learned_service_tokens) / 1000.0
        initial_job_duration_seconds = (
            settings.adaptive_policy.default_ms_per_token
            * settings.adaptive_policy.default_service_tokens
        ) / 1000.0

        assert initial_effective_rpm == pytest.approx(12.0)
        assert learned_target_rpm == initial_effective_rpm
        assert learned_effective_rpm == initial_effective_rpm
        assert learned_ms_per_token < settings.adaptive_policy.default_ms_per_token
        assert learned_service_tokens < settings.adaptive_policy.default_service_tokens
        assert learned_job_duration_seconds < initial_job_duration_seconds
        assert learned_job_duration_seconds >= settings.adaptive_policy.min_service_seconds
    finally:
        await limiter.aclose()
        await _delete_namespace(redis_client, namespace)


@pytest.mark.asyncio
async def test_adaptive_success_with_zero_elapsed_keeps_ms_per_token_stable(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
) -> None:
    limiter_one, _, _, redis_client = redis_limiters
    limits = ModelLimits()
    model = "gpt-5-adaptive-zero-elapsed"
    state_key = limiter_one._backend._keys(model)[0]

    lease = await limiter_one.acquire(
        model=model,
        limits=limits,
        estimated_tokens=10,
        job_id="adaptive-zero-elapsed-1",
    )
    before_target_rpm = float(await redis_client.hget(state_key, "adaptive_target_rpm"))
    before_effective_rpm = float(await redis_client.hget(state_key, "adaptive_effective_rpm"))
    before_ms_per_token = float(await redis_client.hget(state_key, "adaptive_avg_ms_per_token"))
    before_service_tokens = float(await redis_client.hget(state_key, "adaptive_avg_service_tokens"))

    await lease.complete(CompletionFeedback(total_tokens=10, elapsed_seconds=0.0))

    after_target_rpm = float(await redis_client.hget(state_key, "adaptive_target_rpm"))
    after_effective_rpm = float(await redis_client.hget(state_key, "adaptive_effective_rpm"))
    after_ms_per_token = float(await redis_client.hget(state_key, "adaptive_avg_ms_per_token"))
    after_service_tokens = float(await redis_client.hget(state_key, "adaptive_avg_service_tokens"))

    assert after_target_rpm == pytest.approx(before_target_rpm)
    assert after_effective_rpm == pytest.approx(before_effective_rpm)
    assert after_ms_per_token == pytest.approx(before_ms_per_token)
    assert after_service_tokens < before_service_tokens


@pytest.mark.asyncio
async def test_adaptive_service_token_learning_recovers_after_large_spike(
    redis_client: object,
) -> None:
    namespace = f"erl-adaptive-service-token-spike-{uuid.uuid4().hex}"
    settings = _make_fast_adaptive_settings(
        namespace,
        min_successes_per_window=100,
        min_window_tokens=1_000_000,
    )
    backend = RedisBackend.from_url(
        "redis://localhost:6379/15",
        settings=settings,
    )
    limiter = DistributedRateLimiter(backend)
    limits = ModelLimits()
    model = "gpt-5-adaptive-service-token-spike"
    state_key = backend._keys(model)[0]

    try:
        spike = await limiter.acquire(
            model=model,
            limits=limits,
            estimated_tokens=5_000,
            job_id="adaptive-service-token-spike-1",
        )
        await spike.complete(CompletionFeedback(total_tokens=5_000, elapsed_seconds=0.2))
        await redis_client.hset(state_key, mapping={"request_next_free_ms": 0})

        after_spike = float(await redis_client.hget(state_key, "adaptive_avg_service_tokens"))

        for attempt in range(5):
            lease = await limiter.acquire(
                model=model,
                limits=limits,
                estimated_tokens=50,
                job_id=f"adaptive-service-token-small-{attempt + 1}",
            )
            await lease.complete(CompletionFeedback(total_tokens=50, elapsed_seconds=0.1))
            await redis_client.hset(state_key, mapping={"request_next_free_ms": 0})

        recovered = float(await redis_client.hget(state_key, "adaptive_avg_service_tokens"))

        assert after_spike > 1_000.0
        assert recovered < 600.0
    finally:
        await limiter.aclose()
        await _delete_namespace(redis_client, namespace)


@pytest.mark.asyncio
async def test_fixed_rate_limit_feedback_applies_shared_backoff_and_grows_penalty(
    redis_client: object,
) -> None:
    namespace = f"erl-fixed-backoff-{uuid.uuid4().hex}"
    settings = _make_fast_backoff_settings(namespace)
    backend = RedisBackend.from_url("redis://localhost:6379/15", settings=settings)
    limiter = DistributedRateLimiter(backend)
    limits = ModelLimits(rpm=1_000, tpm=1_000_000)
    model = "gpt-5-fixed-backoff"
    state_key = backend._keys(model)[0]

    try:
        first = await limiter.acquire(
            model=model,
            limits=limits,
            estimated_tokens=1,
            job_id="fixed-backoff-1",
        )
        await first.complete(
            CompletionFeedback(
                status=CompletionStatus.RATE_LIMITED,
                elapsed_seconds=0.05,
            )
        )

        first_penalty_ms = int(
            await redis_client.hget(state_key, "rate_limit_backoff_last_penalty_ms")
        )
        snapshot = await limiter.snapshot(model=model)

        assert snapshot.rate_limit_backoff_level is not None
        assert 0.0 < snapshot.rate_limit_backoff_level <= 1.0
        assert snapshot.rate_limit_backoff_remaining_seconds is not None
        assert 0 < snapshot.rate_limit_backoff_remaining_seconds <= first_penalty_ms / 1000

        started_at = time.perf_counter()
        second = await limiter.acquire(
            model=model,
            limits=limits,
            estimated_tokens=1,
            job_id="fixed-backoff-2",
        )
        first_wait_seconds = time.perf_counter() - started_at
        await second.complete(
            CompletionFeedback(
                status=CompletionStatus.RATE_LIMITED,
                elapsed_seconds=0.05,
            )
        )

        second_penalty_ms = int(
            await redis_client.hget(state_key, "rate_limit_backoff_last_penalty_ms")
        )

        assert first_wait_seconds >= (first_penalty_ms / 1000) - 0.03
        assert second_penalty_ms > first_penalty_ms
    finally:
        await limiter.aclose()
        await _delete_namespace(redis_client, namespace)


@pytest.mark.asyncio
async def test_fixed_rate_limit_feedback_does_not_grow_penalty_twice_within_active_window(
    redis_client: object,
) -> None:
    namespace = f"erl-fixed-backoff-active-window-{uuid.uuid4().hex}"
    settings = _make_fast_backoff_settings(namespace)
    backend = RedisBackend.from_url("redis://localhost:6379/15", settings=settings)
    limiter = DistributedRateLimiter(backend)
    limits = ModelLimits(rpm=1_000, tpm=1_000_000)
    model = "gpt-5-fixed-backoff-active-window"
    state_key = backend._keys(model)[0]

    try:
        first = await limiter.acquire(
            model=model,
            limits=limits,
            estimated_tokens=1,
            job_id="fixed-backoff-active-window-1",
        )
        second = await limiter.acquire(
            model=model,
            limits=limits,
            estimated_tokens=1,
            job_id="fixed-backoff-active-window-2",
        )

        await first.complete(
            CompletionFeedback(
                status=CompletionStatus.RATE_LIMITED,
                elapsed_seconds=0.05,
            )
        )

        first_penalty_ms = int(
            await redis_client.hget(state_key, "rate_limit_backoff_last_penalty_ms")
        )
        first_until_ms = int(await redis_client.hget(state_key, "rate_limit_backoff_until_ms"))

        await second.complete(
            CompletionFeedback(
                status=CompletionStatus.RATE_LIMITED,
                elapsed_seconds=0.05,
            )
        )

        second_penalty_ms = int(
            await redis_client.hget(state_key, "rate_limit_backoff_last_penalty_ms")
        )
        second_until_ms = int(await redis_client.hget(state_key, "rate_limit_backoff_until_ms"))
        second_level = float(await redis_client.hget(state_key, "rate_limit_backoff_level"))

        assert second_penalty_ms == first_penalty_ms
        assert second_until_ms == first_until_ms
        assert second_level == pytest.approx(1.0)
    finally:
        await limiter.aclose()
        await _delete_namespace(redis_client, namespace)


@pytest.mark.asyncio
async def test_busy_rejection_backoff_waits_for_increase_interval_before_growing(
    redis_client: object,
) -> None:
    namespace = f"erl-busy-backoff-interval-{uuid.uuid4().hex}"
    settings = _make_fast_backoff_settings(
        namespace,
        decay_step_seconds=5.0,
        min_increase_interval_seconds=0.2,
    )
    backend = RedisBackend.from_url("redis://localhost:6379/15", settings=settings)
    limiter = DistributedRateLimiter(backend)
    limits = ModelLimits(rpd=1)
    model = "gpt-5-busy-backoff-interval"
    state_key = backend._keys(model)[0]

    try:
        seed = await limiter.acquire(
            model=model,
            limits=limits,
            estimated_tokens=1,
            job_id="busy-backoff-interval-seed",
        )

        try:
            with pytest.raises(ModelBusyError):
                await limiter.acquire(
                    model=model,
                    limits=limits,
                    estimated_tokens=1,
                    busy_threshold_seconds=1.0,
                    job_id="busy-backoff-interval-1",
                )

            first_penalty_ms = await redis_client.hget(state_key, "busy_backoff_last_penalty_ms")

            await asyncio.sleep(0.06)

            with pytest.raises(ModelBusyError):
                await limiter.acquire(
                    model=model,
                    limits=limits,
                    estimated_tokens=1,
                    busy_threshold_seconds=1.0,
                    job_id="busy-backoff-interval-2",
                )

            second_penalty_ms = await redis_client.hget(state_key, "busy_backoff_last_penalty_ms")
            second_level = await redis_client.hget(state_key, "busy_backoff_level")

            await asyncio.sleep(0.2)

            with pytest.raises(ModelBusyError):
                await limiter.acquire(
                    model=model,
                    limits=limits,
                    estimated_tokens=1,
                    busy_threshold_seconds=1.0,
                    job_id="busy-backoff-interval-3",
                )

            third_penalty_ms = await redis_client.hget(state_key, "busy_backoff_last_penalty_ms")
            third_level = await redis_client.hget(state_key, "busy_backoff_level")

            assert first_penalty_ms is None
            assert second_penalty_ms is None
            assert second_level is None
            assert third_penalty_ms is None
            assert third_level is None
        finally:
            await seed.release()
    finally:
        await limiter.aclose()
        await _delete_namespace(redis_client, namespace)


@pytest.mark.asyncio
async def test_busy_retry_to_front_waits_in_queue_after_initial_busy_rejection(
    redis_client: object,
) -> None:
    namespace = f"erl-busy-retry-queue-wait-{uuid.uuid4().hex}"
    settings = RedisLimiterSettings(
        namespace=namespace,
        min_poll_seconds=0.01,
        max_poll_seconds=0.02,
        rate_limit_backoff=RateLimitBackoffSettings(
            base_seconds=0.05,
            max_seconds=0.5,
            multiplier=2.0,
            decay_step_seconds=1.0,
            min_increase_interval_seconds=0.0,
        ),
    )
    backend = RedisBackend.from_url("redis://localhost:6379/15", settings=settings)
    limiter = DistributedRateLimiter(backend)
    executor = RateLimitedRetryExecutor(
        limiter,
        retry_policy=RetryPolicy(max_attempts=2, initial_backoff_seconds=1.0, jitter_ratio=0.0),
    )
    limits = ModelLimits(rpm=600, tpm=1_000_000)
    model = "gpt-5-busy-retry-queue-wait"

    try:
        seed = await limiter.acquire(
            model=model,
            limits=limits,
            estimated_tokens=1,
            job_id="busy-retry-queue-seed",
        )

        try:
            request = RateLimitedRequest(
                provider_name="openai",
                model=model,
                limits=limits,
                estimated_tokens=1,
                operation_name="chat_completion",
                busy_threshold_seconds=0.01,
            )

            started_at = time.perf_counter()

            async def operation(client: object, context: Any) -> str:
                del client, context
                return "ok"

            result = await executor.execute(object(), operation, request=request)
            elapsed_seconds = time.perf_counter() - started_at

            assert result == "ok"
            assert elapsed_seconds >= 0.05
        finally:
            await seed.release()
    finally:
        await limiter.aclose()
        await _delete_namespace(redis_client, namespace)


@pytest.mark.asyncio
async def test_fixed_rate_limit_feedback_waits_for_increase_interval_after_expiry(
    redis_client: object,
) -> None:
    namespace = f"erl-fixed-backoff-interval-{uuid.uuid4().hex}"
    settings = _make_fast_backoff_settings(
        namespace,
        decay_step_seconds=5.0,
        min_increase_interval_seconds=0.2,
    )
    backend = RedisBackend.from_url("redis://localhost:6379/15", settings=settings)
    limiter = DistributedRateLimiter(backend)
    limits = ModelLimits(rpm=1_000, tpm=1_000_000)
    model = "gpt-5-fixed-backoff-interval"
    state_key = backend._keys(model)[0]

    try:
        first = await limiter.acquire(
            model=model,
            limits=limits,
            estimated_tokens=1,
            job_id="fixed-backoff-interval-1",
        )
        await first.complete(
            CompletionFeedback(status=CompletionStatus.RATE_LIMITED, elapsed_seconds=0.05)
        )
        first_penalty_ms = int(
            await redis_client.hget(state_key, "rate_limit_backoff_last_penalty_ms")
        )

        await asyncio.sleep(0.06)

        second = await limiter.acquire(
            model=model,
            limits=limits,
            estimated_tokens=1,
            job_id="fixed-backoff-interval-2",
        )
        await second.complete(
            CompletionFeedback(status=CompletionStatus.RATE_LIMITED, elapsed_seconds=0.05)
        )
        second_penalty_ms = int(
            await redis_client.hget(state_key, "rate_limit_backoff_last_penalty_ms")
        )
        second_level = float(await redis_client.hget(state_key, "rate_limit_backoff_level"))

        await asyncio.sleep(0.2)

        third = await limiter.acquire(
            model=model,
            limits=limits,
            estimated_tokens=1,
            job_id="fixed-backoff-interval-3",
        )
        await third.complete(
            CompletionFeedback(status=CompletionStatus.RATE_LIMITED, elapsed_seconds=0.05)
        )
        third_penalty_ms = int(
            await redis_client.hget(state_key, "rate_limit_backoff_last_penalty_ms")
        )
        third_level = float(await redis_client.hget(state_key, "rate_limit_backoff_level"))

        assert first_penalty_ms == 50
        assert second_penalty_ms == first_penalty_ms
        assert second_level == pytest.approx(1.0)
        assert third_penalty_ms > second_penalty_ms
        assert third_level > second_level
    finally:
        await limiter.aclose()
        await _delete_namespace(redis_client, namespace)


@pytest.mark.asyncio
async def test_fixed_stats_eta_includes_shared_backoff_clock(
    redis_client: object,
) -> None:
    namespace = f"erl-fixed-backoff-stats-{uuid.uuid4().hex}"
    settings = _make_fast_backoff_settings(namespace)
    backend = RedisBackend.from_url("redis://localhost:6379/15", settings=settings)
    limiter = DistributedRateLimiter(backend)
    limits = ModelLimits(rpm=1_000, tpm=1_000_000)
    model = "gpt-5-fixed-backoff-stats"

    try:
        lease = await limiter.acquire(
            model=model,
            limits=limits,
            estimated_tokens=1,
            job_id="fixed-backoff-stats-1",
        )
        await lease.complete(
            CompletionFeedback(
                status=CompletionStatus.RATE_LIMITED,
                elapsed_seconds=0.05,
            )
        )

        estimate, snapshot = await limiter.stats(
            model=model,
            limits=limits,
            estimated_tokens=1,
        )

        assert estimate.queue_position == 1
        assert snapshot.rate_limit_backoff_remaining_seconds is not None
        assert snapshot.rate_limit_backoff_remaining_seconds > 0.0
        assert estimate.eta_seconds >= snapshot.rate_limit_backoff_remaining_seconds - 0.03
        assert estimate.eta_seconds == pytest.approx(
            snapshot.next_request_free_in_seconds,
            abs=0.03,
        )
    finally:
        await limiter.aclose()
        await _delete_namespace(redis_client, namespace)


@pytest.mark.asyncio
async def test_fixed_rate_limit_feedback_honors_provider_retry_after_override(
    redis_client: object,
) -> None:
    namespace = f"erl-fixed-provider-retry-after-{uuid.uuid4().hex}"
    settings = _make_fast_backoff_settings(namespace, max_seconds=0.5)
    backend = RedisBackend.from_url("redis://localhost:6379/15", settings=settings)
    limiter = DistributedRateLimiter(backend)
    limits = ModelLimits(rpm=1_000, tpm=1_000_000)
    model = "gpt-5-fixed-provider-retry-after"
    state_key = backend._keys(model)[0]

    try:
        first = await limiter.acquire(
            model=model,
            limits=limits,
            estimated_tokens=1,
            job_id="fixed-provider-retry-after-1",
        )
        await first.complete(
            CompletionFeedback(
                status=CompletionStatus.RATE_LIMITED,
                elapsed_seconds=0.05,
                rate_limit_retry_after_seconds=0.8,
            )
        )

        penalty_ms = int(await redis_client.hget(state_key, "rate_limit_backoff_last_penalty_ms"))
        snapshot = await limiter.snapshot(model=model)

        assert penalty_ms >= 800
        assert snapshot.rate_limit_backoff_remaining_seconds is not None
        assert snapshot.rate_limit_backoff_remaining_seconds > 0.7
    finally:
        await limiter.aclose()
        await _delete_namespace(redis_client, namespace)


@pytest.mark.asyncio
async def test_fixed_success_feedback_does_not_block_request_clock(
    redis_client: object,
) -> None:
    namespace = f"erl-fixed-provider-wait-hint-{uuid.uuid4().hex}"
    settings = _make_fast_backoff_settings(namespace, max_seconds=0.5)
    backend = RedisBackend.from_url("redis://localhost:6379/15", settings=settings)
    limiter = DistributedRateLimiter(backend)
    limits = ModelLimits(rpm=1_000, tpm=1_000_000)
    model = "gpt-5-fixed-provider-wait-hint"
    state_key = backend._keys(model)[0]

    try:
        lease = await limiter.acquire(
            model=model,
            limits=limits,
            estimated_tokens=1,
            job_id="fixed-provider-wait-hint-1",
        )
        before_now_ms = await _redis_now_ms(redis_client)

        await lease.complete(
            CompletionFeedback(
                status=CompletionStatus.SUCCESS,
                elapsed_seconds=0.05,
                rate_limit_retry_after_seconds=0.8,
            )
        )

        request_next_free_ms = int(await redis_client.hget(state_key, "request_next_free_ms"))
        snapshot = await limiter.snapshot(model=model)

        assert request_next_free_ms < before_now_ms + 800
        assert snapshot.next_request_free_in_seconds < 0.2
        assert snapshot.rate_limit_backoff_remaining_seconds in (None, pytest.approx(0.0, abs=0.05))
    finally:
        await limiter.aclose()
        await _delete_namespace(redis_client, namespace)


@pytest.mark.asyncio
async def test_fixed_rate_limit_backoff_penalty_decays_after_quiet_period(
    redis_client: object,
) -> None:
    namespace = f"erl-fixed-backoff-decay-{uuid.uuid4().hex}"
    settings = _make_fast_backoff_settings(
        namespace,
        decay_step_seconds=5.0,
        min_increase_interval_seconds=1.0,
    )
    backend = RedisBackend.from_url("redis://localhost:6379/15", settings=settings)
    limiter = DistributedRateLimiter(backend)
    limits = ModelLimits(rpm=1_000, tpm=1_000_000)
    model = "gpt-5-fixed-backoff-decay"
    state_key = backend._keys(model)[0]

    try:
        first = await limiter.acquire(
            model=model,
            limits=limits,
            estimated_tokens=1,
            job_id="fixed-backoff-decay-1",
        )
        await first.complete(
            CompletionFeedback(status=CompletionStatus.RATE_LIMITED, elapsed_seconds=0.05)
        )

        await asyncio.sleep(1.05)

        second = await limiter.acquire(
            model=model,
            limits=limits,
            estimated_tokens=1,
            job_id="fixed-backoff-decay-2",
        )
        await second.complete(
            CompletionFeedback(status=CompletionStatus.RATE_LIMITED, elapsed_seconds=0.05)
        )
        second_penalty_ms = int(
            await redis_client.hget(state_key, "rate_limit_backoff_last_penalty_ms")
        )
        await redis_client.hset(state_key, mapping={"request_next_free_ms": 0})

        await asyncio.sleep(0.65)

        third = await limiter.acquire(
            model=model,
            limits=limits,
            estimated_tokens=1,
            job_id="fixed-backoff-decay-3",
        )
        await third.complete(
            CompletionFeedback(status=CompletionStatus.RATE_LIMITED, elapsed_seconds=0.05)
        )
        decayed_penalty_ms = int(
            await redis_client.hget(state_key, "rate_limit_backoff_last_penalty_ms")
        )

        assert second_penalty_ms > 50
        assert decayed_penalty_ms < second_penalty_ms
    finally:
        await limiter.aclose()
        await _delete_namespace(redis_client, namespace)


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
    before_target_rpm = float(await redis_client.hget(state_key, "adaptive_target_rpm"))
    before_effective_rpm = float(await redis_client.hget(state_key, "adaptive_effective_rpm"))
    before_next_free_ms = float(await redis_client.hget(state_key, "request_next_free_ms"))

    await lease.complete(
        CompletionFeedback(
            status=CompletionStatus.RATE_LIMITED,
            elapsed_seconds=0.5,
        )
    )

    after_target_rpm = float(await redis_client.hget(state_key, "adaptive_target_rpm"))
    after_effective_rpm = float(await redis_client.hget(state_key, "adaptive_effective_rpm"))
    after_next_free_ms = float(await redis_client.hget(state_key, "request_next_free_ms"))
    cooldown_until_ms = int(await redis_client.hget(state_key, "adaptive_cooldown_until_ms"))
    rate_limit_backoff_until_ms = int(
        await redis_client.hget(state_key, "rate_limit_backoff_until_ms")
    )
    rate_limit_backoff_level = float(await redis_client.hget(state_key, "rate_limit_backoff_level"))
    rate_limit_backoff_last_penalty_ms = int(
        await redis_client.hget(state_key, "rate_limit_backoff_last_penalty_ms")
    )
    snapshot = await limiter_one.snapshot(model=model)

    assert after_target_rpm < before_target_rpm
    assert after_effective_rpm < before_effective_rpm
    assert after_next_free_ms >= before_next_free_ms
    assert after_next_free_ms >= rate_limit_backoff_until_ms
    assert cooldown_until_ms > 0
    assert rate_limit_backoff_level >= 1.0
    assert rate_limit_backoff_last_penalty_ms > 0
    assert snapshot.rate_limit_backoff_remaining_seconds is not None
    assert snapshot.rate_limit_backoff_remaining_seconds > 0.0
    assert snapshot.rate_limit_backoff_level is not None
    assert 0.0 < snapshot.rate_limit_backoff_level <= rate_limit_backoff_level
    assert snapshot.rate_limit_backoff_last_penalty_seconds is not None
    assert snapshot.rate_limit_backoff_last_penalty_seconds > 0.0


@pytest.mark.asyncio
async def test_adaptive_provider_error_feedback_reduces_rpm_without_cooldown(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
) -> None:
    limiter_one, _, _, redis_client = redis_limiters
    limits = ModelLimits()
    model = "gpt-5-adaptive-error"
    state_key = limiter_one._backend._keys(model)[0]

    lease = await limiter_one.acquire(
        model=model,
        limits=limits,
        estimated_tokens=10,
        job_id="adaptive-error-1",
    )
    before_target_rpm = float(await redis_client.hget(state_key, "adaptive_target_rpm"))
    before_effective_rpm = float(await redis_client.hget(state_key, "adaptive_effective_rpm"))
    before_next_free_ms = int(await redis_client.hget(state_key, "request_next_free_ms"))

    await lease.complete(
        CompletionFeedback(
            status=CompletionStatus.ERROR,
            elapsed_seconds=0.5,
            error_classification=ErrorClassification.PROVIDER_TRANSIENT,
        )
    )

    after_target_rpm = float(await redis_client.hget(state_key, "adaptive_target_rpm"))
    after_effective_rpm = float(await redis_client.hget(state_key, "adaptive_effective_rpm"))
    after_next_free_ms = int(await redis_client.hget(state_key, "request_next_free_ms"))
    cooldown_until_ms = int(await redis_client.hget(state_key, "adaptive_cooldown_until_ms"))
    snapshot = await limiter_one.snapshot(model=model)

    assert after_target_rpm < before_target_rpm
    assert after_effective_rpm < before_effective_rpm
    assert after_next_free_ms == before_next_free_ms
    assert cooldown_until_ms == 0
    assert snapshot.adaptive_cooldown_remaining_seconds == pytest.approx(0.0)
    assert snapshot.adaptive_last_transition_reason == "provider_error"
    assert snapshot.adaptive_window_successes == 0
    assert snapshot.adaptive_window_constrained_successes == 0


@pytest.mark.asyncio
async def test_adaptive_caller_error_feedback_does_not_reduce_rpm(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
) -> None:
    limiter_one, _, _, redis_client = redis_limiters
    limits = ModelLimits()
    model = "gpt-5-adaptive-caller-error"
    state_key = limiter_one._backend._keys(model)[0]

    lease = await limiter_one.acquire(
        model=model,
        limits=limits,
        estimated_tokens=10,
        job_id="adaptive-caller-error-1",
    )
    before_target_rpm = float(await redis_client.hget(state_key, "adaptive_target_rpm"))
    before_effective_rpm = float(await redis_client.hget(state_key, "adaptive_effective_rpm"))

    await lease.complete(
        CompletionFeedback(
            status=CompletionStatus.ERROR,
            elapsed_seconds=0.5,
            error_classification=ErrorClassification.CALLER,
        )
    )

    snapshot = await limiter_one.snapshot(model=model)

    assert float(await redis_client.hget(state_key, "adaptive_target_rpm")) == pytest.approx(
        before_target_rpm
    )
    assert float(await redis_client.hget(state_key, "adaptive_effective_rpm")) == pytest.approx(
        before_effective_rpm
    )
    assert snapshot.adaptive_last_transition_reason == "init"
    assert snapshot.adaptive_window_successes == 0
    assert snapshot.adaptive_window_constrained_successes == 0


@pytest.mark.asyncio
async def test_adaptive_caller_error_feedback_preserves_clean_success_window(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
) -> None:
    limiter_one, _, _, redis_client = redis_limiters
    limits = ModelLimits()
    model = "gpt-5-adaptive-caller-window"
    state_key = limiter_one._backend._keys(model)[0]

    first_lease = await limiter_one.acquire(
        model=model,
        limits=limits,
        estimated_tokens=10,
        job_id="adaptive-caller-window-1",
    )
    await first_lease.complete(CompletionFeedback(elapsed_seconds=0.25))

    second_lease = await limiter_one.acquire(
        model=model,
        limits=limits,
        estimated_tokens=10,
        job_id="adaptive-caller-window-2",
    )
    await second_lease.complete(
        CompletionFeedback(
            status=CompletionStatus.ERROR,
            elapsed_seconds=0.5,
            error_classification=ErrorClassification.CALLER,
        )
    )

    assert int(await redis_client.hget(state_key, "adaptive_window_successes")) == 1
    assert int(await redis_client.hget(state_key, "adaptive_window_constrained_successes")) == 0

    snapshot = await limiter_one.snapshot(model=model)

    assert snapshot.adaptive_window_successes == 1
    assert snapshot.adaptive_window_constrained_successes == 0


@pytest.mark.asyncio
async def test_adaptive_rate_limit_feedback_honors_provider_retry_after_override(
    redis_client: object,
) -> None:
    namespace = f"erl-adaptive-provider-retry-after-{uuid.uuid4().hex}"
    settings = _make_fast_adaptive_settings(namespace, cooldown_after_rate_limit_seconds=0.2)
    backend = RedisBackend.from_url("redis://localhost:6379/15", settings=settings)
    limiter = DistributedRateLimiter(backend)
    limits = ModelLimits()
    model = "gpt-5-adaptive-provider-retry-after"
    state_key = backend._keys(model)[0]

    try:
        lease = await limiter.acquire(
            model=model,
            limits=limits,
            estimated_tokens=10,
            job_id="adaptive-provider-retry-after-1",
        )
        before_now_ms = await _redis_now_ms(redis_client)

        await lease.complete(
            CompletionFeedback(
                status=CompletionStatus.RATE_LIMITED,
                elapsed_seconds=0.5,
                rate_limit_retry_after_seconds=0.8,
            )
        )

        cooldown_until_ms = int(await redis_client.hget(state_key, "adaptive_cooldown_until_ms"))
        request_next_free_ms = int(await redis_client.hget(state_key, "request_next_free_ms"))
        penalty_ms = int(await redis_client.hget(state_key, "rate_limit_backoff_last_penalty_ms"))
        snapshot = await limiter.snapshot(model=model)

        assert cooldown_until_ms >= before_now_ms + 800
        assert request_next_free_ms >= cooldown_until_ms
        assert penalty_ms >= 800
        assert snapshot.adaptive_cooldown_remaining_seconds is not None
        assert snapshot.adaptive_cooldown_remaining_seconds > 0.7
        assert snapshot.rate_limit_backoff_remaining_seconds is not None
        assert snapshot.rate_limit_backoff_remaining_seconds > 0.7
    finally:
        await limiter.aclose()
        await _delete_namespace(redis_client, namespace)


@pytest.mark.asyncio
async def test_adaptive_success_feedback_does_not_block_request_clock(
    redis_client: object,
) -> None:
    namespace = f"erl-adaptive-provider-wait-hint-{uuid.uuid4().hex}"
    settings = _make_fast_adaptive_settings(namespace, cooldown_after_rate_limit_seconds=0.2)
    backend = RedisBackend.from_url("redis://localhost:6379/15", settings=settings)
    limiter = DistributedRateLimiter(backend)
    limits = ModelLimits()
    model = "gpt-5-adaptive-provider-wait-hint"
    state_key = backend._keys(model)[0]

    try:
        lease = await limiter.acquire(
            model=model,
            limits=limits,
            estimated_tokens=10,
            job_id="adaptive-provider-wait-hint-1",
        )
        before_request_next_free_ms = int(
            await redis_client.hget(state_key, "request_next_free_ms")
        )

        await lease.complete(
            CompletionFeedback(
                status=CompletionStatus.SUCCESS,
                elapsed_seconds=0.5,
                rate_limit_retry_after_seconds=0.8,
            )
        )

        request_next_free_ms = int(await redis_client.hget(state_key, "request_next_free_ms"))
        cooldown_until_ms = int(await redis_client.hget(state_key, "adaptive_cooldown_until_ms"))
        snapshot = await limiter.snapshot(model=model)

        assert request_next_free_ms <= before_request_next_free_ms
        assert cooldown_until_ms <= request_next_free_ms
        assert snapshot.next_request_free_in_seconds > 0.0
    finally:
        await limiter.aclose()
        await _delete_namespace(redis_client, namespace)


@pytest.mark.asyncio
async def test_adaptive_rate_limit_feedback_respects_min_decrease_interval(
    redis_client: object,
) -> None:
    namespace = f"erl-adaptive-min-decrease-interval-{uuid.uuid4().hex}"
    settings = _make_fast_adaptive_settings(
        namespace,
        initial_rpm=600.0,
        max_rpm=600.0,
        cooldown_after_rate_limit_seconds=0.05,
        min_decrease_interval_seconds=2.0,
    )
    backend = RedisBackend.from_url("redis://localhost:6379/15", settings=settings)
    limiter = DistributedRateLimiter(backend)
    limits = ModelLimits()
    model = "gpt-5-adaptive-min-decrease-interval"
    state_key = backend._keys(model)[0]

    try:
        first = await limiter.acquire(
            model=model,
            limits=limits,
            estimated_tokens=10,
            job_id="adaptive-min-decrease-interval-1",
        )
        before_target_rpm = float(await redis_client.hget(state_key, "adaptive_target_rpm"))

        await first.complete(
            CompletionFeedback(
                status=CompletionStatus.RATE_LIMITED,
                elapsed_seconds=0.05,
            )
        )

        after_first_target_rpm = float(await redis_client.hget(state_key, "adaptive_target_rpm"))
        after_first_window_rate_limits = int(
            await redis_client.hget(state_key, "adaptive_window_rate_limits")
        )

        second = await limiter.acquire(
            model=model,
            limits=limits,
            estimated_tokens=10,
            job_id="adaptive-min-decrease-interval-2",
        )
        await second.complete(
            CompletionFeedback(
                status=CompletionStatus.RATE_LIMITED,
                elapsed_seconds=0.05,
            )
        )

        after_second_target_rpm = float(await redis_client.hget(state_key, "adaptive_target_rpm"))
        after_second_window_rate_limits = int(
            await redis_client.hget(state_key, "adaptive_window_rate_limits")
        )

        assert after_first_target_rpm < before_target_rpm
        assert after_second_target_rpm == pytest.approx(after_first_target_rpm)
        assert after_first_window_rate_limits == 1
        assert after_second_window_rate_limits == 2
    finally:
        await limiter.aclose()
        await _delete_namespace(redis_client, namespace)


@pytest.mark.asyncio
async def test_adaptive_target_increases_after_pressure_with_bounded_effective_step(
    redis_client: object,
) -> None:
    namespace = f"erl-adaptive-pressure-window-{uuid.uuid4().hex}"
    settings = _make_fast_adaptive_settings(
        namespace,
        initial_rpm=1_200.0,
        min_rpm=1_200.0,
        max_rpm=2_000.0,
        increase_interval_seconds=0.2,
        min_successes_per_window=1,
        min_window_tokens=1,
    )
    backend = RedisBackend.from_url(
        "redis://localhost:6379/15",
        settings=settings,
    )
    limiter = DistributedRateLimiter(backend)
    limits = ModelLimits()
    model = "gpt-5-adaptive-pressure-window"
    state_key = backend._keys(model)[0]
    policy = settings.adaptive_policy

    try:
        first = await limiter.acquire(
            model=model,
            limits=limits,
            estimated_tokens=10,
            job_id="adaptive-pressure-window-1",
        )
        initial_effective_rpm = float(await redis_client.hget(state_key, "adaptive_effective_rpm"))

        assert first.waited_seconds == pytest.approx(0.0, abs=0.03)
        await first.complete(CompletionFeedback(total_tokens=10, elapsed_seconds=0.05))

        after_first_target_rpm = float(await redis_client.hget(state_key, "adaptive_target_rpm"))
        assert after_first_target_rpm == pytest.approx(initial_effective_rpm)

        second = await limiter.acquire(
            model=model,
            limits=limits,
            estimated_tokens=10,
            job_id="adaptive-pressure-window-2",
        )
        assert second.waited_seconds > 0.02
        await second.complete(CompletionFeedback(total_tokens=10, elapsed_seconds=0.05))

        target_after_second_success = float(
            await redis_client.hget(state_key, "adaptive_target_rpm")
        )
        effective_after_second_success = float(
            await redis_client.hget(state_key, "adaptive_effective_rpm")
        )
        assert target_after_second_success > initial_effective_rpm
        assert effective_after_second_success == pytest.approx(initial_effective_rpm)

        third = await limiter.acquire(
            model=model,
            limits=limits,
            estimated_tokens=10,
            job_id="adaptive-pressure-window-3",
        )
        assert third.waited_seconds > 0.02
        await third.complete(CompletionFeedback(total_tokens=10, elapsed_seconds=0.05))

        assert float(await redis_client.hget(state_key, "adaptive_target_rpm")) == pytest.approx(
            target_after_second_success
        )

        await asyncio.sleep(policy.increase_interval_seconds + 0.02)
        await limiter.snapshot(model=model)

        stepped_effective_rpm = float(await redis_client.hget(state_key, "adaptive_effective_rpm"))
        max_step = max(
            policy.min_upward_step_rpm,
            initial_effective_rpm * policy.max_upward_step_fraction_per_interval,
        )

        assert stepped_effective_rpm > initial_effective_rpm
        assert stepped_effective_rpm <= initial_effective_rpm + max_step + 1e-6
    finally:
        await limiter.aclose()
        await _delete_namespace(redis_client, namespace)


@pytest.mark.asyncio
async def test_adaptive_stale_success_window_is_discarded_before_upward_transition(
    redis_client: object,
) -> None:
    namespace = f"erl-adaptive-stale-window-{uuid.uuid4().hex}"
    settings = _make_fast_adaptive_settings(
        namespace,
        min_successes_per_window=2,
        min_window_tokens=20,
    )
    backend = RedisBackend.from_url(
        "redis://localhost:6379/15",
        settings=settings,
    )
    limiter = DistributedRateLimiter(backend)
    limits = ModelLimits()
    model = "gpt-5-adaptive-stale-window"
    state_key = backend._keys(model)[0]

    try:
        lease = await limiter.acquire(
            model=model,
            limits=limits,
            estimated_tokens=10,
            job_id="adaptive-stale-window-1",
        )
        initial_target_rpm = float(await redis_client.hget(state_key, "adaptive_target_rpm"))

        stale_window_started_ms = (await _redis_now_ms(redis_client)) - 15_000
        await redis_client.hset(
            state_key,
            mapping={
                "adaptive_window_started_ms": stale_window_started_ms,
                "adaptive_window_successes": 5,
                "adaptive_window_total_tokens": 500,
                "adaptive_window_rate_limits": 0,
                "adaptive_window_slowdowns": 0,
                "adaptive_last_increase_ms": 0,
            },
        )

        await lease.complete(CompletionFeedback(total_tokens=10, elapsed_seconds=0.2))

        assert float(await redis_client.hget(state_key, "adaptive_target_rpm")) == pytest.approx(
            initial_target_rpm
        )
        assert int(await redis_client.hget(state_key, "adaptive_window_successes")) == 1
        assert int(await redis_client.hget(state_key, "adaptive_window_total_tokens")) == 10
    finally:
        await limiter.aclose()
        await _delete_namespace(redis_client, namespace)


@pytest.mark.asyncio
async def test_adaptive_low_throughput_successes_do_not_promote_without_admission_pressure(
    redis_client: object,
) -> None:
    namespace = f"erl-adaptive-low-throughput-{uuid.uuid4().hex}"
    settings = _make_fast_adaptive_settings(
        namespace,
        initial_rpm=2.0,
        min_rpm=2.0,
        increase_interval_seconds=0.05,
        min_successes_per_window=2,
        min_window_tokens=20,
    )
    backend = RedisBackend.from_url(
        "redis://localhost:6379/15",
        settings=settings,
    )
    limiter = DistributedRateLimiter(backend)
    limits = ModelLimits()
    model = "gpt-5-adaptive-low-throughput"
    state_key = backend._keys(model)[0]
    policy = settings.adaptive_policy

    try:
        initial_target_rpm = None
        for attempt in range(2):
            lease = await limiter.acquire(
                model=model,
                limits=limits,
                estimated_tokens=10,
                job_id=f"adaptive-low-throughput-{attempt + 1}",
            )
            assert lease.waited_seconds == pytest.approx(0.0, abs=0.03)
            if attempt == 0:
                initial_target_rpm = float(
                    await redis_client.hget(state_key, "adaptive_target_rpm")
                )
            await lease.complete(CompletionFeedback(total_tokens=10, elapsed_seconds=0.2))

            if attempt == 0:
                await asyncio.sleep(policy.increase_interval_seconds + 0.02)
                await redis_client.hset(state_key, mapping={"request_next_free_ms": 0})

        assert initial_target_rpm is not None
        assert float(await redis_client.hget(state_key, "adaptive_target_rpm")) == pytest.approx(
            initial_target_rpm
        )
        assert int(await redis_client.hget(state_key, "adaptive_window_successes")) == 2
        assert int(await redis_client.hget(state_key, "adaptive_window_total_tokens")) == 20
    finally:
        await limiter.aclose()
        await _delete_namespace(redis_client, namespace)


@pytest.mark.asyncio
async def test_adaptive_cooldown_blocks_increase_but_not_decrease(
    redis_client: object,
) -> None:
    namespace = f"erl-adaptive-cooldown-{uuid.uuid4().hex}"
    settings = _make_fast_adaptive_settings(namespace, min_decrease_interval_seconds=0.05)
    backend = RedisBackend.from_url(
        "redis://localhost:6379/15",
        settings=settings,
    )
    limiter = DistributedRateLimiter(backend)
    limits = ModelLimits()
    model = "gpt-5-adaptive-cooldown"
    state_key = backend._keys(model)[0]

    try:
        first = await limiter.acquire(
            model=model,
            limits=limits,
            estimated_tokens=10,
            job_id="adaptive-cooldown-1",
        )
        await first.complete(
            CompletionFeedback(
                status=CompletionStatus.RATE_LIMITED,
                elapsed_seconds=0.2,
            )
        )
        await redis_client.hset(state_key, mapping={"request_next_free_ms": 0})

        rate_limited_target_rpm = float(await redis_client.hget(state_key, "adaptive_target_rpm"))
        rate_limited_effective_rpm = float(
            await redis_client.hget(state_key, "adaptive_effective_rpm")
        )
        assert int(await redis_client.hget(state_key, "adaptive_window_rate_limits")) == 1
        assert int(await redis_client.hget(state_key, "adaptive_window_successes")) == 0
        assert (
            await redis_client.hget(state_key, "adaptive_last_transition_reason") == "rate_limited"
        )

        second = await limiter.acquire(
            model=model,
            limits=limits,
            estimated_tokens=10,
            job_id="adaptive-cooldown-2",
        )
        await second.complete(CompletionFeedback(total_tokens=10, elapsed_seconds=0.2))

        assert int(await redis_client.hget(state_key, "adaptive_window_rate_limits")) == 0
        assert int(await redis_client.hget(state_key, "adaptive_window_successes")) == 1
        assert float(await redis_client.hget(state_key, "adaptive_target_rpm")) == pytest.approx(
            rate_limited_target_rpm
        )
        assert float(await redis_client.hget(state_key, "adaptive_effective_rpm")) == pytest.approx(
            rate_limited_effective_rpm
        )

        await redis_client.hset(state_key, mapping={"request_next_free_ms": 0})
        await asyncio.sleep(0.06)
        third = await limiter.acquire(
            model=model,
            limits=limits,
            estimated_tokens=10,
            job_id="adaptive-cooldown-3",
        )
        await third.complete(
            CompletionFeedback(
                status=CompletionStatus.RATE_LIMITED,
                elapsed_seconds=0.2,
            )
        )

        assert (
            float(await redis_client.hget(state_key, "adaptive_target_rpm"))
            < rate_limited_target_rpm
        )
    finally:
        await limiter.aclose()
        await _delete_namespace(redis_client, namespace)


@pytest.mark.asyncio
async def test_adaptive_signature_mismatch_refuses_active_and_reinitializes_idle(
    redis_client: object,
) -> None:
    namespace = f"erl-adaptive-signature-{uuid.uuid4().hex}"
    old_settings = RedisLimiterSettings(
        namespace=namespace,
        adaptive_policy=AdaptivePolicySettings(increase_factor_per_window=1.05),
    )
    new_settings = RedisLimiterSettings(
        namespace=namespace,
        adaptive_policy=AdaptivePolicySettings(increase_factor_per_window=1.2),
    )
    old_backend = RedisBackend.from_url("redis://localhost:6379/15", settings=old_settings)
    new_backend = RedisBackend.from_url("redis://localhost:6379/15", settings=new_settings)
    old_limiter = DistributedRateLimiter(old_backend)
    new_limiter = DistributedRateLimiter(new_backend)
    limits = ModelLimits()
    model = "gpt-5-adaptive-signature"
    state_key = old_backend._keys(model)[0]

    try:
        lease = await old_limiter.acquire(
            model=model,
            limits=limits,
            estimated_tokens=10,
            job_id="adaptive-signature-old",
        )

        with pytest.raises(ConfigurationMismatchError):
            await new_limiter.acquire(
                model=model,
                limits=limits,
                estimated_tokens=10,
                job_id="adaptive-signature-new-active",
            )

        await lease.release()
        new_lease = await new_limiter.acquire(
            model=model,
            limits=limits,
            estimated_tokens=10,
            job_id="adaptive-signature-new-idle",
        )
        assert (
            await redis_client.hget(state_key, "config_signature")
            == new_backend._adaptive_config_signature()
        )
        await new_lease.release()
    finally:
        await old_limiter.aclose()
        await new_limiter.aclose()
        await _delete_namespace(redis_client, namespace)


@pytest.mark.parametrize("adaptive", [False, True])
async def test_wait_callbacks_and_admitted_total_are_atomic(redis_limiters, adaptive):
    limiter, _, _, client = redis_limiters
    limits = ModelLimits() if adaptive else ModelLimits(rpm=600)
    model = "wait-callback-model"
    estimates = []
    first = await limiter.acquire(
        model=model, limits=limits, estimated_tokens=1, on_wait=estimates.append
    )
    assert estimates == []
    assert (await limiter.snapshot(model=model)).admitted_total == 1
    await first.release()
    async with limiter.slot(
        model=model, limits=limits, estimated_tokens=1, on_wait=estimates.append
    ):
        assert estimates
        assert all(e.queue_position == 1 and e.eta_seconds >= 0 for e in estimates)
        assert all(e.priority_depth == 0 and e.standard_depth == 1 for e in estimates)
    assert (await limiter.snapshot(model=model)).admitted_total == 2
    # Idle state may expire, but throughput samples must never decrease with it.
    state_key = limiter._backend._keys(model)[0]
    await client.delete(state_key)
    assert (await limiter.snapshot(model=model)).admitted_total == 2
    assert await client.ttl(state_key + ":admitted_total") == -1


async def test_wait_callback_failure_does_not_interrupt_acquisition(redis_limiters, caplog):
    limiter, _, _, _ = redis_limiters
    limits = ModelLimits(rpm=600)
    first = await limiter.acquire(model="callback-error", limits=limits, estimated_tokens=1)
    await first.release()
    calls = []

    def broken(estimate):
        calls.append(estimate)
        raise RuntimeError("PRIVATE_CALLBACK_MESSAGE")

    lease = await limiter.acquire(
        model="callback-error", limits=limits, estimated_tokens=1, on_wait=broken
    )
    await lease.release()
    assert calls
    assert "queue_wait_callback_failed" in caplog.text
    assert "PRIVATE_CALLBACK_MESSAGE" not in caplog.text
    assert (await limiter.snapshot(model="callback-error")).admitted_total == 2
