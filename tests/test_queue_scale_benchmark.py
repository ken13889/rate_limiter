from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

import pytest

from essential_rate_limiter import DistributedRateLimiter, ModelLimits

QUEUE_SIZE = int(os.getenv("QUEUE_SCALE_BENCHMARK_SIZE", "1000"))
TIMEOUT_SECONDS = float(os.getenv("QUEUE_SCALE_BENCHMARK_TIMEOUT_SECONDS", "55.0"))
RUN_QUEUE_SCALE_BENCHMARK = os.getenv("RUN_QUEUE_SCALE_BENCHMARK", "").strip() == "1"

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(
        not RUN_QUEUE_SCALE_BENCHMARK,
        reason=(
            "Set RUN_QUEUE_SCALE_BENCHMARK=1 to run the bounded Redis queue-scale benchmark."
        ),
    ),
]


async def _delete_namespace(client: object, namespace: str) -> None:
    cursor = 0
    pattern = f"{namespace}:*"
    while True:
        cursor, keys = await client.scan(cursor=cursor, match=pattern, count=500)
        if keys:
            await client.delete(*keys)
        if cursor == 0:
            return


async def _redis_now_ms(redis_client: object) -> int:
    seconds, microseconds = await redis_client.time()
    return (int(seconds) * 1000) + int(microseconds // 1000)


async def _seed_fixed_queue(
    limiter: DistributedRateLimiter,
    redis_client: object,
    *,
    namespace: str,
    model: str,
    limits: ModelLimits,
    queue_size: int,
) -> float:
    backend = limiter._backend
    state_key, _, standard_key, queued_lease_key, _ = backend._keys(model)
    now_ms = await _redis_now_ms(redis_client)
    idle_ttl_ms = 600_000
    queued_deadline_ms = now_ms + idle_ttl_ms

    started = time.perf_counter()
    await redis_client.hset(
        state_key,
        mapping={
            "model": model,
            "config_signature": limits.config_signature,
            "idle_ttl_ms": idle_ttl_ms,
            "request_next_free_ms": 0,
            "token_next_free_ms": 0,
            "day_next_free_ms": 0,
            "queue_seq": queue_size,
            "retry_queue_seq": 0,
        },
    )

    await _seed_jobs(
        redis_client,
        namespace=namespace,
        model=model,
        standard_key=standard_key,
        queued_lease_key=queued_lease_key,
        queue_size=queue_size,
        now_ms=now_ms,
        idle_ttl_ms=idle_ttl_ms,
        queued_deadline_ms=queued_deadline_ms,
        job_prefix="fixed-job",
    )
    return time.perf_counter() - started


async def _seed_adaptive_queue(
    limiter: DistributedRateLimiter,
    redis_client: object,
    *,
    namespace: str,
    model: str,
    limits: ModelLimits,
    queue_size: int,
) -> float:
    backend = limiter._backend
    state_key, _, standard_key, queued_lease_key, _ = backend._keys(model)
    now_ms = await _redis_now_ms(redis_client)
    idle_ttl_ms = 600_000
    queued_deadline_ms = now_ms + idle_ttl_ms

    started = time.perf_counter()
    await redis_client.hset(
        state_key,
        mapping={
            "model": model,
            "mode": "adaptive",
            "config_signature": backend.settings.adaptive_policy.config_signature,
            "idle_ttl_ms": idle_ttl_ms,
            "request_next_free_ms": 0,
            "token_next_free_ms": 0,
            "day_next_free_ms": 0,
            "queue_seq": queue_size,
            "retry_queue_seq": 0,
            "adaptive_target_rpm": 30.0,
            "adaptive_effective_rpm": 30.0,
            "adaptive_rpm": 30.0,
            "adaptive_avg_ms_per_token": 25.0,
            "adaptive_avg_service_tokens": 256.0,
        },
    )

    await _seed_jobs(
        redis_client,
        namespace=namespace,
        model=model,
        standard_key=standard_key,
        queued_lease_key=queued_lease_key,
        queue_size=queue_size,
        now_ms=now_ms,
        idle_ttl_ms=idle_ttl_ms,
        queued_deadline_ms=queued_deadline_ms,
        job_prefix="adaptive-job",
    )
    return time.perf_counter() - started


async def _seed_jobs(
    redis_client: object,
    *,
    namespace: str,
    model: str,
    standard_key: str,
    queued_lease_key: str,
    queue_size: int,
    now_ms: int,
    idle_ttl_ms: int,
    queued_deadline_ms: int,
    job_prefix: str,
) -> None:
    batch_size = 200
    for batch_start in range(0, queue_size, batch_size):
        pipeline = redis_client.pipeline(transaction=False)
        for index in range(batch_start, min(batch_start + batch_size, queue_size)):
            seq = index + 1
            job_id = f"{job_prefix}-{seq:04d}"
            job_key = f"{namespace}:job:{job_id}"
            pipeline.hset(
                job_key,
                mapping={
                    "model": model,
                    "estimated_tokens": 100,
                    "priority": "0",
                    "submitted_at_ms": now_ms - 1000,
                    "state": "queued",
                    "seq": seq,
                },
            )
            pipeline.zadd(standard_key, {job_id: seq})
            pipeline.zadd(queued_lease_key, {job_id: queued_deadline_ms})
            pipeline.pexpire(job_key, idle_ttl_ms)
        await pipeline.execute()


async def _measure(
    label: str,
    awaitable_factory: Callable[[], Awaitable[Any]],
) -> tuple[float, Any]:
    del label
    started = time.perf_counter()
    result = await awaitable_factory()
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return round(elapsed_ms, 2), result


async def _scenario_metrics(
    limiter: DistributedRateLimiter,
    *,
    model: str,
    limits: ModelLimits,
) -> dict[str, Any]:
    backend = limiter._backend

    estimate_ms, estimate = await _measure(
        "estimate",
        lambda: limiter.estimate(
            model=model,
            limits=limits,
            estimated_tokens=100,
            busy_threshold_seconds=3600.0,
        ),
    )
    stats_ms, stats_payload = await _measure(
        "stats",
        lambda: limiter.stats(
            model=model,
            limits=limits,
            estimated_tokens=100,
            busy_threshold_seconds=3600.0,
        ),
    )
    acquire_once_ms, acquire_payload = await _measure(
        "acquire_once",
        lambda: backend._acquire_once(
            model=model,
            limits=limits,
            estimated_tokens=100,
            priority=False,
            retry_to_front=False,
            busy_threshold_seconds=3600.0,
            job_id=f"probe-{model}",
        ),
    )

    action = acquire_payload[0]
    if action == "wait":
        await backend.cancel(model=model, job_id=f"probe-{model}")

    stats_estimate, snapshot = stats_payload
    return {
        "estimate_ms": estimate_ms,
        "estimate_eta_seconds": round(estimate.eta_seconds, 3),
        "estimate_queue_position": estimate.queue_position,
        "stats_ms": stats_ms,
        "stats_eta_seconds": round(stats_estimate.eta_seconds, 3),
        "stats_queue_position": stats_estimate.queue_position,
        "snapshot_queue_depth": snapshot.priority_depth + snapshot.standard_depth,
        "snapshot_running_count": snapshot.running_count,
        "acquire_once_ms": acquire_once_ms,
        "acquire_once_action": action,
    }


@pytest.mark.timeout(60)
async def test_queue_scale_benchmark_1000_depth(redis_client: object) -> None:
    async def _run() -> None:
        namespace = f"erl-queue-benchmark-{uuid.uuid4().hex}"
        limiter = DistributedRateLimiter.redis_from_url(
            os.getenv("TEST_REDIS_URL", "redis://localhost:6379/15"),
            namespace=namespace,
        )
        fixed_limits = ModelLimits(rpm=60, tpm=60_000)
        adaptive_limits = ModelLimits()
        fixed_model = "gpt-5-fixed-benchmark"
        adaptive_model = "gpt-5-adaptive-benchmark"

        try:
            started = time.perf_counter()
            fixed_seed_seconds = await _seed_fixed_queue(
                limiter,
                redis_client,
                namespace=namespace,
                model=fixed_model,
                limits=fixed_limits,
                queue_size=QUEUE_SIZE,
            )
            adaptive_seed_seconds = await _seed_adaptive_queue(
                limiter,
                redis_client,
                namespace=namespace,
                model=adaptive_model,
                limits=adaptive_limits,
                queue_size=QUEUE_SIZE,
            )
            fixed_metrics = await _scenario_metrics(
                limiter,
                model=fixed_model,
                limits=fixed_limits,
            )
            adaptive_metrics = await _scenario_metrics(
                limiter,
                model=adaptive_model,
                limits=adaptive_limits,
            )
            elapsed_seconds = time.perf_counter() - started

            payload = {
                "queue_size": QUEUE_SIZE,
                "timeout_budget_seconds": TIMEOUT_SECONDS,
                "elapsed_seconds": round(elapsed_seconds, 3),
                "fixed_seed_seconds": round(fixed_seed_seconds, 3),
                "adaptive_seed_seconds": round(adaptive_seed_seconds, 3),
                "fixed": fixed_metrics,
                "adaptive": adaptive_metrics,
            }
            print(json.dumps(payload, indent=2, sort_keys=True))

            assert fixed_metrics["snapshot_queue_depth"] == QUEUE_SIZE
            assert adaptive_metrics["snapshot_queue_depth"] == QUEUE_SIZE
            assert fixed_metrics["estimate_queue_position"] == QUEUE_SIZE + 1
            assert adaptive_metrics["estimate_queue_position"] == QUEUE_SIZE + 1
        finally:
            await limiter.aclose()
            await _delete_namespace(redis_client, namespace)

    await asyncio.wait_for(_run(), timeout=TIMEOUT_SECONDS)