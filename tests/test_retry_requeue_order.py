from __future__ import annotations

import asyncio
import os

import pytest

from essential_rate_limiter import DistributedRateLimiter, ModelLimits


@pytest.mark.asyncio
async def test_retry_to_front_is_admitted_before_older_standard_queue_entries(
    redis_limiters: tuple[DistributedRateLimiter, DistributedRateLimiter, str, object],
) -> None:
    limiter_one, _, namespace, redis_client = redis_limiters
    limits = ModelLimits(rpd=1)
    model = "gpt-5-retry-front"
    redis_url = os.getenv("TEST_REDIS_URL", "redis://localhost:6379/15")

    limiter_first = DistributedRateLimiter.redis_from_url(redis_url, namespace=namespace)
    limiter_second = DistributedRateLimiter.redis_from_url(redis_url, namespace=namespace)
    limiter_retry = DistributedRateLimiter.redis_from_url(redis_url, namespace=namespace)

    base = await limiter_one.acquire(
        model=model,
        limits=limits,
        estimated_tokens=1,
        job_id="base",
        busy_threshold_seconds=200000,
    )
    try:
        first_task = asyncio.create_task(
            limiter_first.acquire(
                model=model,
                limits=limits,
                estimated_tokens=1,
                job_id="first",
                busy_threshold_seconds=200000,
            )
        )
        await asyncio.sleep(0.05)
        second_task = asyncio.create_task(
            limiter_second.acquire(
                model=model,
                limits=limits,
                estimated_tokens=1,
                job_id="second",
                busy_threshold_seconds=200000,
            )
        )
        await asyncio.sleep(0.05)
        retry_task = asyncio.create_task(
            limiter_retry.acquire(
                model=model,
                limits=limits,
                estimated_tokens=1,
                job_id="retry",
                retry_to_front=True,
                busy_threshold_seconds=200000,
            )
        )

        _, _, standard_key, _, _ = limiter_one._backend._keys(model)
        deadline = asyncio.get_running_loop().time() + 3.0
        queue: list[tuple[str, float]] = []
        while asyncio.get_running_loop().time() < deadline:
            queue = await redis_client.zrange(standard_key, 0, -1, withscores=True)
            if len(queue) == 3:
                break
            await asyncio.sleep(0.05)

        # Scores now encode a per-owner fair tag, so only the order is contractual:
        # a retry keeps its front position ahead of older standard entries.
        assert [job for job, _ in queue] == ["retry", "first", "second"]

        for task in (first_task, second_task, retry_task):
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        await asyncio.sleep(0.1)
    finally:
        await base.release()
        await limiter_first.aclose()
        await limiter_second.aclose()
        await limiter_retry.aclose()
