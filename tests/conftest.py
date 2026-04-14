from __future__ import annotations

import os
import uuid
from collections.abc import AsyncIterator

import pytest

from essential_rate_limiter import DistributedRateLimiter

REDIS_URL = os.getenv("TEST_REDIS_URL", "redis://localhost:6379/15")
redis_asyncio = pytest.importorskip("redis.asyncio")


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
async def redis_client() -> AsyncIterator[object]:
    client = redis_asyncio.from_url(REDIS_URL, decode_responses=True)
    try:
        await client.ping()
    except Exception as exc:  # pragma: no cover
        await client.aclose()
        pytest.skip(f"Redis not available at {REDIS_URL}: {exc}")
    try:
        yield client
    finally:
        await client.aclose()


@pytest.fixture
async def redis_limiters(
    redis_client: object,
) -> AsyncIterator[tuple[DistributedRateLimiter, DistributedRateLimiter, str, object]]:
    namespace = f"erl-test-{uuid.uuid4().hex}"
    limiter_one = DistributedRateLimiter.redis_from_url(REDIS_URL, namespace=namespace)
    limiter_two = DistributedRateLimiter.redis_from_url(REDIS_URL, namespace=namespace)
    try:
        yield limiter_one, limiter_two, namespace, redis_client
    finally:
        await limiter_one.aclose()
        await limiter_two.aclose()
        await _delete_namespace(redis_client, namespace)
