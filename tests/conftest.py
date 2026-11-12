from __future__ import annotations

import os
import uuid
from collections.abc import AsyncIterator

import pytest

from essential_rate_limiter import DistributedRateLimiter

_DEFAULT_REDIS_URL = "redis://localhost:6379/15"
REDIS_URL = os.getenv("TEST_REDIS_URL", _DEFAULT_REDIS_URL)
redis_asyncio = pytest.importorskip("redis.asyncio")


@pytest.fixture(scope="session", autouse=True)
def _one_redis_endpoint():
    """Point legacy hardcoded default URLs at ``TEST_REDIS_URL``.

    Some older integration tests pass the default URL straight to the factory instead
    of using the ``redis_client`` fixture. When ``TEST_REDIS_URL`` selects another
    port, those tests talk to a different server than the fixture they assert
    against. Rewriting the factory argument keeps one session on one server.
    """
    if REDIS_URL == _DEFAULT_REDIS_URL:
        yield
        return
    from essential_rate_limiter.redis_backend import RedisBackend

    original_backend = RedisBackend.__dict__["from_url"]
    original_limiter = DistributedRateLimiter.__dict__["redis_from_url"]

    def rewrite(url: str) -> str:
        return REDIS_URL if url == _DEFAULT_REDIS_URL else url

    def backend_from_url(cls, url: str, **kwargs: object):
        return original_backend.__func__(cls, rewrite(url), **kwargs)  # type: ignore[attr-defined]

    def limiter_from_url(cls, url: str, **kwargs: object):
        return original_limiter.__func__(cls, rewrite(url), **kwargs)  # type: ignore[attr-defined]

    RedisBackend.from_url = classmethod(backend_from_url)  # type: ignore[method-assign]
    DistributedRateLimiter.redis_from_url = classmethod(limiter_from_url)  # type: ignore[method-assign]
    try:
        yield
    finally:
        RedisBackend.from_url = original_backend  # type: ignore[method-assign]
        DistributedRateLimiter.redis_from_url = original_limiter  # type: ignore[method-assign]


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
