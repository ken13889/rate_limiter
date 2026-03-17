import asyncio
import gc
import logging
from datetime import datetime, timezone
from email.utils import format_datetime
from typing import Any, cast

import pytest

import rate_limiter.rate_limiter as rate_limiter_module
from rate_limiter import AdaptiveRateSemaphore, CompositeTelemetrySink, InMemoryStateStore, NoopTelemetrySink, RedisStateStore, ScopePolicy, build_telemetry_from_env
from tests.fake_redis import FakeRedisClient, FakeRedisRuntime


class FakeClock:
    def __init__(self) -> None:
        self.value = 0.0

    def now(self) -> float:
        return self.value

    async def sleep(self, seconds: float) -> None:
        self.value += max(seconds, 0.0)
        await asyncio.sleep(0)


class RecordingTelemetry:
    def __init__(self) -> None:
        self.events: list[tuple[str, object]] = []

    def on_acquire_start(self, **kwargs: object) -> None:
        self.events.append(("start", kwargs))

    def on_acquire_granted(self, **kwargs: object) -> None:
        self.events.append(("granted", kwargs))

    def on_record_result(self, **kwargs: object) -> None:
        self.events.append(("record", kwargs))

    def on_high_load(self, event: object) -> None:
        self.events.append(("high_load", event))

    def on_stall(self, **kwargs: object) -> None:
        self.events.append(("stall", kwargs))

    def on_state_snapshot(self, **kwargs: object) -> None:
        self.events.append(("snapshot", kwargs))


class AsyncRecordingTelemetry:
    def __init__(self) -> None:
        self.events: list[str] = []

    async def on_acquire_start(self, **kwargs: object) -> None:
        self.events.append("start")

    async def on_acquire_granted(self, **kwargs: object) -> None:
        self.events.append("granted")

    async def on_record_result(self, **kwargs: object) -> None:
        self.events.append("record")

    async def on_high_load(self, event: object) -> None:
        self.events.append("high_load")

    async def on_stall(self, **kwargs: object) -> None:
        self.events.append("stall")

    async def on_state_snapshot(self, **kwargs: object) -> None:
        self.events.append("snapshot")


class BrokenStore:
    async def mutate(self, key: str, ttl_seconds: int, mutator):
        raise RuntimeError("store unavailable")

    async def current_time(self) -> float:
        raise RuntimeError("store unavailable")


class FailSecondMutateStore:
    def __init__(self) -> None:
        self._calls = 0
        self._state: dict[str, dict[str, str]] = {}

    async def mutate(self, key: str, ttl_seconds: int, mutator):
        self._calls += 1
        if self._calls == 2:
            raise RuntimeError("category store update failed")
        current = dict(self._state.get(key, {}))
        new_mapping, result = mutator(current, 100.0)
        if new_mapping is not None:
            self._state[key] = dict(new_mapping)
        return result

    async def current_time(self) -> float:
        return 100.0


@pytest.mark.asyncio
async def test_category_estimate_is_learned_after_record_result() -> None:
    clock = FakeClock()
    limiter = AdaptiveRateSemaphore(
        store=InMemoryStateStore(),
        clock=clock.now,
        sleep=clock.sleep,
    )

    first_tokens = await limiter.acquire(vendor="openai", model="gpt-5", category="chat")
    assert first_tokens == 0

    await limiter.record_result(
        vendor="openai",
        model="gpt-5",
        category="chat",
        estimated_tokens=first_tokens,
        actual_tokens=180,
        status_code=200,
    )

    second_tokens = await limiter.acquire(vendor="openai", model="gpt-5", category="chat")
    assert second_tokens == 180


@pytest.mark.asyncio
async def test_rate_limit_feedback_applies_cooldown() -> None:
    clock = FakeClock()
    limiter = AdaptiveRateSemaphore(
        store=InMemoryStateStore(),
        clock=clock.now,
        sleep=clock.sleep,
        default_policy=ScopePolicy(
            initial_request_rate=5.0,
            initial_token_rate=1000.0,
            max_request_rate=5.0,
            max_token_rate=1000.0,
        ),
    )

    await limiter.acquire(vendor="openai", model="gpt-5")
    await limiter.record_result(
        vendor="openai",
        model="gpt-5",
        status_code=429,
        headers={"retry-after": "2"},
    )

    acquired, wait_seconds = await limiter.try_acquire(vendor="openai", model="gpt-5")
    assert acquired is False
    assert wait_seconds >= 2.0


@pytest.mark.asyncio
async def test_rate_limit_without_headers_uses_discovery_backoff_and_default_cooldown() -> None:
    clock = FakeClock()
    limiter = AdaptiveRateSemaphore(
        store=InMemoryStateStore(),
        clock=clock.now,
        sleep=clock.sleep,
        default_policy=ScopePolicy(
            initial_request_rate=4.0,
            max_request_rate=8.0,
            initial_token_rate=400.0,
            max_token_rate=800.0,
            multiplicative_backoff=0.5,
            default_cooldown_seconds=3.0,
        ),
    )

    await limiter.record_result(
        vendor="google",
        model="gemini-2.5-pro",
        status_code=429,
    )

    state = await limiter.inspect_state(vendor="google", model="gemini-2.5-pro")
    acquired, wait_seconds = await limiter.try_acquire(
        vendor="google",
        model="gemini-2.5-pro",
    )

    assert state.request_rate == pytest.approx(2.0)
    assert state.token_rate == pytest.approx(200.0)
    assert state.cooldown_until == pytest.approx(3.0)
    assert acquired is False
    assert wait_seconds == pytest.approx(3.0)


@pytest.mark.asyncio
async def test_telemetry_is_optional_and_only_emits_when_configured() -> None:
    clock = FakeClock()
    telemetry = RecordingTelemetry()
    limiter = AdaptiveRateSemaphore(
        store=InMemoryStateStore(),
        clock=clock.now,
        sleep=clock.sleep,
        telemetry=telemetry,
    )

    tokens = await limiter.acquire(vendor="openai", model="gpt-5", estimated_tokens=12)
    await limiter.record_result(
        vendor="openai",
        model="gpt-5",
        estimated_tokens=tokens,
        actual_tokens=10,
        status_code=200,
    )

    event_names = [name for name, _ in telemetry.events]
    assert "start" in event_names
    assert "granted" in event_names
    assert "record" in event_names
    assert "snapshot" in event_names


@pytest.mark.asyncio
async def test_composite_telemetry_awaits_async_sinks() -> None:
    clock = FakeClock()
    telemetry = AsyncRecordingTelemetry()
    limiter = AdaptiveRateSemaphore(
        store=InMemoryStateStore(),
        clock=clock.now,
        sleep=clock.sleep,
        telemetry=CompositeTelemetrySink([telemetry]),
    )

    tokens = await limiter.acquire(vendor="openai", model="gpt-5", estimated_tokens=12)
    await limiter.record_result(
        vendor="openai",
        model="gpt-5",
        estimated_tokens=tokens,
        actual_tokens=10,
        status_code=200,
    )
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    await limiter.aclose()

    assert "start" in telemetry.events
    assert "granted" in telemetry.events
    assert "record" in telemetry.events
    assert "snapshot" in telemetry.events


def test_build_telemetry_from_env_returns_noop_when_disabled() -> None:
    sink = build_telemetry_from_env(env={})
    assert isinstance(sink, NoopTelemetrySink)


def test_build_telemetry_from_env_does_not_reuse_cached_sink_across_loggers(monkeypatch) -> None:
    class FakePrometheusTelemetrySink:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

    rate_limiter_module._ENV_TELEMETRY_CACHE.clear()
    monkeypatch.setattr(rate_limiter_module, "_PROMETHEUS_AVAILABLE", True)
    monkeypatch.setattr(rate_limiter_module, "PrometheusTelemetrySink", FakePrometheusTelemetrySink)

    env = {"RL_TELEMETRY_ENABLED": "1"}
    first_logger = logging.getLogger("tests.rate_limiter.telemetry.first")
    second_logger = logging.getLogger("tests.rate_limiter.telemetry.second")

    first = build_telemetry_from_env(env=env, logger=first_logger)
    second = build_telemetry_from_env(env=env, logger=second_logger)

    assert first is not second
    assert isinstance(first, CompositeTelemetrySink)
    assert isinstance(second, CompositeTelemetrySink)
    assert first._sinks[0] is second._sinks[0]
    assert getattr(first._sinks[1], "_logger") is first_logger
    assert getattr(second._sinks[1], "_logger") is second_logger


@pytest.mark.asyncio
async def test_redis_state_store_retries_watch_conflicts_and_preserves_updates() -> None:
    client = FakeRedisClient()
    store = RedisStateStore(cast(Any, client), watch_retry_limit=4)

    async def increment() -> int:
        def mutate(current: dict[str, str], now: float) -> tuple[dict[str, str], int]:
            next_value = int(current.get("count", "0")) + 1
            assert now >= 0
            return {"count": str(next_value)}, next_value

        return await store.mutate("scope", 30, mutate)

    results = await asyncio.gather(increment(), increment())

    assert sorted(results) == [1, 2]
    assert client.data["scope"]["count"] == "2"
    assert client.expiry["scope"] == 30
    assert client.watch_calls >= 2


@pytest.mark.asyncio
async def test_redis_state_store_raises_after_watch_retry_limit() -> None:
    client = FakeRedisClient(forced_watch_errors=3)
    store = RedisStateStore(cast(Any, client), watch_retry_limit=2)

    with pytest.raises(RuntimeError, match="high contention"):
        await store.mutate("scope", 30, lambda current, now: ({"value": "1"}, None))


@pytest.mark.asyncio
async def test_redis_state_store_aclose_delegates_to_client() -> None:
    client = FakeRedisClient()
    store = RedisStateStore(cast(Any, client))

    await store.aclose()

    assert client.closed is True


def test_redis_state_store_from_url_uses_runtime_factory(monkeypatch) -> None:
    monkeypatch.setattr(rate_limiter_module, "_REDIS_AVAILABLE", True)
    monkeypatch.setattr(rate_limiter_module, "_RedisRuntime", FakeRedisRuntime)

    store = RedisStateStore.from_url("redis://cache.local/0", socket_timeout=1.5)

    assert isinstance(store, RedisStateStore)
    assert FakeRedisRuntime.last_url == "redis://cache.local/0"
    assert FakeRedisRuntime.last_kwargs == {
        "socket_timeout": 1.5,
        "decode_responses": True,
    }


@pytest.mark.asyncio
async def test_try_acquire_raises_when_store_raises_by_default() -> None:
    limiter = AdaptiveRateSemaphore(store=BrokenStore())

    with pytest.raises(RuntimeError, match="store unavailable"):
        await limiter.try_acquire(vendor="openai", model="gpt-5")


@pytest.mark.asyncio
async def test_try_acquire_fail_open_when_explicitly_enabled() -> None:
    limiter = AdaptiveRateSemaphore(store=BrokenStore(), fail_open_on_error=True)

    acquired, wait_seconds = await limiter.try_acquire(vendor="openai", model="gpt-5")

    assert acquired is True
    assert wait_seconds == 0.0


@pytest.mark.asyncio
async def test_try_acquire_raises_when_fail_open_disabled() -> None:
    limiter = AdaptiveRateSemaphore(
        store=BrokenStore(),
        fail_open_on_error=False,
    )

    with pytest.raises(RuntimeError, match="store unavailable"):
        await limiter.try_acquire(vendor="openai", model="gpt-5")


@pytest.mark.asyncio
async def test_scope_values_are_strictly_validated_by_default() -> None:
    limiter = AdaptiveRateSemaphore(store=InMemoryStateStore())

    with pytest.raises(ValueError, match="vendor must be a non-empty string"):
        await limiter.try_acquire(vendor="", model="gpt-5")


@pytest.mark.asyncio
async def test_scope_values_can_fall_back_when_strict_validation_disabled() -> None:
    limiter = AdaptiveRateSemaphore(
        store=InMemoryStateStore(),
        strict_scope_validation=False,
    )

    acquired, wait_seconds = await limiter.try_acquire(vendor="", model="gpt-5")

    assert acquired is True
    assert wait_seconds == 0.0


@pytest.mark.asyncio
async def test_redis_state_store_current_time_uses_redis_time_command() -> None:
    client = FakeRedisClient(current_time_seconds=1234.25)
    store = RedisStateStore(cast(Any, client))

    current_time = await store.current_time()

    assert current_time == pytest.approx(1234.25)
    assert client.time_calls == 1


@pytest.mark.asyncio
async def test_try_acquire_uses_store_time_for_shared_state() -> None:
    client = FakeRedisClient(current_time_seconds=50.0)
    store = RedisStateStore(cast(Any, client))
    limiter = AdaptiveRateSemaphore(
        store=store,
        jitter_seconds=0.0,
        default_policy=ScopePolicy(
            initial_request_rate=2.0,
            max_request_rate=2.0,
            initial_token_rate=10_000.0,
            max_token_rate=10_000.0,
        ),
    )

    acquired, wait_seconds = await limiter.try_acquire(vendor="openai", model="gpt-5")

    assert acquired is True
    assert wait_seconds == 0.0
    scope_state = client.data["adaptive-rate:vendor:openai"]
    assert float(scope_state["next_request_at"]) == pytest.approx(50.5)
    assert float(scope_state["updated_at"]) == pytest.approx(50.0)
    assert client.time_calls == 1


@pytest.mark.asyncio
async def test_try_acquire_refreshes_store_time_after_watch_retry() -> None:
    client = FakeRedisClient(forced_watch_errors=1, time_sequence=[50.0, 60.0])
    store = RedisStateStore(cast(Any, client), watch_retry_limit=3)
    limiter = AdaptiveRateSemaphore(
        store=store,
        jitter_seconds=0.0,
        default_policy=ScopePolicy(
            initial_request_rate=2.0,
            max_request_rate=2.0,
            initial_token_rate=10_000.0,
            max_token_rate=10_000.0,
        ),
    )

    acquired, wait_seconds = await limiter.try_acquire(vendor="openai", model="gpt-5")

    assert acquired is True
    assert wait_seconds == 0.0
    scope_state = client.data["adaptive-rate:vendor:openai"]
    assert float(scope_state["next_request_at"]) == pytest.approx(60.5)
    assert float(scope_state["updated_at"]) == pytest.approx(60.0)
    assert client.time_calls == 2


@pytest.mark.asyncio
async def test_record_result_uses_store_time_for_cooldown_state() -> None:
    client = FakeRedisClient(current_time_seconds=25.0)
    store = RedisStateStore(cast(Any, client))
    limiter = AdaptiveRateSemaphore(store=store)

    await limiter.record_result(
        vendor="openai",
        model="gpt-5",
        status_code=429,
        headers={"retry-after": "2"},
    )

    scope_state = client.data["adaptive-rate:vendor:openai"]
    assert float(scope_state["cooldown_until"]) == pytest.approx(27.0)
    assert float(scope_state["updated_at"]) == pytest.approx(25.0)
    assert client.time_calls == 1


@pytest.mark.asyncio
async def test_record_result_resolves_http_date_retry_after_against_store_time() -> None:
    client = FakeRedisClient(current_time_seconds=100.0)
    store = RedisStateStore(cast(Any, client))
    limiter = AdaptiveRateSemaphore(store=store)
    retry_after = format_datetime(datetime.fromtimestamp(130.0, tz=timezone.utc), usegmt=True)

    await limiter.record_result(
        vendor="openai",
        model="gpt-5",
        status_code=429,
        headers={"retry-after": retry_after},
    )

    scope_state = client.data["adaptive-rate:vendor:openai"]
    assert float(scope_state["cooldown_until"]) == pytest.approx(130.0)
    assert client.time_calls == 1


@pytest.mark.asyncio
async def test_record_result_refreshes_store_time_after_watch_retry() -> None:
    client = FakeRedisClient(forced_watch_errors=1, time_sequence=[100.0, 120.0])
    store = RedisStateStore(cast(Any, client), watch_retry_limit=3)
    limiter = AdaptiveRateSemaphore(store=store)

    await limiter.record_result(
        vendor="openai",
        model="gpt-5",
        status_code=429,
        headers={"retry-after": "2"},
    )

    scope_state = client.data["adaptive-rate:vendor:openai"]
    assert float(scope_state["cooldown_until"]) == pytest.approx(122.0)
    assert float(scope_state["updated_at"]) == pytest.approx(120.0)
    assert client.time_calls == 2


@pytest.mark.asyncio
async def test_header_only_throttling_applies_backoff_without_429() -> None:
    limiter = AdaptiveRateSemaphore(
        store=InMemoryStateStore(),
        default_policy=ScopePolicy(
            initial_request_rate=10.0,
            max_request_rate=10.0,
            initial_token_rate=1_000.0,
            max_token_rate=1_000.0,
            multiplicative_backoff=0.5,
        ),
    )

    await limiter.record_result(
        vendor="openai",
        model="gpt-5",
        status_code=503,
        headers={"retry-after": "2"},
    )

    state = await limiter.inspect_state(vendor="openai", model="gpt-5")
    assert state.request_rate == pytest.approx(5.0)
    assert state.token_rate == pytest.approx(500.0)
    assert state.failure_count == 1
    assert state.success_count == 0
    assert state.cooldown_until > 0.0


@pytest.mark.asyncio
async def test_recent_peer_success_activates_model_cap_without_backing_off_vendor() -> None:
    clock = FakeClock()
    store = InMemoryStateStore()
    limiter = AdaptiveRateSemaphore(
        store=store,
        clock=clock.now,
        sleep=clock.sleep,
        default_policy=ScopePolicy(
            initial_request_rate=4.0,
            max_request_rate=4.0,
            initial_token_rate=4_000.0,
            max_token_rate=4_000.0,
        ),
    )

    clock.value = 10.0
    await limiter.record_result(
        vendor="openai",
        model="gpt-4o",
        status_code=200,
    )

    clock.value = 11.0
    await limiter.record_result(
        vendor="openai",
        model="gpt-5",
        status_code=429,
    )

    vendor_state = await limiter.inspect_vendor_state(vendor="openai")
    constrained = await limiter.inspect_state(vendor="openai", model="gpt-5")
    unconstrained = await limiter.inspect_state(vendor="openai", model="gpt-4o")
    raw = store._state["adaptive-rate:vendor:openai"]

    assert vendor_state.request_rate == pytest.approx(4.0)
    assert constrained.request_rate == pytest.approx(2.0)
    assert unconstrained.request_rate == pytest.approx(4.0)
    assert raw["model:gpt-5:active"] == "1"
    assert raw["model:gpt-4o:active"] == "0"


@pytest.mark.asyncio
async def test_stale_cross_model_signal_does_not_create_new_model_cap() -> None:
    clock = FakeClock()
    store = InMemoryStateStore()
    limiter = AdaptiveRateSemaphore(
        store=store,
        clock=clock.now,
        sleep=clock.sleep,
        default_policy=ScopePolicy(
            initial_request_rate=4.0,
            max_request_rate=4.0,
            initial_token_rate=4_000.0,
            max_token_rate=4_000.0,
        ),
    )

    clock.value = 10.0
    await limiter.record_result(
        vendor="openai",
        model="gpt-5",
        status_code=429,
    )

    clock.value = 200.0
    await limiter.record_result(
        vendor="openai",
        model="gpt-4o",
        status_code=200,
    )

    vendor_state = await limiter.inspect_vendor_state(vendor="openai")
    second_state = await limiter.inspect_state(vendor="openai", model="gpt-4o")
    raw = store._state["adaptive-rate:vendor:openai"]

    assert vendor_state.request_rate == pytest.approx(2.5)
    assert second_state.request_rate == pytest.approx(vendor_state.request_rate)
    assert raw["model:gpt-5:active"] == "0"
    assert raw["model:gpt-4o:active"] == "0"


@pytest.mark.asyncio
async def test_non_rate_limit_server_errors_do_not_increase_learned_rates() -> None:
    limiter = AdaptiveRateSemaphore(
        store=InMemoryStateStore(),
        default_policy=ScopePolicy(
            initial_request_rate=1.0,
            max_request_rate=10.0,
            initial_token_rate=100.0,
            max_token_rate=1_000.0,
        ),
    )

    await limiter.record_result(
        vendor="openai",
        model="gpt-5",
        status_code=503,
    )

    state = await limiter.inspect_state(vendor="openai", model="gpt-5")
    assert state.request_rate == pytest.approx(1.0)
    assert state.token_rate == pytest.approx(100.0)
    assert state.success_count == 0
    assert state.failure_count == 0


@pytest.mark.asyncio
async def test_unknown_record_result_outcome_is_neutral() -> None:
    limiter = AdaptiveRateSemaphore(
        store=InMemoryStateStore(),
        default_policy=ScopePolicy(
            initial_request_rate=1.0,
            max_request_rate=10.0,
            initial_token_rate=100.0,
            max_token_rate=1_000.0,
        ),
    )

    await limiter.record_result(
        vendor="openai",
        model="gpt-5",
    )

    state = await limiter.inspect_state(vendor="openai", model="gpt-5")
    assert state.request_rate == pytest.approx(1.0)
    assert state.token_rate == pytest.approx(100.0)
    assert state.success_count == 0
    assert state.failure_count == 0


@pytest.mark.asyncio
async def test_non_rate_limit_client_errors_do_not_increase_learned_rates() -> None:
    limiter = AdaptiveRateSemaphore(
        store=InMemoryStateStore(),
        default_policy=ScopePolicy(
            initial_request_rate=1.0,
            max_request_rate=10.0,
            initial_token_rate=100.0,
            max_token_rate=1_000.0,
        ),
    )

    await limiter.record_result(
        vendor="openai",
        model="gpt-5",
        status_code=400,
        error_message="bad request",
    )

    state = await limiter.inspect_state(vendor="openai", model="gpt-5")
    assert state.request_rate == pytest.approx(1.0)
    assert state.token_rate == pytest.approx(100.0)
    assert state.success_count == 0
    assert state.failure_count == 0


@pytest.mark.asyncio
async def test_concurrent_acquire_serializes_under_heavy_contention() -> None:
    clock = FakeClock()
    limiter = AdaptiveRateSemaphore(
        store=InMemoryStateStore(),
        clock=clock.now,
        sleep=clock.sleep,
        jitter_seconds=0.0,
        default_policy=ScopePolicy(
            initial_request_rate=1.0,
            max_request_rate=1.0,
            initial_token_rate=10_000.0,
            max_token_rate=10_000.0,
        ),
    )

    async def acquire_once() -> float:
        await limiter.acquire(vendor="openai", model="gpt-5")
        return clock.now()

    first_finished_at, second_finished_at = await asyncio.gather(acquire_once(), acquire_once())

    assert sorted((first_finished_at, second_finished_at)) == [0.0, 1.0]


@pytest.mark.asyncio
async def test_vendor_limit_is_shared_across_models() -> None:
    clock = FakeClock()
    limiter = AdaptiveRateSemaphore(
        store=InMemoryStateStore(),
        clock=clock.now,
        sleep=clock.sleep,
        jitter_seconds=0.0,
        default_policy=ScopePolicy(
            initial_request_rate=1.0,
            max_request_rate=1.0,
            initial_token_rate=10_000.0,
            max_token_rate=10_000.0,
        ),
    )

    async def acquire_once(model: str) -> float:
        await limiter.acquire(vendor="openai", model=model)
        return clock.now()

    first_finished_at, second_finished_at = await asyncio.gather(
        acquire_once("gpt-5"),
        acquire_once("gpt-4o"),
    )

    assert sorted((first_finished_at, second_finished_at)) == [0.0, 1.0]


@pytest.mark.asyncio
async def test_in_memory_state_store_does_not_retain_dead_locks() -> None:
    store = InMemoryStateStore()

    for index in range(8):
        await store.mutate(
            f"scope:{index}",
            1,
            lambda current, now: ({"value": str(len(current) + 1)}, None),
        )

    gc.collect()

    assert len(store._locks) == 0


@pytest.mark.asyncio
async def test_record_result_keeps_header_driven_rate_without_exploration_overshoot() -> None:
    limiter = AdaptiveRateSemaphore(
        store=InMemoryStateStore(),
        default_policy=ScopePolicy(
            initial_request_rate=1.0,
            max_request_rate=10.0,
            initial_token_rate=100.0,
            max_token_rate=1_000.0,
            exploration_probability=1.0,
            exploration_multiplier=5.0,
        ),
    )

    await limiter.record_result(
        vendor="openai",
        model="gpt-5",
        estimated_tokens=10,
        actual_tokens=10,
        status_code=200,
        headers={
            "x-ratelimit-remaining-requests": "90",
            "x-ratelimit-reset-requests": "30",
            "x-ratelimit-remaining-tokens": "900",
            "x-ratelimit-reset-tokens": "30",
        },
    )

    state = await limiter.inspect_state(vendor="openai", model="gpt-5")
    assert state.request_rate == pytest.approx(1.7)


@pytest.mark.asyncio
async def test_record_result_with_headers_increments_success_count_once() -> None:
    limiter = AdaptiveRateSemaphore(store=InMemoryStateStore())

    await limiter.record_result(
        vendor="openai",
        model="gpt-5",
        status_code=200,
        headers={
            "x-ratelimit-remaining-requests": "99",
            "x-ratelimit-reset-requests": "60s",
        },
    )

    state = await limiter.inspect_state(vendor="openai", model="gpt-5")
    assert state.success_count == 1
    assert state.failure_count == 0


@pytest.mark.asyncio
async def test_record_result_uses_exploration_steps_only_without_headers() -> None:
    limiter = AdaptiveRateSemaphore(
        store=InMemoryStateStore(),
        default_policy=ScopePolicy(
            initial_request_rate=1.0,
            max_request_rate=10.0,
            initial_token_rate=100.0,
            max_token_rate=1_000.0,
            startup_successes=0,
            request_additive_increase=0.2,
            token_additive_increase=50.0,
            exploration_probability=1.0,
            exploration_multiplier=2.0,
        ),
    )

    await limiter.record_result(
        vendor="openai",
        model="gpt-5",
        estimated_tokens=10,
        actual_tokens=10,
        status_code=200,
    )

    state = await limiter.inspect_state(vendor="openai", model="gpt-5")
    assert state.request_rate == pytest.approx(1.4)
    assert state.token_rate == pytest.approx(200.0)


@pytest.mark.asyncio
async def test_adaptive_ceiling_grows_only_on_successes() -> None:
    limiter = AdaptiveRateSemaphore(
        store=InMemoryStateStore(),
        default_policy=ScopePolicy(
            initial_request_rate=1.0,
            max_request_rate=1.0,
            initial_token_rate=100.0,
            max_token_rate=100.0,
            absolute_max_request_rate=4.0,
            absolute_max_token_rate=400.0,
            ceiling_sustain_successes=2,
            ceiling_min_interval_seconds=0.0,
            startup_successes=0,
            request_additive_increase=0.2,
            token_additive_increase=20.0,
        ),
    )

    for _ in range(5):
        await limiter.record_result(
            vendor="openai",
            model="gpt-5",
            actual_tokens=100,
            status_code=200,
        )

    before_error = await limiter.inspect_state(vendor="openai", model="gpt-5")
    assert before_error.ceiling_request_rate == pytest.approx(1.44)

    await limiter.record_result(
        vendor="openai",
        model="gpt-5",
        status_code=503,
    )

    after_error = await limiter.inspect_state(vendor="openai", model="gpt-5")
    assert after_error.ceiling_request_rate == pytest.approx(before_error.ceiling_request_rate)
    assert after_error.ceiling_token_rate == pytest.approx(before_error.ceiling_token_rate)
    assert after_error.ceiling_consecutive_at_max == 0


@pytest.mark.asyncio
async def test_record_result_keeps_core_state_when_category_update_fails(caplog) -> None:
    limiter = AdaptiveRateSemaphore(store=FailSecondMutateStore())

    with caplog.at_level(logging.WARNING):
        await limiter.record_result(
            vendor="openai",
            model="gpt-5",
            category="chat",
            actual_tokens=180,
            status_code=200,
        )

    state = await limiter.inspect_state(vendor="openai", model="gpt-5")
    category_ema, category_count = await limiter.inspect_category_tokens(
        vendor="openai",
        model="gpt-5",
        category="chat",
    )

    assert state.success_count == 1
    assert state.request_rate == pytest.approx(1.25)
    assert category_ema == 0.0
    assert category_count == 0
    assert any(
        "category token update failed after core state commit" in record.message
        for record in caplog.records
    )


# -- Issue fix: PrometheusTelemetrySink double-instantiation ----------------


def test_prometheus_sink_can_be_instantiated_twice_with_same_namespace() -> None:
    CollectorRegistry = pytest.importorskip("prometheus_client").CollectorRegistry

    registry = CollectorRegistry()

    first = rate_limiter_module.PrometheusTelemetrySink(
        namespace="dup_test",
        registry=registry,
        logger=None,
        log_events=False,
    )
    second = rate_limiter_module.PrometheusTelemetrySink(
        namespace="dup_test",
        registry=registry,
        logger=None,
        log_events=False,
    )

    # Both instances share the same underlying metrics.
    assert first._requests_total is second._requests_total
    assert first._learned_request_rate is second._learned_request_rate


def test_prometheus_sink_rejects_conflicting_histogram_buckets() -> None:
    CollectorRegistry = pytest.importorskip("prometheus_client").CollectorRegistry

    registry = CollectorRegistry()

    rate_limiter_module.PrometheusTelemetrySink(
        namespace="dup_test_conflict",
        registry=registry,
        wait_seconds_buckets=(0.1, 0.2),
        logger=None,
        log_events=False,
    )

    with pytest.raises(ValueError, match="Duplicated timeseries"):
        rate_limiter_module.PrometheusTelemetrySink(
            namespace="dup_test_conflict",
            registry=registry,
            wait_seconds_buckets=(1.0, 2.0),
            logger=None,
            log_events=False,
        )


# -- Issue fix: IETF RateLimit header parsing -------------------------------


def test_parse_rate_limit_headers_recognizes_ietf_headers() -> None:
    from rate_limiter.rate_limiter import parse_rate_limit_headers

    snapshot = parse_rate_limit_headers({
        "RateLimit-Limit": "100",
        "RateLimit-Remaining": "42",
        "RateLimit-Reset": "30",
    })

    assert snapshot.request_limit == 100.0
    assert snapshot.request_remaining == 42.0
    assert snapshot.request_reset_seconds == 30.0
    assert snapshot.has_any_signal is True


def test_parse_rate_limit_headers_recognizes_structured_ietf_headers() -> None:
    from rate_limiter.rate_limiter import parse_rate_limit_headers

    snapshot = parse_rate_limit_headers({
        "RateLimit-Limit": "100;w=60, 1000;w=3600",
        "RateLimit-Remaining": "42",
        "RateLimit-Reset": "30, 3600",
    })

    assert snapshot.request_limit == 100.0
    assert snapshot.request_remaining == 42.0
    assert snapshot.request_reset_seconds == 30.0


def test_parse_rate_limit_headers_preserves_http_date_retry_after() -> None:
    from rate_limiter.rate_limiter import parse_rate_limit_headers

    retry_after = format_datetime(datetime.fromtimestamp(130.0, tz=timezone.utc), usegmt=True)
    snapshot = parse_rate_limit_headers({"Retry-After": retry_after})

    assert snapshot.retry_after_seconds is None
    assert snapshot.retry_after_at == pytest.approx(130.0)


def test_parse_rate_limit_headers_openai_takes_precedence_over_ietf() -> None:
    from rate_limiter.rate_limiter import parse_rate_limit_headers

    snapshot = parse_rate_limit_headers({
        "x-ratelimit-limit-requests": "200",
        "x-ratelimit-remaining-requests": "80",
        "x-ratelimit-reset-requests": "60s",
        "RateLimit-Limit": "100",
        "RateLimit-Remaining": "42",
        "RateLimit-Reset": "30",
    })

    assert snapshot.request_limit == 200.0
    assert snapshot.request_remaining == 80.0
    assert snapshot.request_reset_seconds == 60.0


# -- Issue fix: CompositeTelemetrySink logs failures -------------------------


def test_composite_telemetry_logs_sync_sink_failures(caplog) -> None:
    class FailingSink(rate_limiter_module.NoopTelemetrySink):
        def on_acquire_start(self, **kwargs: object) -> None:
            raise RuntimeError("boom")

    composite = rate_limiter_module.CompositeTelemetrySink([FailingSink()])
    with caplog.at_level(logging.WARNING):
        composite.on_acquire_start(
            vendor="v",
            model="m",
            category=None,
            estimated_tokens=0,
        )

    assert any("boom" in record.message for record in caplog.records)


@pytest.mark.asyncio
async def test_composite_telemetry_logs_async_sink_failures(caplog) -> None:
    class AsyncFailingSink(rate_limiter_module.NoopTelemetrySink):
        async def on_acquire_start(self, **kwargs: object) -> None:  # type: ignore[override]
            raise RuntimeError("async boom")

    composite = rate_limiter_module.CompositeTelemetrySink([AsyncFailingSink()])
    with caplog.at_level(logging.WARNING):
        awaitable = composite.on_acquire_start(
            vendor="v",
            model="m",
            category=None,
            estimated_tokens=0,
        )
        if awaitable is not None:
            await awaitable

    assert any("async boom" in record.message for record in caplog.records)


def test_combine_telemetry_sinks_keeps_custom_noop_subclasses() -> None:
    class CustomSink(rate_limiter_module.NoopTelemetrySink):
        def on_high_load(self, event: object) -> None:
            return None

    sink = rate_limiter_module.combine_telemetry_sinks(CustomSink())

    assert isinstance(sink, CustomSink)
