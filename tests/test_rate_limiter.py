import asyncio

import pytest

from rate_limiter import AdaptiveRateSemaphore, InMemoryStateStore, NoopTelemetrySink, ScopePolicy, VendorPolicy, build_telemetry_from_env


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


def test_build_telemetry_from_env_returns_noop_when_disabled() -> None:
    sink = build_telemetry_from_env(env={})
    assert isinstance(sink, NoopTelemetrySink)
