"""Distributed adaptive API rate limiter.

This module provides a semaphore-like async limiter that:
1) learns vendor-wide limits from response headers when available,
2) discovers safe throughput with AIMD-style feedback when headers are absent,
3) infers tighter per-model caps only from fresh cross-model evidence, and
4) surfaces high-load signals via hooks when request paths are saturated.

The limiter only decides when a job may start. It does not execute calls,
retry calls, or handle business logic.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import math
import os
import random
import re
import time
import weakref
from importlib import metadata
from importlib import resources
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import timezone
from enum import Enum
from email.utils import parsedate_to_datetime
from typing import TYPE_CHECKING, Any, Protocol, TypeVar, cast, overload

try:
    from redis.asyncio import Redis as _RedisRuntime

    _REDIS_AVAILABLE = True
except ModuleNotFoundError:  # pragma: no cover - exercised in envs without redis
    _RedisRuntime = None
    _REDIS_AVAILABLE = False

if TYPE_CHECKING:
    from prometheus_client import CollectorRegistry as PrometheusCollectorRegistry
    from redis.asyncio import Redis as RedisClient
else:
    PrometheusCollectorRegistry = Any
    RedisClient = Any

try:
    from prometheus_client import REGISTRY, Counter as _PrometheusCounterFactory
    from prometheus_client import Gauge as _PrometheusGaugeFactory
    from prometheus_client import Histogram as _PrometheusHistogramFactory

    _PROMETHEUS_AVAILABLE = True
except ModuleNotFoundError:  # pragma: no cover - exercised in envs without prometheus-client
    REGISTRY = None
    _PrometheusCounterFactory = None
    _PrometheusGaugeFactory = None
    _PrometheusHistogramFactory = None
    _PROMETHEUS_AVAILABLE = False

try:
    from opentelemetry import trace

    _OTEL_AVAILABLE = True
except ModuleNotFoundError:  # pragma: no cover - exercised in envs without opentelemetry
    trace = None  # type: ignore[assignment]
    _OTEL_AVAILABLE = False

Clock = Callable[[], float]
Sleep = Callable[[float], Awaitable[None]]
T = TypeVar("T")

# -- Important defaults ---------------------------------------------------

DEFAULT_INITIAL_REQUEST_RATE = 1.0
DEFAULT_MAX_REQUEST_RATE = 50.0
DEFAULT_MIN_REQUEST_RATE = 0.05
DEFAULT_INITIAL_TOKEN_RATE = 2_000.0
DEFAULT_MAX_TOKEN_RATE = 500_000.0
DEFAULT_MIN_TOKEN_RATE = 25.0
DEFAULT_REQUEST_ADDITIVE_INCREASE = 0.2
DEFAULT_TOKEN_ADDITIVE_INCREASE = 200.0
DEFAULT_MULTIPLICATIVE_BACKOFF = 0.5
DEFAULT_COOLDOWN_SECONDS = 1.0
DEFAULT_STARTUP_MULTIPLIER = 1.25
DEFAULT_STARTUP_SUCCESSES = 8
DEFAULT_EXPLORATION_PROBABILITY = 0.05
DEFAULT_EXPLORATION_MULTIPLIER = 1.05
DEFAULT_RATE_BLEND_ALPHA = 0.35

DEFAULT_STATE_TTL_SECONDS = 24 * 3600
DEFAULT_NAMESPACE = "adaptive-rate"
DEFAULT_JITTER_SECONDS = 0.05
DEFAULT_STALL_THRESHOLD_SECONDS = 60.0
DEFAULT_CATEGORY_EMA_ALPHA = 0.3
DEFAULT_HIGH_LOAD_WAIT_SECONDS = 2.0
DEFAULT_HIGH_LOAD_COOLDOWN_SECONDS = 10.0
DEFAULT_MODEL_INFERENCE_WINDOW_SECONDS = 30.0
DEFAULT_MODEL_CAP_STALE_AFTER_SECONDS = 180.0
DEFAULT_MODEL_STATE_RETENTION_SECONDS = 6 * 3600
DEFAULT_FAIL_OPEN_ON_ERROR = False
DEFAULT_RAISE_ON_STALL_CANCEL = False
DEFAULT_DEBUG_RAISE_ERRORS = False
DEFAULT_STRICT_SCOPE_VALIDATION = True
DEFAULT_WAIT_SECONDS_BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30)
DEFAULT_TRACE_BASELINE_SAMPLE_RATE = 0.05
DEFAULT_TRACE_SLOW_WAIT_SECONDS = 0.5

_LABEL_SANITIZE_RE = re.compile(r"[^a-z0-9._:-]+")
_METRIC_NAME_RE = re.compile(r"[^a-zA-Z0-9_]+")
_ENV_TELEMETRY_CACHE: dict[tuple[str, ...], LimiterTelemetrySink] = {}
_PROM_METRICS_CACHE: dict[tuple[str, int, tuple[float, ...]], dict[str, Any]] = {}

__all__ = [
    "AdaptiveRateSemaphore",
    "CompositeTelemetrySink",
    "HeaderSnapshot",
    "InMemoryStateStore",
    "LimiterTelemetrySink",
    "LoadEvent",
    "NoopTelemetrySink",
    "PrometheusTelemetrySink",
    "RedisStateStore",
    "ScopePolicy",
    "ScopeState",
    "StalledError",
    "StallAction",
    "VendorPolicy",
    "WaitEvent",
    "build_telemetry_from_env",
    "combine_telemetry_sinks",
    "parse_rate_limit_headers",
]


@dataclass(frozen=True, slots=True)
class ScopePolicy:
    """Policy used by one adaptive throttle scope."""

    initial_request_rate: float = DEFAULT_INITIAL_REQUEST_RATE
    max_request_rate: float = DEFAULT_MAX_REQUEST_RATE
    min_request_rate: float = DEFAULT_MIN_REQUEST_RATE
    initial_token_rate: float = DEFAULT_INITIAL_TOKEN_RATE
    max_token_rate: float = DEFAULT_MAX_TOKEN_RATE
    min_token_rate: float = DEFAULT_MIN_TOKEN_RATE
    request_additive_increase: float = DEFAULT_REQUEST_ADDITIVE_INCREASE
    token_additive_increase: float = DEFAULT_TOKEN_ADDITIVE_INCREASE
    multiplicative_backoff: float = DEFAULT_MULTIPLICATIVE_BACKOFF
    default_cooldown_seconds: float = DEFAULT_COOLDOWN_SECONDS
    startup_multiplier: float = DEFAULT_STARTUP_MULTIPLIER
    startup_successes: int = DEFAULT_STARTUP_SUCCESSES
    exploration_probability: float = DEFAULT_EXPLORATION_PROBABILITY
    exploration_multiplier: float = DEFAULT_EXPLORATION_MULTIPLIER
    # -- Adaptive ceiling: allows max rates to grow when sustained at ceiling --
    absolute_max_request_rate: float | None = None
    absolute_max_token_rate: float | None = None
    ceiling_growth_factor: float = 1.2
    ceiling_shrink_factor: float = 0.7
    ceiling_sustain_successes: int = 50
    ceiling_min_interval_seconds: float = 300.0
    ceiling_utilization_threshold: float = 0.85

    def __post_init__(self) -> None:
        if self.min_request_rate <= 0:
            raise ValueError("min_request_rate must be > 0")
        if self.initial_request_rate <= 0:
            raise ValueError("initial_request_rate must be > 0")
        if self.max_request_rate < self.min_request_rate:
            raise ValueError("max_request_rate must be >= min_request_rate")
        if not (self.min_request_rate <= self.initial_request_rate <= self.max_request_rate):
            raise ValueError(
                "initial_request_rate must be within [min_request_rate, max_request_rate]"
            )
        if self.min_token_rate <= 0:
            raise ValueError("min_token_rate must be > 0")
        if self.initial_token_rate <= 0:
            raise ValueError("initial_token_rate must be > 0")
        if self.max_token_rate < self.min_token_rate:
            raise ValueError("max_token_rate must be >= min_token_rate")
        if not (self.min_token_rate <= self.initial_token_rate <= self.max_token_rate):
            raise ValueError("initial_token_rate must be within [min_token_rate, max_token_rate]")
        if self.request_additive_increase <= 0:
            raise ValueError("request_additive_increase must be > 0")
        if self.token_additive_increase <= 0:
            raise ValueError("token_additive_increase must be > 0")
        if not (0 < self.multiplicative_backoff < 1):
            raise ValueError("multiplicative_backoff must be in (0, 1)")
        if self.default_cooldown_seconds < 0:
            raise ValueError("default_cooldown_seconds must be >= 0")
        if self.startup_multiplier <= 1:
            raise ValueError("startup_multiplier must be > 1")
        if self.startup_successes < 0:
            raise ValueError("startup_successes must be >= 0")
        if not (0 <= self.exploration_probability <= 1):
            raise ValueError("exploration_probability must be in [0, 1]")
        if self.exploration_multiplier < 1:
            raise ValueError("exploration_multiplier must be >= 1")
        # Adaptive ceiling validation
        if self.absolute_max_request_rate is not None:
            if self.absolute_max_request_rate < self.max_request_rate:
                raise ValueError("absolute_max_request_rate must be >= max_request_rate")
        if self.absolute_max_token_rate is not None:
            if self.absolute_max_token_rate < self.max_token_rate:
                raise ValueError("absolute_max_token_rate must be >= max_token_rate")
        if self.ceiling_growth_factor <= 1.0:
            raise ValueError("ceiling_growth_factor must be > 1.0")
        if not (0 < self.ceiling_shrink_factor < 1.0):
            raise ValueError("ceiling_shrink_factor must be in (0, 1)")
        if self.ceiling_sustain_successes < 1:
            raise ValueError("ceiling_sustain_successes must be >= 1")
        if self.ceiling_min_interval_seconds < 0:
            raise ValueError("ceiling_min_interval_seconds must be >= 0")
        if not (0 < self.ceiling_utilization_threshold <= 1.0):
            raise ValueError("ceiling_utilization_threshold must be in (0, 1]")


@dataclass(frozen=True, slots=True)
class VendorPolicy:
    """Vendor-level defaults with optional per-model overrides."""

    base: ScopePolicy = field(default_factory=ScopePolicy)
    model_overrides: Mapping[str, ScopePolicy] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class HeaderSnapshot:
    """Parsed rate-limit values from response headers."""

    request_limit: float | None = None
    request_remaining: float | None = None
    request_reset_seconds: float | None = None
    token_limit: float | None = None
    token_remaining: float | None = None
    token_reset_seconds: float | None = None
    retry_after_seconds: float | None = None
    retry_after_at: float | None = None

    @property
    def has_any_signal(self) -> bool:
        return any(
            value is not None
            for value in (
                self.request_limit,
                self.request_remaining,
                self.request_reset_seconds,
                self.token_limit,
                self.token_remaining,
                self.token_reset_seconds,
                self.retry_after_seconds,
                self.retry_after_at,
            )
        )


@dataclass(slots=True)
class ScopeState:
    """Runtime state for one throttle scope."""

    request_rate: float
    token_rate: float
    next_request_at: float = 0.0
    next_token_at: float = 0.0
    cooldown_until: float = 0.0
    success_count: int = 0
    failure_count: int = 0
    updated_at: float = 0.0
    # Adaptive ceiling state
    ceiling_request_rate: float = 0.0
    ceiling_token_rate: float = 0.0
    ceiling_consecutive_at_max: int = 0
    ceiling_last_adjusted_at: float = 0.0


@dataclass(slots=True)
class ModelLimitState:
    """Runtime state for an inferred model-specific cap below the vendor cap."""

    active: bool = False
    request_rate: float = 0.0
    token_rate: float = 0.0
    next_request_at: float = 0.0
    next_token_at: float = 0.0
    cooldown_until: float = 0.0
    success_count: int = 0
    failure_count: int = 0
    updated_at: float = 0.0
    evidence_count: int = 0
    last_evidence_at: float = 0.0
    last_success_at: float = 0.0
    last_rate_limit_at: float = 0.0


class StallAction(Enum):
    """Action returned by a stall hook."""

    CONTINUE = "continue"
    CANCEL = "cancel"


@dataclass(frozen=True, slots=True)
class WaitEvent:
    """Information passed to waiting/stall hooks."""

    vendor: str
    model: str
    category: str | None
    estimated_tokens: int
    wait_seconds: float
    elapsed_seconds: float


@dataclass(frozen=True, slots=True)
class LoadEvent:
    """Information passed to high-load hooks."""

    vendor: str
    model: str
    category: str | None
    estimated_tokens: int
    wait_seconds: float
    elapsed_seconds: float
    threshold_seconds: float


class LimiterTelemetrySink(Protocol):
    """Optional telemetry sink for limiter lifecycle events."""

    def on_acquire_start(
        self,
        *,
        vendor: str,
        model: str,
        category: str | None,
        estimated_tokens: int,
    ) -> Awaitable[None] | None:
        """Called when ``acquire`` starts."""

    def on_acquire_granted(
        self,
        *,
        vendor: str,
        model: str,
        category: str | None,
        estimated_tokens: int,
        wait_seconds: float,
    ) -> Awaitable[None] | None:
        """Called when ``acquire`` grants a slot."""

    def on_record_result(
        self,
        *,
        vendor: str,
        model: str,
        estimated_tokens: int,
        actual_tokens: int | None,
        status_code: int | None,
        is_rate_limited: bool,
        retry_after_seconds: float | None,
        source: str,
    ) -> Awaitable[None] | None:
        """Called after ``record_result`` updates limiter state."""

    def on_high_load(self, event: LoadEvent) -> Awaitable[None] | None:
        """Called when a high-load event is emitted."""

    def on_stall(self, *, event: WaitEvent, action: StallAction) -> Awaitable[None] | None:
        """Called whenever a stall hook is invoked."""

    def on_state_snapshot(
        self,
        *,
        vendor: str,
        model: str,
        state: ScopeState,
        now: float,
    ) -> Awaitable[None] | None:
        """Called when limiter state is updated and available."""


class NoopTelemetrySink:
    """Default sink used when telemetry is not configured."""

    def on_acquire_start(
        self,
        *,
        vendor: str,
        model: str,
        category: str | None,
        estimated_tokens: int,
    ) -> None:
        return None

    def on_acquire_granted(
        self,
        *,
        vendor: str,
        model: str,
        category: str | None,
        estimated_tokens: int,
        wait_seconds: float,
    ) -> None:
        return None

    def on_record_result(
        self,
        *,
        vendor: str,
        model: str,
        estimated_tokens: int,
        actual_tokens: int | None,
        status_code: int | None,
        is_rate_limited: bool,
        retry_after_seconds: float | None,
        source: str,
    ) -> None:
        return None

    def on_high_load(self, event: LoadEvent) -> None:
        return None

    def on_stall(self, *, event: WaitEvent, action: StallAction) -> None:
        return None

    def on_state_snapshot(
        self,
        *,
        vendor: str,
        model: str,
        state: ScopeState,
        now: float,
    ) -> None:
        return None


class StalledError(Exception):
    """Raised when a stall hook returns ``StallAction.CANCEL``."""

    def __init__(self, event: WaitEvent) -> None:
        self.event = event
        super().__init__(
            f"Acquire stalled after {event.elapsed_seconds:.1f}s "
            f"for {event.vendor}/{event.model}"
        )


class StateStore(Protocol):
    """CAS-capable shared state backend."""

    async def mutate(
        self,
        key: str,
        ttl_seconds: int,
        mutator: Callable[[dict[str, str], float], tuple[dict[str, str] | None, T]],
    ) -> T:
        ...

    async def current_time(self) -> float:
        """Return the authoritative wall-clock time for persisted state."""
        ...


class InMemoryStateStore:
    """In-process backend useful for tests."""

    def __init__(self) -> None:
        self._state: dict[str, dict[str, str]] = {}
        self._expiry: dict[str, float] = {}
        self._locks: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()
        self._meta_lock = asyncio.Lock()

    async def _lock_for(self, key: str) -> asyncio.Lock:
        async with self._meta_lock:
            lock = self._locks.get(key)
            if lock is None:
                lock = asyncio.Lock()
                self._locks[key] = lock
            return lock

    async def mutate(
        self,
        key: str,
        ttl_seconds: int,
        mutator: Callable[[dict[str, str], float], tuple[dict[str, str] | None, T]],
    ) -> T:
        lock = await self._lock_for(key)
        async with lock:
            now = time.monotonic()
            expiry = self._expiry.get(key)
            if expiry is not None and now >= expiry:
                self._state.pop(key, None)
                self._expiry.pop(key, None)

            current = dict(self._state.get(key, {}))
            new_mapping, result = mutator(current, time.time())
            if new_mapping is not None:
                self._state[key] = dict(new_mapping)
                self._expiry[key] = now + ttl_seconds
            return result

    async def current_time(self) -> float:
        return time.time()


class RedisStateStore:
    """Redis backend for multi-instance synchronization."""

    def __init__(self, client: RedisClient, *, watch_retry_limit: int = 256) -> None:
        self._client = client
        self._watch_retry_limit = watch_retry_limit

    @classmethod
    def from_url(
        cls,
        url: str,
        **kwargs: object,
    ) -> RedisStateStore:
        if not _REDIS_AVAILABLE:
            raise ImportError(
                "RedisStateStore requires the 'redis' package. Install it with "
                "`pip install redis`."
            )
        options = dict(kwargs)
        options.setdefault("decode_responses", True)
        redis_factory = cast(Any, _RedisRuntime)
        client = cast(RedisClient, redis_factory.from_url(url, **options))
        return cls(client)

    async def mutate(
        self,
        key: str,
        ttl_seconds: int,
        mutator: Callable[[dict[str, str], float], tuple[dict[str, str] | None, T]],
    ) -> T:
        for _ in range(self._watch_retry_limit):
            async with cast(Any, self._client).pipeline(transaction=True) as pipe:
                try:
                    await pipe.watch(key)
                    current = cast(dict[str, str], await cast(Any, pipe).hgetall(key))
                    attempt_now = await self.current_time()
                    new_mapping, result = mutator(dict(current), attempt_now)
                    if new_mapping is None:
                        await pipe.reset()
                        return result

                    pipe.multi()
                    pipe.hset(key, mapping=new_mapping)
                    pipe.expire(key, ttl_seconds)
                    await pipe.execute()
                    return result
                except Exception as exc:
                    if type(exc).__name__ == "WatchError":
                        continue
                    raise
        raise RuntimeError(f"high contention while mutating {key!r}")

    async def current_time(self) -> float:
        raw = await cast(Any, self._client).time()
        if isinstance(raw, (list, tuple)) and len(raw) == 2:
            seconds = float(raw[0])
            microseconds = float(raw[1])
            return seconds + (microseconds / 1_000_000.0)
        raise RuntimeError(f"unexpected Redis TIME response: {raw!r}")

    async def aclose(self) -> None:
        await cast(Any, self._client).aclose()


class AdaptiveRateSemaphore:
    """Distributed adaptive limiter with vendor-wide and inferred model caps."""

    def __init__(
        self,
        *,
        store: StateStore,
        policies: Mapping[str, VendorPolicy] | None = None,
        default_policy: ScopePolicy | None = None,
        state_ttl_seconds: int = DEFAULT_STATE_TTL_SECONDS,
        namespace: str = DEFAULT_NAMESPACE,
        jitter_seconds: float = DEFAULT_JITTER_SECONDS,
        clock: Clock | None = None,
        sleep: Sleep | None = None,
        on_wait: Callable[[WaitEvent], Awaitable[None]] | None = None,
        on_stall: Callable[[WaitEvent], Awaitable[StallAction]] | None = None,
        on_high_load: Callable[[LoadEvent], Awaitable[None]] | None = None,
        telemetry: LimiterTelemetrySink | None = None,
        logger: logging.Logger | None = None,
        fail_open_on_error: bool = DEFAULT_FAIL_OPEN_ON_ERROR,
        raise_on_stall_cancel: bool = DEFAULT_RAISE_ON_STALL_CANCEL,
        debug_raise_errors: bool = DEFAULT_DEBUG_RAISE_ERRORS,
        strict_scope_validation: bool = DEFAULT_STRICT_SCOPE_VALIDATION,
        stall_threshold_seconds: float = DEFAULT_STALL_THRESHOLD_SECONDS,
        category_ema_alpha: float = DEFAULT_CATEGORY_EMA_ALPHA,
        high_load_wait_seconds: float = DEFAULT_HIGH_LOAD_WAIT_SECONDS,
        high_load_cooldown_seconds: float = DEFAULT_HIGH_LOAD_COOLDOWN_SECONDS,
        model_inference_window_seconds: float = DEFAULT_MODEL_INFERENCE_WINDOW_SECONDS,
        model_cap_stale_after_seconds: float = DEFAULT_MODEL_CAP_STALE_AFTER_SECONDS,
        model_state_retention_seconds: float = DEFAULT_MODEL_STATE_RETENTION_SECONDS,
    ) -> None:
        if state_ttl_seconds <= 0:
            raise ValueError("state_ttl_seconds must be > 0")
        if jitter_seconds < 0:
            raise ValueError("jitter_seconds must be >= 0")
        if stall_threshold_seconds <= 0:
            raise ValueError("stall_threshold_seconds must be > 0")
        if not (0 < category_ema_alpha <= 1):
            raise ValueError("category_ema_alpha must be in (0, 1]")
        if high_load_wait_seconds <= 0:
            raise ValueError("high_load_wait_seconds must be > 0")
        if high_load_cooldown_seconds < 0:
            raise ValueError("high_load_cooldown_seconds must be >= 0")
        if model_inference_window_seconds <= 0:
            raise ValueError("model_inference_window_seconds must be > 0")
        if model_cap_stale_after_seconds <= 0:
            raise ValueError("model_cap_stale_after_seconds must be > 0")
        if model_state_retention_seconds <= 0:
            raise ValueError("model_state_retention_seconds must be > 0")

        self._store = store
        self._default_policy = default_policy or ScopePolicy()
        self._policies = _normalize_policies(policies or {})
        self._state_ttl_seconds = state_ttl_seconds
        self._namespace = namespace
        self._jitter_seconds = jitter_seconds
        self._clock = clock
        self._sleep = sleep or asyncio.sleep
        self._on_wait = on_wait
        self._on_stall = on_stall
        self._on_high_load = on_high_load
        self._telemetry = telemetry or NoopTelemetrySink()
        self._logger = logger or logging.getLogger("rate_limiter")
        self._debug_raise_errors = debug_raise_errors
        self._strict_scope_validation = True if debug_raise_errors else strict_scope_validation
        self._fail_open_on_error = False if debug_raise_errors else fail_open_on_error
        self._raise_on_stall_cancel = True if debug_raise_errors else raise_on_stall_cancel
        self._stall_threshold_seconds = stall_threshold_seconds
        self._category_ema_alpha = category_ema_alpha
        self._high_load_wait_seconds = high_load_wait_seconds
        self._high_load_cooldown_seconds = high_load_cooldown_seconds
        self._model_inference_window_seconds = model_inference_window_seconds
        self._model_cap_stale_after_seconds = model_cap_stale_after_seconds
        self._model_state_retention_seconds = model_state_retention_seconds
        self._high_load_last_emitted_at: dict[str, float] = {}
        self._high_load_emit_lock = asyncio.Lock()
        self._background_tasks: set[asyncio.Task[object]] = set()

    async def __aenter__(self) -> AdaptiveRateSemaphore:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close owned resources and cancel pending background tasks."""

        # Cancel pending telemetry tasks so they don't leak.
        for task in self._background_tasks:
            task.cancel()
        if self._background_tasks:
            await asyncio.gather(*self._background_tasks, return_exceptions=True)
        self._background_tasks.clear()

        aclose = cast(Callable[[], Awaitable[None]] | None, getattr(self._store, "aclose", None))
        if aclose is not None:
            await aclose()

    async def acquire(
        self,
        *,
        vendor: str,
        model: str,
        estimated_tokens: int = 0,
        category: str | None = None,
    ) -> int:
        """Block until one request slot is available for the scope.

        If *category* is given and *estimated_tokens* is ``0``, the limiter
        looks up the running average token count for that category and uses
        it as the estimate.

        Returns the resolved *estimated_tokens* so the caller can pass it
        back to :meth:`record_result`.

        By default the limiter is fail-closed: internal errors propagate to
        the caller.  Set ``fail_open_on_error=True`` to log and proceed
        instead.
        """
        vendor = self._coerce_required_scope_value("vendor", vendor)
        model = self._coerce_required_scope_value("model", model)
        category = self._coerce_scope_value("category", category, allow_none=True)
        estimated_tokens = self._coerce_required_tokens(estimated_tokens, "estimated_tokens")

        try:
            if estimated_tokens == 0 and category is not None:
                estimated_tokens = await self._resolve_category_tokens(
                    vendor=vendor,
                    model=model,
                    category=category,
                )

            start = self._local_now()
            self._safe_telemetry_call(
                self._telemetry.on_acquire_start,
                vendor=vendor,
                model=model,
                category=category,
                estimated_tokens=estimated_tokens,
            )
            while True:
                acquired, wait_seconds = await self.try_acquire(
                    vendor=vendor,
                    model=model,
                    estimated_tokens=estimated_tokens,
                )
                if acquired:
                    total_wait_seconds = max(0.0, self._local_now() - start)
                    self._safe_telemetry_call(
                        self._telemetry.on_acquire_granted,
                        vendor=vendor,
                        model=model,
                        category=category,
                        estimated_tokens=estimated_tokens,
                        wait_seconds=total_wait_seconds,
                    )
                    return estimated_tokens

                elapsed = self._local_now() - start

                event = WaitEvent(
                    vendor=vendor,
                    model=model,
                    category=category,
                    estimated_tokens=estimated_tokens,
                    wait_seconds=wait_seconds,
                    elapsed_seconds=elapsed,
                )

                if (
                    self._on_stall is not None
                    and elapsed >= self._stall_threshold_seconds
                ):
                    action = StallAction.CONTINUE
                    try:
                        action = await self._on_stall(event)
                    except Exception as exc:
                        self._log_internal_error(
                            "on_stall hook failed; continuing acquisition loop",
                            exc,
                            vendor=vendor,
                            model=model,
                        )
                    self._safe_telemetry_call(
                        self._telemetry.on_stall,
                        event=event,
                        action=action,
                    )
                    if action is StallAction.CANCEL:
                        if self._raise_on_stall_cancel:
                            raise StalledError(event)
                        self._log_internal_error(
                            "stall cancel received; fail-open grant",
                            None,
                            vendor=vendor,
                            model=model,
                        )
                        return estimated_tokens

                if self._on_wait is not None:
                    try:
                        await self._on_wait(event)
                    except Exception as exc:
                        self._log_internal_error(
                            "on_wait hook failed; continuing",
                            exc,
                            vendor=vendor,
                            model=model,
                        )
                await self._maybe_emit_high_load(event)

                jitter = random.random() * self._jitter_seconds
                await self._sleep(max(wait_seconds, 0.0) + jitter)
        except StalledError:
            raise
        except Exception as exc:
            if self._fail_open_on_error:
                self._log_internal_error(
                    "acquire failed internally; fail-open grant",
                    exc,
                    vendor=vendor,
                    model=model,
                )
                return estimated_tokens
            raise

    async def try_acquire(
        self,
        *,
        vendor: str,
        model: str,
        estimated_tokens: int = 0,
    ) -> tuple[bool, float]:
        """Try to reserve a slot once.

        Returns a tuple ``(acquired, wait_seconds)``. If ``acquired`` is
        ``False``, ``wait_seconds`` is the estimated delay before next attempt.
        """
        vendor = self._coerce_required_scope_value("vendor", vendor)
        model = self._coerce_required_scope_value("model", model)
        estimated_tokens = self._coerce_required_tokens(estimated_tokens, "estimated_tokens")

        try:
            vendor_policy = self._resolve_vendor_policy(vendor=vendor)
            model_policy = self._resolve_policy(vendor=vendor, model=model)
            key = self._vendor_state_key(vendor=vendor)
            model_key = _sanitize_scope_part(model)

            def mutate(raw: dict[str, str], attempt_now: float) -> tuple[dict[str, str] | None, tuple[bool, float]]:
                now = self._local_now() if self._clock is not None else attempt_now
                vendor_state = _load_state(raw, vendor_policy)
                _clamp_state(vendor_state, vendor_policy)
                models = _load_model_limit_states(raw)
                model_state = models.get(model_key, ModelLimitState())
                self._refresh_model_limit_state(
                    state=model_state,
                    policy=model_policy,
                    now=now,
                )
                wait_seconds = max(
                    _scope_wait_seconds(vendor_state, now=now),
                    self._model_wait_seconds(model_state, now=now),
                )
                if wait_seconds > 0:
                    return None, (False, wait_seconds)

                _reserve_scope(
                    vendor_state,
                    request_rate=max(vendor_state.request_rate, vendor_policy.min_request_rate),
                    token_rate=max(vendor_state.token_rate, vendor_policy.min_token_rate),
                    now=now,
                    estimated_tokens=estimated_tokens,
                )
                if model_state.active:
                    _reserve_scope(
                        model_state,
                        request_rate=max(model_state.request_rate, model_policy.min_request_rate),
                        token_rate=max(model_state.token_rate, model_policy.min_token_rate),
                        now=now,
                        estimated_tokens=estimated_tokens,
                    )
                    _clamp_model_limit_state(model_state, model_policy)
                self._store_model_limit_state(
                    models=models,
                    model_key=model_key,
                    state=model_state,
                    now=now,
                )
                self._prune_model_limit_states(models=models, now=now)
                return _dump_hierarchy_state(vendor_state, models), (True, 0.0)

            return await self._store.mutate(key, self._state_ttl_seconds, mutate)
        except Exception as exc:
            if self._fail_open_on_error:
                self._log_internal_error(
                    "try_acquire failed internally; fail-open grant",
                    exc,
                    vendor=vendor,
                    model=model,
                )
                return (True, 0.0)
            raise

    async def record_result(
        self,
        *,
        vendor: str,
        model: str,
        estimated_tokens: int = 0,
        actual_tokens: int | None = None,
        category: str | None = None,
        headers: Mapping[str, str] | None = None,
        status_code: int | None = None,
        error_message: str | None = None,
    ) -> None:
        """Update learned limits from one completed call result.

        If *actual_tokens* and *category* are both provided the per-category
        running average is updated so future :meth:`acquire` calls can
        estimate tokens automatically.

        Callers usually invoke this only for results that matter to limiter
        adaptation (typically success and rate-limit outcomes). Non rate-limit
        failures and ambiguous outcomes are treated as neutral and do not increase learned rates.
        """
        vendor = self._coerce_required_scope_value("vendor", vendor)
        model = self._coerce_required_scope_value("model", model)
        category = self._coerce_scope_value("category", category, allow_none=True)
        estimated_tokens = self._coerce_required_tokens(estimated_tokens, "estimated_tokens")
        actual_tokens = self._coerce_tokens(actual_tokens, "actual_tokens", allow_none=True)

        try:
            vendor_policy = self._resolve_vendor_policy(vendor=vendor)
            model_policy = self._resolve_policy(vendor=vendor, model=model)
            key = self._vendor_state_key(vendor=vendor)
            snapshot = parse_rate_limit_headers(headers)
            is_rate_limited = _is_rate_limit_event(
                status_code=status_code,
                snapshot=snapshot,
                error_message=error_message,
            )
            is_success = _is_success_result(
                status_code=status_code,
                error_message=error_message,
            )
            rate_limit_source = _rate_limit_source(
                status_code=status_code,
                snapshot=snapshot,
                error_message=error_message,
            )
            model_key = _sanitize_scope_part(model)

            def mutate(raw: dict[str, str], attempt_now: float) -> tuple[dict[str, str], ScopeState]:
                now = self._local_now() if self._clock is not None else attempt_now
                vendor_state = _load_state(raw, vendor_policy)
                _clamp_state(vendor_state, vendor_policy)
                models = _load_model_limit_states(raw)
                model_state = models.get(model_key, ModelLimitState())
                self._refresh_model_limit_state(
                    state=model_state,
                    policy=model_policy,
                    now=now,
                )
                retry_after_seconds = _resolve_retry_after_seconds(snapshot=snapshot, now=now)
                has_recent_peer_success = self._has_recent_peer_success(
                    models=models,
                    model_key=model_key,
                    now=now,
                )
                vendor_backoff = bool(is_rate_limited and not has_recent_peer_success)
                model_backoff = bool(is_rate_limited and has_recent_peer_success)

                if snapshot.has_any_signal:
                    _apply_header_feedback(
                        state=vendor_state,
                        policy=vendor_policy,
                        snapshot=snapshot,
                        now=now,
                        estimated_tokens=estimated_tokens,
                        adjust_rates=is_success or vendor_backoff,
                    )

                if vendor_backoff:
                    _apply_rate_limit_backoff(
                        vendor_state,
                        vendor_policy,
                        now=now,
                        cooldown_seconds=retry_after_seconds,
                    )
                elif is_success:
                    if snapshot.has_any_signal:
                        vendor_state.failure_count = max(vendor_state.failure_count - 1, 0)
                        vendor_state.success_count += 1
                    else:
                        _apply_success_growth(
                            vendor_state,
                            vendor_policy,
                            now=now,
                            estimated_tokens=estimated_tokens,
                            max_request_rate=_effective_max_request_rate(vendor_state, vendor_policy),
                            max_token_rate=_effective_max_token_rate(vendor_state, vendor_policy),
                        )

                _update_adaptive_ceiling(
                    vendor_state,
                    vendor_policy,
                    is_rate_limited=vendor_backoff,
                    is_success=is_success,
                    now=now,
                )
                _clamp_state(vendor_state, vendor_policy)
                vendor_state.updated_at = now

                if is_rate_limited:
                    model_state.last_rate_limit_at = now
                elif is_success:
                    model_state.last_success_at = now

                if model_backoff:
                    self._apply_model_limit_evidence(
                        state=model_state,
                        policy=model_policy,
                        vendor_state=vendor_state,
                        now=now,
                        cooldown_seconds=retry_after_seconds,
                    )
                elif is_success and self._allow_model_limit_recovery(
                    models=models,
                    model_key=model_key,
                    state=model_state,
                    now=now,
                ):
                    self._recover_model_limit_state(
                        state=model_state,
                        policy=model_policy,
                        now=now,
                        estimated_tokens=estimated_tokens,
                    )

                if is_success:
                    self._apply_peer_model_limit_evidence(
                        vendor=vendor,
                        models=models,
                        successful_model_key=model_key,
                        vendor_state=vendor_state,
                        now=now,
                        cooldown_seconds=retry_after_seconds,
                    )

                self._refresh_model_limit_state(
                    state=model_state,
                    policy=model_policy,
                    now=now,
                )
                self._store_model_limit_state(
                    models=models,
                    model_key=model_key,
                    state=model_state,
                    now=now,
                )
                self._prune_model_limit_states(models=models, now=now)
                return _dump_hierarchy_state(vendor_state, models), self._compose_scope_state(
                    vendor_state=vendor_state,
                    model_state=model_state,
                )

            state_after = await self._store.mutate(key, self._state_ttl_seconds, mutate)
            retry_after_seconds = _resolve_retry_after_seconds(
                snapshot=snapshot,
                now=state_after.updated_at,
            )

            self._safe_telemetry_call(
                self._telemetry.on_record_result,
                vendor=vendor,
                model=model,
                estimated_tokens=estimated_tokens,
                actual_tokens=actual_tokens,
                status_code=status_code,
                is_rate_limited=is_rate_limited,
                retry_after_seconds=retry_after_seconds,
                source=rate_limit_source,
            )
            self._safe_telemetry_call(
                self._telemetry.on_state_snapshot,
                vendor=vendor,
                model=model,
                state=state_after,
                now=state_after.updated_at,
            )

            if actual_tokens is not None and category is not None:
                try:
                    await self._update_category_tokens(
                        vendor=vendor,
                        model=model,
                        category=category,
                        actual_tokens=actual_tokens,
                    )
                except Exception as exc:
                    if self._debug_raise_errors:
                        raise
                    # Category EMA is secondary to the core limiter state.
                    self._log_internal_error(
                        "category token update failed after core state commit; ignoring",
                        exc,
                        vendor=vendor,
                        model=model,
                    )
        except Exception as exc:
            if self._fail_open_on_error:
                self._log_internal_error(
                    "record_result failed internally; ignoring update",
                    exc,
                    vendor=vendor,
                    model=model,
                )
                return
            raise

    async def inspect_state(self, *, vendor: str, model: str) -> ScopeState:
        """Read the effective hierarchical state for one request path."""

        vendor = self._coerce_required_scope_value("vendor", vendor)
        model = self._coerce_required_scope_value("model", model)
        vendor_policy = self._resolve_vendor_policy(vendor=vendor)
        model_policy = self._resolve_policy(vendor=vendor, model=model)
        key = self._vendor_state_key(vendor=vendor)
        model_key = _sanitize_scope_part(model)

        try:
            def mutate(raw: dict[str, str], _now: float) -> tuple[dict[str, str] | None, ScopeState]:
                now = self._local_now() if self._clock is not None else _now
                vendor_state = _load_state(raw, vendor_policy)
                _clamp_state(vendor_state, vendor_policy)
                model_state = _load_model_limit_states(raw).get(model_key, ModelLimitState())
                self._refresh_model_limit_state(
                    state=model_state,
                    policy=model_policy,
                    now=now,
                )
                return None, self._compose_scope_state(
                    vendor_state=vendor_state,
                    model_state=model_state,
                )

            return await self._store.mutate(key, self._state_ttl_seconds, mutate)
        except Exception as exc:
            if self._fail_open_on_error:
                self._log_internal_error(
                    "inspect_state failed; returning default state",
                    exc,
                    vendor=vendor,
                    model=model,
                )
                return ScopeState(
                    request_rate=vendor_policy.initial_request_rate,
                    token_rate=vendor_policy.initial_token_rate,
                )
            raise

    async def inspect_vendor_state(self, *, vendor: str) -> ScopeState:
        """Read the shared vendor-wide state for diagnostics/testing."""

        vendor = self._coerce_required_scope_value("vendor", vendor)
        policy = self._resolve_vendor_policy(vendor=vendor)
        key = self._vendor_state_key(vendor=vendor)

        try:
            def mutate(raw: dict[str, str], _now: float) -> tuple[dict[str, str] | None, ScopeState]:
                state = _load_state(raw, policy)
                _clamp_state(state, policy)
                return None, replace(state)

            return await self._store.mutate(key, self._state_ttl_seconds, mutate)
        except Exception as exc:
            if self._fail_open_on_error:
                self._log_internal_error(
                    "inspect_vendor_state failed; returning default state",
                    exc,
                    vendor=vendor,
                    model="*",
                )
                return ScopeState(
                    request_rate=policy.initial_request_rate,
                    token_rate=policy.initial_token_rate,
                )
            raise

    def _model_wait_seconds(self, state: ModelLimitState, *, now: float) -> float:
        if not state.active:
            return 0.0
        return _scope_wait_seconds(state, now=now)

    def _compose_scope_state(
        self,
        *,
        vendor_state: ScopeState,
        model_state: ModelLimitState,
    ) -> ScopeState:
        if not model_state.active:
            return replace(vendor_state)
        return ScopeState(
            request_rate=min(vendor_state.request_rate, model_state.request_rate),
            token_rate=min(vendor_state.token_rate, model_state.token_rate),
            next_request_at=max(vendor_state.next_request_at, model_state.next_request_at),
            next_token_at=max(vendor_state.next_token_at, model_state.next_token_at),
            cooldown_until=max(vendor_state.cooldown_until, model_state.cooldown_until),
            success_count=model_state.success_count,
            failure_count=model_state.failure_count,
            updated_at=max(vendor_state.updated_at, model_state.updated_at),
            ceiling_request_rate=vendor_state.ceiling_request_rate,
            ceiling_token_rate=vendor_state.ceiling_token_rate,
            ceiling_consecutive_at_max=vendor_state.ceiling_consecutive_at_max,
            ceiling_last_adjusted_at=vendor_state.ceiling_last_adjusted_at,
        )

    def _refresh_model_limit_state(
        self,
        *,
        state: ModelLimitState,
        policy: ScopePolicy,
        now: float,
    ) -> None:
        if (
            state.active
            and state.last_evidence_at > 0
            and now > 0
            and now - state.last_evidence_at >= self._model_cap_stale_after_seconds
            and now >= state.cooldown_until
        ):
            _deactivate_model_limit_state(state)
        _clamp_model_limit_state(state, policy)

    def _store_model_limit_state(
        self,
        *,
        models: dict[str, ModelLimitState],
        model_key: str,
        state: ModelLimitState,
        now: float,
    ) -> None:
        state.updated_at = max(state.updated_at, now)
        if self._should_persist_model_limit_state(state):
            models[model_key] = state
            return
        models.pop(model_key, None)

    def _should_persist_model_limit_state(self, state: ModelLimitState) -> bool:
        return any(
            (
                state.active,
                state.last_success_at > 0,
                state.last_rate_limit_at > 0,
                state.evidence_count > 0,
            )
        )

    def _prune_model_limit_states(
        self,
        *,
        models: dict[str, ModelLimitState],
        now: float,
    ) -> None:
        if not models:
            return
        cutoff = now - self._model_state_retention_seconds
        to_delete: list[str] = []
        for model_key, state in models.items():
            last_observed_at = max(
                state.updated_at,
                state.last_success_at,
                state.last_rate_limit_at,
                state.last_evidence_at,
            )
            if state.active:
                continue
            if last_observed_at <= 0:
                to_delete.append(model_key)
                continue
            if last_observed_at < cutoff:
                to_delete.append(model_key)
        for model_key in to_delete:
            models.pop(model_key, None)

    def _has_recent_peer_success(
        self,
        *,
        models: Mapping[str, ModelLimitState],
        model_key: str,
        now: float,
    ) -> bool:
        cutoff = now - self._model_inference_window_seconds
        for peer_key, peer_state in models.items():
            if peer_key == model_key:
                continue
            if peer_state.last_success_at <= 0 or peer_state.last_success_at <= cutoff:
                continue
            if (
                peer_state.last_rate_limit_at > 0
                and peer_state.last_rate_limit_at >= peer_state.last_success_at
            ):
                continue
            return True
        return False

    def _has_recent_peer_activity(
        self,
        *,
        models: Mapping[str, ModelLimitState],
        model_key: str,
        now: float,
    ) -> bool:
        cutoff = now - self._model_inference_window_seconds
        for peer_key, peer_state in models.items():
            if peer_key == model_key:
                continue
            last_peer_activity = max(
                peer_state.last_success_at,
                peer_state.last_rate_limit_at,
            )
            if last_peer_activity > 0 and last_peer_activity > cutoff:
                return True
        return False

    def _allow_model_limit_recovery(
        self,
        *,
        models: Mapping[str, ModelLimitState],
        model_key: str,
        state: ModelLimitState,
        now: float,
    ) -> bool:
        if not state.active:
            return False
        cutoff = now - self._model_inference_window_seconds
        if max(state.last_rate_limit_at, state.last_evidence_at) > cutoff:
            return True
        return self._has_recent_peer_activity(models=models, model_key=model_key, now=now)

    def _apply_model_limit_evidence(
        self,
        *,
        state: ModelLimitState,
        policy: ScopePolicy,
        vendor_state: ScopeState,
        now: float,
        cooldown_seconds: float | None,
    ) -> None:
        if not state.active:
            state.active = True
            state.request_rate = min(
                policy.max_request_rate,
                max(
                    policy.min_request_rate,
                    vendor_state.request_rate,
                ),
            )
            state.token_rate = min(
                policy.max_token_rate,
                max(
                    policy.min_token_rate,
                    vendor_state.token_rate,
                ),
            )
        _apply_rate_limit_backoff(
            state,
            policy,
            now=now,
            cooldown_seconds=cooldown_seconds,
        )
        state.evidence_count += 1
        state.last_evidence_at = now
        state.updated_at = now
        _clamp_model_limit_state(state, policy)

    def _recover_model_limit_state(
        self,
        *,
        state: ModelLimitState,
        policy: ScopePolicy,
        now: float,
        estimated_tokens: int,
    ) -> None:
        if not state.active:
            return
        _apply_success_growth(
            state,
            policy,
            now=now,
            estimated_tokens=estimated_tokens,
            max_request_rate=policy.max_request_rate,
            max_token_rate=policy.max_token_rate,
        )
        _clamp_model_limit_state(state, policy)

    def _apply_peer_model_limit_evidence(
        self,
        *,
        vendor: str,
        models: dict[str, ModelLimitState],
        successful_model_key: str,
        vendor_state: ScopeState,
        now: float,
        cooldown_seconds: float | None,
    ) -> None:
        cutoff = now - self._model_inference_window_seconds
        for peer_key, peer_state in models.items():
            if peer_key == successful_model_key:
                continue
            if peer_state.last_rate_limit_at <= 0 or peer_state.last_rate_limit_at <= cutoff:
                continue
            if peer_state.last_success_at > peer_state.last_rate_limit_at:
                continue
            if peer_state.last_evidence_at >= peer_state.last_rate_limit_at:
                continue
            peer_policy = self._resolve_policy(vendor=vendor, model=peer_key)
            self._refresh_model_limit_state(
                state=peer_state,
                policy=peer_policy,
                now=now,
            )
            self._apply_model_limit_evidence(
                state=peer_state,
                policy=peer_policy,
                vendor_state=vendor_state,
                now=now,
                cooldown_seconds=cooldown_seconds,
            )
            models[peer_key] = peer_state

    def _resolve_vendor_policy(self, *, vendor: str) -> ScopePolicy:
        vendor_key = _sanitize_scope_part(vendor)
        vendor_policy = self._policies.get(vendor_key)
        if vendor_policy is None:
            return self._default_policy
        return vendor_policy.base

    def _resolve_policy(self, *, vendor: str, model: str) -> ScopePolicy:
        vendor_key = _sanitize_scope_part(vendor)
        model_key = _sanitize_scope_part(model)
        vendor_policy = self._policies.get(vendor_key)
        if vendor_policy is None:
            return self._default_policy
        return vendor_policy.model_overrides.get(model_key, vendor_policy.base)

    def _vendor_state_key(self, *, vendor: str) -> str:
        vendor_key = _sanitize_scope_part(vendor)
        return f"{self._namespace}:vendor:{vendor_key}"

    def _coerce_scope_value(
        self,
        name: str,
        value: object,
        *,
        allow_none: bool = False,
    ) -> str | None:
        if value is None:
            if allow_none:
                return None
            if self._strict_scope_validation:
                raise ValueError(f"{name} must be a non-empty string")
            self._log_internal_error(
                f"{name} is missing; using fallback 'unknown'",
                None,
            )
            return "unknown"
        if not isinstance(value, str):
            if self._strict_scope_validation:
                raise TypeError(f"{name} must be a string")
            self._log_internal_error(
                f"{name} is not a string; coercing to string",
                None,
            )
            value = str(value)
        normalized = value.strip().lower()
        if not normalized:
            if allow_none:
                return None
            if self._strict_scope_validation:
                raise ValueError(f"{name} must be a non-empty string")
            self._log_internal_error(
                f"{name} is empty; using fallback 'unknown'",
                None,
            )
            return "unknown"
        return normalized

    def _coerce_required_scope_value(self, name: str, value: object) -> str:
        coerced = self._coerce_scope_value(name, value, allow_none=False)
        if coerced is None:
            raise RuntimeError(f"{name} coercion unexpectedly returned None")
        return coerced

    def _coerce_tokens(
        self,
        value: object,
        field: str,
        *,
        allow_none: bool = False,
    ) -> int | None:
        if value is None:
            if allow_none:
                return None
            if self._debug_raise_errors:
                raise ValueError(f"{field} must be >= 0")
            return 0
        if isinstance(value, bool):
            # Avoid accepting bool as int signal.
            if self._debug_raise_errors:
                raise TypeError(f"{field} must be an integer >= 0")
            self._log_internal_error(
                f"{field} had invalid boolean value; using 0",
                None,
            )
            return 0
        try:
            parsed = int(cast(Any, value))
        except (TypeError, ValueError):
            if self._debug_raise_errors:
                raise ValueError(f"{field} must be an integer >= 0")
            self._log_internal_error(
                f"{field} had non-integer value; using 0",
                None,
            )
            return 0
        if parsed < 0:
            if self._debug_raise_errors:
                raise ValueError(f"{field} must be >= 0")
            self._log_internal_error(
                f"{field} was negative; clamping to 0",
                None,
            )
            return 0
        return parsed

    def _coerce_required_tokens(self, value: object, field: str) -> int:
        parsed = self._coerce_tokens(value, field, allow_none=False)
        if parsed is None:
            raise RuntimeError(f"{field} coercion unexpectedly returned None")
        return parsed

    def _log_internal_error(
        self,
        message: str,
        exc: BaseException | None,
        *,
        vendor: str | None = None,
        model: str | None = None,
    ) -> None:
        details = ""
        if vendor is not None and model is not None:
            details = f" vendor={vendor} model={model}"
        if exc is None:
            self._logger.warning("rate_limiter: %s%s", message, details)
            return
        self._logger.warning(
            "rate_limiter: %s%s (%s: %s)",
            message,
            details,
            type(exc).__name__,
            exc,
        )

    def _local_now(self) -> float:
        if self._clock is not None:
            return self._clock()
        return time.time()

    async def _shared_now(self) -> float:
        if self._clock is not None:
            return self._local_now()
        return await self._store.current_time()

    async def _maybe_emit_high_load(self, wait_event: WaitEvent) -> None:
        if wait_event.wait_seconds < self._high_load_wait_seconds:
            return

        key = (
            f"{self._namespace}:event:{_sanitize_scope_part(wait_event.vendor)}:"
            f"{_sanitize_scope_part(wait_event.model)}"
        )
        now = self._local_now()
        should_emit = True
        async with self._high_load_emit_lock:
            last_emitted_at = self._high_load_last_emitted_at.get(key)
            if (
                last_emitted_at is not None
                and now - last_emitted_at < self._high_load_cooldown_seconds
            ):
                should_emit = False
            else:
                self._high_load_last_emitted_at[key] = now
                # Best-effort pruning so this dict remains bounded.
                if len(self._high_load_last_emitted_at) > 4_096:
                    retention = max(self._high_load_cooldown_seconds * 2.0, 60.0)
                    cutoff = now - retention
                    self._high_load_last_emitted_at = {
                        state_key: ts
                        for state_key, ts in self._high_load_last_emitted_at.items()
                        if ts >= cutoff
                    }
        if not should_emit:
            return

        event = LoadEvent(
            vendor=wait_event.vendor,
            model=wait_event.model,
            category=wait_event.category,
            estimated_tokens=wait_event.estimated_tokens,
            wait_seconds=wait_event.wait_seconds,
            elapsed_seconds=wait_event.elapsed_seconds,
            threshold_seconds=self._high_load_wait_seconds,
        )
        self._safe_telemetry_call(self._telemetry.on_high_load, event)
        if self._on_high_load is not None:
            try:
                await self._on_high_load(event)
            except Exception as exc:
                self._log_internal_error(
                    "on_high_load hook failed; ignoring",
                    exc,
                    vendor=event.vendor,
                    model=event.model,
                )

    def _safe_telemetry_call(
        self,
        func: Callable[..., object],
        /,
        *args: object,
        **kwargs: object,
    ) -> None:
        try:
            result = func(*args, **kwargs)
            if inspect.isawaitable(result):
                task = asyncio.create_task(
                    self._drain_telemetry_awaitable(cast(Awaitable[object], result))
                )
                self._background_tasks.add(task)
                task.add_done_callback(self._background_tasks.discard)
        except Exception as exc:
            if self._debug_raise_errors:
                raise
            # Telemetry must never interfere with limiter behavior.
            self._log_internal_error("telemetry sink call failed; ignoring", exc)
            return

    async def _drain_telemetry_awaitable(self, pending: Awaitable[object]) -> None:
        try:
            await pending
        except Exception as exc:
            # Telemetry must never interfere with limiter behavior.
            self._log_internal_error("async telemetry sink call failed; ignoring", exc)
            return

    async def emit_state_snapshot(self, *, vendor: str, model: str) -> ScopeState:
        """Emit one telemetry snapshot for the current scope state."""

        try:
            state = await self.inspect_state(vendor=vendor, model=model)
            self._safe_telemetry_call(
                self._telemetry.on_state_snapshot,
                vendor=vendor,
                model=model,
                state=state,
                now=await self._shared_now(),
            )
            return state
        except Exception as exc:
            if self._fail_open_on_error:
                safe_vendor = self._coerce_required_scope_value("vendor", vendor)
                safe_model = self._coerce_required_scope_value("model", model)
                self._log_internal_error(
                    "emit_state_snapshot failed; returning default state",
                    exc,
                    vendor=safe_vendor,
                    model=safe_model,
                )
                policy = self._resolve_policy(vendor=safe_vendor, model=safe_model)
                return ScopeState(
                    request_rate=policy.initial_request_rate,
                    token_rate=policy.initial_token_rate,
                )
            raise

    # -- Category token tracking ------------------------------------------

    async def _resolve_category_tokens(
        self,
        *,
        vendor: str,
        model: str,
        category: str,
    ) -> int:
        """Look up the running average token count for a category."""

        key = self._category_key(vendor=vendor, model=model, category=category)

        try:
            def mutate(raw: dict[str, str], _now: float) -> tuple[dict[str, str] | None, int]:
                ema = _to_float(raw.get("ema"), None)
                if ema is None or ema <= 0:
                    return None, 0
                return None, max(1, round(ema))

            return await self._store.mutate(key, self._state_ttl_seconds, mutate)
        except Exception as exc:
            if self._fail_open_on_error:
                self._log_internal_error(
                    "category token resolve failed; using 0",
                    exc,
                    vendor=vendor,
                    model=model,
                )
                return 0
            raise

    async def _update_category_tokens(
        self,
        *,
        vendor: str,
        model: str,
        category: str,
        actual_tokens: int,
    ) -> None:
        """Update the running EMA for a category's token count."""

        actual_tokens = self._coerce_required_tokens(actual_tokens, "actual_tokens")
        key = self._category_key(vendor=vendor, model=model, category=category)
        alpha = self._category_ema_alpha

        try:
            def mutate(raw: dict[str, str], _now: float) -> tuple[dict[str, str], None]:
                count = _to_int(raw.get("count"), 0)
                old_ema = _to_float(raw.get("ema"), None)
                if old_ema is None or count == 0:
                    new_ema = float(actual_tokens)
                else:
                    new_ema = old_ema * (1.0 - alpha) + float(actual_tokens) * alpha
                return {
                    "ema": f"{new_ema:.4f}",
                    "count": str(count + 1),
                }, None

            await self._store.mutate(key, self._state_ttl_seconds, mutate)
        except Exception as exc:
            if self._fail_open_on_error:
                self._log_internal_error(
                    "category token update failed; ignoring",
                    exc,
                    vendor=vendor,
                    model=model,
                )
                return
            raise

    async def inspect_category_tokens(
        self,
        *,
        vendor: str,
        model: str,
        category: str,
    ) -> tuple[float, int]:
        """Return ``(ema, sample_count)`` for diagnostics/testing."""

        vendor = self._coerce_required_scope_value("vendor", vendor)
        model = self._coerce_required_scope_value("model", model)
        category = self._coerce_required_scope_value("category", category)
        key = self._category_key(vendor=vendor, model=model, category=category)

        try:
            def mutate(
                raw: dict[str, str],
                _now: float,
            ) -> tuple[dict[str, str] | None, tuple[float, int]]:
                ema = _to_float(raw.get("ema"), 0.0)
                count = _to_int(raw.get("count"), 0)
                return None, (ema or 0.0, count)

            return await self._store.mutate(key, self._state_ttl_seconds, mutate)
        except Exception as exc:
            if self._fail_open_on_error:
                self._log_internal_error(
                    "inspect_category_tokens failed; returning default",
                    exc,
                    vendor=vendor,
                    model=model,
                )
                return (0.0, 0)
            raise

    def _category_key(self, *, vendor: str, model: str, category: str) -> str:
        vendor_key = _sanitize_scope_part(vendor)
        model_key = _sanitize_scope_part(model)
        cat_key = _sanitize_scope_part(category)
        return f"{self._namespace}:cat:{vendor_key}:{model_key}:{cat_key}"


def _sanitize_scope_part(value: str) -> str:
    compact = value.strip().lower()
    compact = re.sub(r"[^a-z0-9._-]+", "_", compact)
    return compact or "unknown"


def _normalize_policies(policies: Mapping[str, VendorPolicy]) -> dict[str, VendorPolicy]:
    normalized: dict[str, VendorPolicy] = {}
    for vendor, vendor_policy in policies.items():
        normalized_overrides = {
            _sanitize_scope_part(model_name): override
            for model_name, override in vendor_policy.model_overrides.items()
        }
        normalized[_sanitize_scope_part(vendor)] = VendorPolicy(
            base=vendor_policy.base,
            model_overrides=normalized_overrides,
        )
    return normalized


def _load_state(raw: Mapping[str, str], policy: ScopePolicy) -> ScopeState:
    if not raw:
        return ScopeState(
            request_rate=policy.initial_request_rate,
            token_rate=policy.initial_token_rate,
        )
    return ScopeState(
        request_rate=_to_float(raw.get("request_rate"), policy.initial_request_rate),
        token_rate=_to_float(raw.get("token_rate"), policy.initial_token_rate),
        next_request_at=_to_float(raw.get("next_request_at"), 0.0),
        next_token_at=_to_float(raw.get("next_token_at"), 0.0),
        cooldown_until=_to_float(raw.get("cooldown_until"), 0.0),
        success_count=_to_int(raw.get("success_count"), 0),
        failure_count=_to_int(raw.get("failure_count"), 0),
        updated_at=_to_float(raw.get("updated_at"), 0.0),
        ceiling_request_rate=_to_float(raw.get("ceiling_request_rate"), 0.0),
        ceiling_token_rate=_to_float(raw.get("ceiling_token_rate"), 0.0),
        ceiling_consecutive_at_max=_to_int(raw.get("ceiling_consecutive_at_max"), 0),
        ceiling_last_adjusted_at=_to_float(raw.get("ceiling_last_adjusted_at"), 0.0),
    )


def _dump_state(state: ScopeState) -> dict[str, str]:
    return {
        "request_rate": f"{state.request_rate:.12f}",
        "token_rate": f"{state.token_rate:.12f}",
        "next_request_at": f"{state.next_request_at:.12f}",
        "next_token_at": f"{state.next_token_at:.12f}",
        "cooldown_until": f"{state.cooldown_until:.12f}",
        "success_count": str(int(state.success_count)),
        "failure_count": str(int(state.failure_count)),
        "updated_at": f"{state.updated_at:.12f}",
        "ceiling_request_rate": f"{state.ceiling_request_rate:.12f}",
        "ceiling_token_rate": f"{state.ceiling_token_rate:.12f}",
        "ceiling_consecutive_at_max": str(int(state.ceiling_consecutive_at_max)),
        "ceiling_last_adjusted_at": f"{state.ceiling_last_adjusted_at:.12f}",
    }


def _load_model_limit_state(fields: Mapping[str, str]) -> ModelLimitState:
    return ModelLimitState(
        active=_to_int(fields.get("active"), 0) == 1,
        request_rate=_to_float(fields.get("request_rate"), 0.0),
        token_rate=_to_float(fields.get("token_rate"), 0.0),
        next_request_at=_to_float(fields.get("next_request_at"), 0.0),
        next_token_at=_to_float(fields.get("next_token_at"), 0.0),
        cooldown_until=_to_float(fields.get("cooldown_until"), 0.0),
        success_count=_to_int(fields.get("success_count"), 0),
        failure_count=_to_int(fields.get("failure_count"), 0),
        updated_at=_to_float(fields.get("updated_at"), 0.0),
        evidence_count=_to_int(fields.get("evidence_count"), 0),
        last_evidence_at=_to_float(fields.get("last_evidence_at"), 0.0),
        last_success_at=_to_float(fields.get("last_success_at"), 0.0),
        last_rate_limit_at=_to_float(fields.get("last_rate_limit_at"), 0.0),
    )


def _load_model_limit_states(raw: Mapping[str, str]) -> dict[str, ModelLimitState]:
    grouped: dict[str, dict[str, str]] = {}
    for key, value in raw.items():
        if not key.startswith("model:"):
            continue
        _, model_key, field_name = key.split(":", 2)
        grouped.setdefault(model_key, {})[field_name] = value
    return {
        model_key: _load_model_limit_state(fields)
        for model_key, fields in grouped.items()
    }


def _dump_model_limit_state(model_key: str, state: ModelLimitState) -> dict[str, str]:
    prefix = f"model:{model_key}:"
    return {
        f"{prefix}active": "1" if state.active else "0",
        f"{prefix}request_rate": f"{state.request_rate:.12f}",
        f"{prefix}token_rate": f"{state.token_rate:.12f}",
        f"{prefix}next_request_at": f"{state.next_request_at:.12f}",
        f"{prefix}next_token_at": f"{state.next_token_at:.12f}",
        f"{prefix}cooldown_until": f"{state.cooldown_until:.12f}",
        f"{prefix}success_count": str(int(state.success_count)),
        f"{prefix}failure_count": str(int(state.failure_count)),
        f"{prefix}updated_at": f"{state.updated_at:.12f}",
        f"{prefix}evidence_count": str(int(state.evidence_count)),
        f"{prefix}last_evidence_at": f"{state.last_evidence_at:.12f}",
        f"{prefix}last_success_at": f"{state.last_success_at:.12f}",
        f"{prefix}last_rate_limit_at": f"{state.last_rate_limit_at:.12f}",
    }


def _dump_hierarchy_state(
    vendor_state: ScopeState,
    models: Mapping[str, ModelLimitState],
) -> dict[str, str]:
    dumped = _dump_state(vendor_state)
    for model_key, model_state in models.items():
        dumped.update(_dump_model_limit_state(model_key, model_state))
    return dumped


def _effective_max_request_rate(state: ScopeState, policy: ScopePolicy) -> float:
    """Return effective ceiling for request rate, considering adaptive growth."""
    if state.ceiling_request_rate > 0:
        abs_max = (
            policy.absolute_max_request_rate
            if policy.absolute_max_request_rate is not None
            else policy.max_request_rate
        )
        return min(state.ceiling_request_rate, abs_max)
    return policy.max_request_rate


def _effective_max_token_rate(state: ScopeState, policy: ScopePolicy) -> float:
    """Return effective ceiling for token rate, considering adaptive growth."""
    if state.ceiling_token_rate > 0:
        abs_max = (
            policy.absolute_max_token_rate
            if policy.absolute_max_token_rate is not None
            else policy.max_token_rate
        )
        return min(state.ceiling_token_rate, abs_max)
    return policy.max_token_rate


def _ceiling_enabled(policy: ScopePolicy) -> bool:
    """Return True if adaptive ceiling is configured for this policy."""
    return (
        (
            policy.absolute_max_request_rate is not None
            and policy.absolute_max_request_rate > policy.max_request_rate
        )
        or (
            policy.absolute_max_token_rate is not None
            and policy.absolute_max_token_rate > policy.max_token_rate
        )
    )


def _clamp_state(state: ScopeState, policy: ScopePolicy) -> None:
    max_req = _effective_max_request_rate(state, policy)
    max_tok = _effective_max_token_rate(state, policy)
    state.request_rate = min(max_req, max(policy.min_request_rate, state.request_rate))
    state.token_rate = min(max_tok, max(policy.min_token_rate, state.token_rate))
    state.next_request_at = max(0.0, state.next_request_at)
    state.next_token_at = max(0.0, state.next_token_at)
    state.cooldown_until = max(0.0, state.cooldown_until)


def _scope_wait_seconds(state: ScopeState | ModelLimitState, *, now: float) -> float:
    return max(
        0.0,
        state.next_request_at - now,
        state.next_token_at - now,
        state.cooldown_until - now,
    )


def _reserve_scope(
    state: ScopeState | ModelLimitState,
    *,
    request_rate: float,
    token_rate: float,
    now: float,
    estimated_tokens: int,
) -> None:
    request_interval = 1.0 / request_rate
    token_interval = float(estimated_tokens) / token_rate if estimated_tokens > 0 else 0.0
    state.next_request_at = max(now, state.next_request_at) + request_interval
    state.next_token_at = max(now, state.next_token_at) + token_interval
    state.updated_at = now


def _apply_rate_limit_backoff(
    state: ScopeState | ModelLimitState,
    policy: ScopePolicy,
    *,
    now: float,
    cooldown_seconds: float | None,
) -> None:
    state.failure_count += 1
    state.success_count = 0
    state.request_rate = max(
        policy.min_request_rate,
        state.request_rate * policy.multiplicative_backoff,
    )
    state.token_rate = max(
        policy.min_token_rate,
        state.token_rate * policy.multiplicative_backoff,
    )
    cooldown = cooldown_seconds
    if cooldown is None:
        cooldown = policy.default_cooldown_seconds
    state.cooldown_until = max(state.cooldown_until, now + max(cooldown, 0.0))


def _apply_success_growth(
    state: ScopeState | ModelLimitState,
    policy: ScopePolicy,
    *,
    now: float,
    estimated_tokens: int,
    max_request_rate: float,
    max_token_rate: float,
) -> None:
    state.failure_count = max(state.failure_count - 1, 0)
    state.success_count += 1
    if state.success_count <= policy.startup_successes:
        state.request_rate = min(
            max_request_rate,
            state.request_rate * policy.startup_multiplier,
        )
        state.token_rate = min(
            max_token_rate,
            state.token_rate * policy.startup_multiplier,
        )
        state.updated_at = now
        return

    request_step = _exploration_step(
        step=policy.request_additive_increase,
        policy=policy,
    )
    state.request_rate = min(
        max_request_rate,
        state.request_rate + request_step,
    )
    token_step = max(
        policy.token_additive_increase,
        float(estimated_tokens) * 0.03,
    )
    state.token_rate = min(
        max_token_rate,
        state.token_rate + _exploration_step(step=token_step, policy=policy),
    )
    state.updated_at = now


def _clamp_model_limit_state(state: ModelLimitState, policy: ScopePolicy) -> None:
    if state.active:
        state.request_rate = min(
            policy.max_request_rate,
            max(policy.min_request_rate, state.request_rate),
        )
        state.token_rate = min(
            policy.max_token_rate,
            max(policy.min_token_rate, state.token_rate),
        )
    else:
        state.request_rate = 0.0
        state.token_rate = 0.0
        state.next_request_at = 0.0
        state.next_token_at = 0.0
        state.cooldown_until = 0.0
    state.next_request_at = max(0.0, state.next_request_at)
    state.next_token_at = max(0.0, state.next_token_at)
    state.cooldown_until = max(0.0, state.cooldown_until)


def _deactivate_model_limit_state(state: ModelLimitState) -> None:
    state.active = False
    state.request_rate = 0.0
    state.token_rate = 0.0
    state.next_request_at = 0.0
    state.next_token_at = 0.0
    state.cooldown_until = 0.0
    state.success_count = 0
    state.failure_count = 0
    state.evidence_count = 0
    state.last_evidence_at = 0.0


def _update_adaptive_ceiling(
    state: ScopeState,
    policy: ScopePolicy,
    *,
    is_rate_limited: bool,
    is_success: bool,
    now: float,
) -> None:
    """Adjust effective ceiling based on sustained utilization or rate-limit failures.

    When the current rate stays near the ceiling for *ceiling_sustain_successes*
    consecutive successes (and enough time has elapsed since the last adjustment),
    the ceiling is grown by *ceiling_growth_factor*, up to *absolute_max_*.

    On rate-limit failure while the ceiling is elevated above the initial max, the
    ceiling is shrunk by *ceiling_shrink_factor*, never below the initial max.
    """
    if not _ceiling_enabled(policy):
        return

    eff_max_req = _effective_max_request_rate(state, policy)
    eff_max_tok = _effective_max_token_rate(state, policy)
    abs_max_req = (
        policy.absolute_max_request_rate
        if policy.absolute_max_request_rate is not None
        else policy.max_request_rate
    )
    abs_max_tok = (
        policy.absolute_max_token_rate
        if policy.absolute_max_token_rate is not None
        else policy.max_token_rate
    )

    if is_rate_limited:
        # Shrink ceiling on rate-limit when elevated above the initial max.
        if eff_max_req > policy.max_request_rate or eff_max_tok > policy.max_token_rate:
            state.ceiling_request_rate = max(
                policy.max_request_rate,
                eff_max_req * policy.ceiling_shrink_factor,
            )
            state.ceiling_token_rate = max(
                policy.max_token_rate,
                eff_max_tok * policy.ceiling_shrink_factor,
            )
            state.ceiling_last_adjusted_at = now
        state.ceiling_consecutive_at_max = 0
        return

    if not is_success:
        # Neutral/non-success outcomes must not count toward ceiling growth.
        state.ceiling_consecutive_at_max = max(0, state.ceiling_consecutive_at_max - 1)
        return

    # Track sustained utilization near ceiling.
    near_req = state.request_rate >= policy.ceiling_utilization_threshold * eff_max_req
    near_tok = state.token_rate >= policy.ceiling_utilization_threshold * eff_max_tok
    if near_req or near_tok:
        state.ceiling_consecutive_at_max += 1
    else:
        # Slowly decay instead of hard reset to tolerate brief dips.
        state.ceiling_consecutive_at_max = max(0, state.ceiling_consecutive_at_max - 1)

    time_since_adjust = (
        (now - state.ceiling_last_adjusted_at)
        if state.ceiling_last_adjusted_at > 0
        else float("inf")
    )
    if (
        state.ceiling_consecutive_at_max >= policy.ceiling_sustain_successes
        and time_since_adjust >= policy.ceiling_min_interval_seconds
        and (eff_max_req < abs_max_req or eff_max_tok < abs_max_tok)
    ):
        state.ceiling_request_rate = min(
            abs_max_req, eff_max_req * policy.ceiling_growth_factor
        )
        state.ceiling_token_rate = min(
            abs_max_tok, eff_max_tok * policy.ceiling_growth_factor
        )
        state.ceiling_consecutive_at_max = 0
        state.ceiling_last_adjusted_at = now


def _apply_header_feedback(
    *,
    state: ScopeState,
    policy: ScopePolicy,
    snapshot: HeaderSnapshot,
    now: float,
    estimated_tokens: int,
    adjust_rates: bool = True,
) -> None:
    max_req = _effective_max_request_rate(state, policy)
    max_tok = _effective_max_token_rate(state, policy)
    retry_after_seconds = _resolve_retry_after_seconds(snapshot=snapshot, now=now)
    # Requests dimension
    if snapshot.request_remaining is not None and snapshot.request_reset_seconds is not None:
        reset = max(snapshot.request_reset_seconds, 0.001)
        if snapshot.request_remaining <= 0:
            state.cooldown_until = max(state.cooldown_until, now + reset)
        elif adjust_rates:
            derived_rate = snapshot.request_remaining / reset
            state.request_rate = _blend_rate(
                current=state.request_rate,
                target=derived_rate,
                min_rate=policy.min_request_rate,
                max_rate=max_req,
            )
    elif (
        adjust_rates
        and snapshot.request_limit is not None
        and snapshot.request_reset_seconds is not None
    ):
        reset = max(snapshot.request_reset_seconds, 0.001)
        derived_rate = snapshot.request_limit / reset
        state.request_rate = _blend_rate(
            current=state.request_rate,
            target=derived_rate,
            min_rate=policy.min_request_rate,
            max_rate=max_req,
        )

    # Tokens dimension
    if snapshot.token_remaining is not None and snapshot.token_reset_seconds is not None:
        reset = max(snapshot.token_reset_seconds, 0.001)
        if snapshot.token_remaining <= float(max(estimated_tokens, 1)):
            state.cooldown_until = max(state.cooldown_until, now + reset)
        elif adjust_rates:
            derived_rate = snapshot.token_remaining / reset
            state.token_rate = _blend_rate(
                current=state.token_rate,
                target=derived_rate,
                min_rate=policy.min_token_rate,
                max_rate=max_tok,
            )
    elif (
        adjust_rates
        and snapshot.token_limit is not None
        and snapshot.token_reset_seconds is not None
    ):
        reset = max(snapshot.token_reset_seconds, 0.001)
        derived_rate = snapshot.token_limit / reset
        state.token_rate = _blend_rate(
            current=state.token_rate,
            target=derived_rate,
            min_rate=policy.min_token_rate,
            max_rate=max_tok,
        )

    if retry_after_seconds is not None:
        state.cooldown_until = max(state.cooldown_until, now + retry_after_seconds)


def _blend_rate(*, current: float, target: float, min_rate: float, max_rate: float) -> float:
    if math.isnan(target) or math.isinf(target):
        return current
    clipped_target = min(max_rate, max(min_rate, target))
    # Conservative smoothing keeps rates stable while still adapting quickly.
    alpha = DEFAULT_RATE_BLEND_ALPHA
    return current * (1.0 - alpha) + clipped_target * alpha


def _is_rate_limit_event(
    *,
    status_code: int | None,
    snapshot: HeaderSnapshot,
    error_message: str | None,
) -> bool:
    if status_code == 429:
        return True
    if _has_retry_after(snapshot):
        return True
    if snapshot.request_remaining is not None and snapshot.request_remaining <= 0:
        return True
    if snapshot.token_remaining is not None and snapshot.token_remaining <= 0:
        return True
    if not error_message:
        return False
    lowered = error_message.lower()
    needles = (
        "rate limit",
        "too many requests",
        "resource_exhausted",
        "quota exceeded",
        "429",
    )
    return any(needle in lowered for needle in needles)


def _is_success_result(
    *,
    status_code: int | None,
    error_message: str | None,
) -> bool:
    if error_message:
        return False
    if status_code is None:
        return False
    return 200 <= status_code < 300


def _rate_limit_source(
    *,
    status_code: int | None,
    snapshot: HeaderSnapshot,
    error_message: str | None,
) -> str:
    if status_code == 429:
        return "status_429"
    if _has_retry_after(snapshot):
        return "retry_after"
    if snapshot.request_remaining is not None and snapshot.request_remaining <= 0:
        return "header_requests_remaining_zero"
    if snapshot.token_remaining is not None and snapshot.token_remaining <= 0:
        return "header_tokens_remaining_zero"
    if error_message and _is_rate_limit_event(
        status_code=status_code,
        snapshot=snapshot,
        error_message=error_message,
    ):
        return "error_message"
    return "none"


def _has_retry_after(snapshot: HeaderSnapshot) -> bool:
    if snapshot.retry_after_seconds is not None and snapshot.retry_after_seconds > 0:
        return True
    return snapshot.retry_after_at is not None


def _resolve_retry_after_seconds(*, snapshot: HeaderSnapshot, now: float) -> float | None:
    if snapshot.retry_after_seconds is not None:
        return max(snapshot.retry_after_seconds, 0.0)
    if snapshot.retry_after_at is not None:
        return max(snapshot.retry_after_at - now, 0.0)
    return None


def _exploration_step(*, step: float, policy: ScopePolicy) -> float:
    if policy.exploration_probability <= 0:
        return step
    if random.random() >= policy.exploration_probability:
        return step
    return step * policy.exploration_multiplier


_DURATION_TOKEN_RE = re.compile(r"([0-9]*\.?[0-9]+)(ms|s|m|h|d)")
_DURATION_MULTIPLIER = {
    "ms": 0.001,
    "s": 1.0,
    "m": 60.0,
    "h": 3600.0,
    "d": 86400.0,
}


def parse_rate_limit_headers(headers: Mapping[str, str] | None) -> HeaderSnapshot:
    """Parse rate-limit headers from response.

    Recognises OpenAI-style ``x-ratelimit-*`` headers, IETF
    ``ratelimit-limit`` / ``ratelimit-remaining`` / ``ratelimit-reset``
    headers (draft-ietf-httpapi-ratelimit-headers), and the standard
    ``retry-after`` header.  OpenAI-style headers take precedence when
    both families are present.
    """

    if not headers:
        return HeaderSnapshot()

    lowered = {str(key).strip().lower(): str(value).strip() for key, value in headers.items()}

    # -- OpenAI-style headers (primary) --
    request_limit = _to_float(lowered.get("x-ratelimit-limit-requests"), None)
    request_remaining = _to_float(lowered.get("x-ratelimit-remaining-requests"), None)
    request_reset_seconds = _parse_duration_seconds(lowered.get("x-ratelimit-reset-requests"))
    token_limit = _to_float(lowered.get("x-ratelimit-limit-tokens"), None)
    token_remaining = _to_float(lowered.get("x-ratelimit-remaining-tokens"), None)
    token_reset_seconds = _parse_duration_seconds(lowered.get("x-ratelimit-reset-tokens"))

    # -- IETF RateLimit headers (fallback for request dimension) --
    if request_limit is None:
        request_limit = _parse_ietf_numeric(lowered.get("ratelimit-limit"))
    if request_remaining is None:
        request_remaining = _parse_ietf_numeric(lowered.get("ratelimit-remaining"))
    if request_reset_seconds is None:
        request_reset_seconds = _parse_ietf_reset_seconds(lowered.get("ratelimit-reset"))

    retry_after_seconds, retry_after_at = _parse_retry_after(lowered.get("retry-after"))

    return HeaderSnapshot(
        request_limit=request_limit,
        request_remaining=request_remaining,
        request_reset_seconds=request_reset_seconds,
        token_limit=token_limit,
        token_remaining=token_remaining,
        token_reset_seconds=token_reset_seconds,
        retry_after_seconds=retry_after_seconds,
        retry_after_at=retry_after_at,
    )


def _parse_retry_after(value: str | None) -> tuple[float | None, float | None]:
    if value is None:
        return (None, None)
    direct = _to_float(value, None)
    if direct is not None:
        return (max(direct, 0.0), None)
    try:
        dt = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        dt = None
    if dt is None:
        return (None, None)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return (None, dt.timestamp())


def _parse_ietf_numeric(value: str | None) -> float | None:
    if value is None:
        return None
    numbers = _parse_ietf_numeric_items(value)
    if not numbers:
        return None
    return numbers[0]


def _parse_ietf_reset_seconds(value: str | None) -> float | None:
    if value is None:
        return None
    direct = _parse_duration_seconds(value)
    if direct is not None:
        return direct
    numbers = _parse_ietf_numeric_items(value)
    if not numbers:
        return None
    return min(max(number, 0.0) for number in numbers)


def _parse_ietf_numeric_items(value: str) -> list[float]:
    values: list[float] = []
    for item in value.split(","):
        stripped = item.strip()
        if not stripped:
            continue
        match = re.match(r"^([0-9]*\.?[0-9]+)", stripped)
        if match is None:
            continue
        values.append(float(match.group(1)))
    return values


def _parse_duration_seconds(value: str | None) -> float | None:
    if value is None:
        return None
    text = value.strip().lower()
    if not text:
        return None

    as_number = _to_float(text, None)
    if as_number is not None:
        return max(as_number, 0.0)

    matches = list(_DURATION_TOKEN_RE.finditer(text))
    if not matches:
        return None
    total = 0.0
    consumed = 0
    for match in matches:
        if match.start() != consumed:
            return None
        amount = float(match.group(1))
        unit = match.group(2)
        total += amount * _DURATION_MULTIPLIER[unit]
        consumed = match.end()
    if consumed != len(text):
        return None
    return max(total, 0.0)


@overload
def _to_float(value: str | None, default: None) -> float | None:
    ...


@overload
def _to_float(value: str | None, default: float) -> float:
    ...


def _to_float(value: str | None, default: float | None) -> float | None:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _to_int(value: str | None, default: int) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


class CompositeTelemetrySink:
    """Dispatch telemetry events to multiple sinks."""

    def __init__(
        self,
        sinks: list[LimiterTelemetrySink] | tuple[LimiterTelemetrySink, ...],
        *,
        logger: logging.Logger | None = None,
    ) -> None:
        self._sinks = tuple(sinks)
        self._logger = logger or logging.getLogger("rate_limiter.telemetry")

    def _dispatch(
        self,
        method: str,
        /,
        *args: object,
        **kwargs: object,
    ) -> Awaitable[None] | None:
        pending: list[Awaitable[object]] = []
        for sink in self._sinks:
            try:
                result = getattr(sink, method)(*args, **kwargs)
                if inspect.isawaitable(result):
                    pending.append(cast(Awaitable[object], result))
            except Exception as exc:
                self._logger.warning(
                    "rate_limiter: telemetry sink %s.%s failed: %s: %s",
                    type(sink).__name__,
                    method,
                    type(exc).__name__,
                    exc,
                )
                continue
        if not pending:
            return None
        return self._drain_pending(pending)

    async def _drain_pending(self, pending: list[Awaitable[object]]) -> None:
        results = await asyncio.gather(*pending, return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                self._logger.warning(
                    "rate_limiter: async telemetry sink failed: %s: %s",
                    type(result).__name__,
                    result,
                )
                continue

    def on_acquire_start(
        self,
        *,
        vendor: str,
        model: str,
        category: str | None,
        estimated_tokens: int,
    ) -> Awaitable[None] | None:
        return self._dispatch(
            "on_acquire_start",
            vendor=vendor,
            model=model,
            category=category,
            estimated_tokens=estimated_tokens,
        )

    def on_acquire_granted(
        self,
        *,
        vendor: str,
        model: str,
        category: str | None,
        estimated_tokens: int,
        wait_seconds: float,
    ) -> Awaitable[None] | None:
        return self._dispatch(
            "on_acquire_granted",
            vendor=vendor,
            model=model,
            category=category,
            estimated_tokens=estimated_tokens,
            wait_seconds=wait_seconds,
        )

    def on_record_result(
        self,
        *,
        vendor: str,
        model: str,
        estimated_tokens: int,
        actual_tokens: int | None,
        status_code: int | None,
        is_rate_limited: bool,
        retry_after_seconds: float | None,
        source: str,
    ) -> Awaitable[None] | None:
        return self._dispatch(
            "on_record_result",
            vendor=vendor,
            model=model,
            estimated_tokens=estimated_tokens,
            actual_tokens=actual_tokens,
            status_code=status_code,
            is_rate_limited=is_rate_limited,
            retry_after_seconds=retry_after_seconds,
            source=source,
        )

    def on_high_load(self, event: LoadEvent) -> Awaitable[None] | None:
        return self._dispatch("on_high_load", event)

    def on_stall(self, *, event: WaitEvent, action: StallAction) -> Awaitable[None] | None:
        return self._dispatch("on_stall", event=event, action=action)

    def on_state_snapshot(
        self,
        *,
        vendor: str,
        model: str,
        state: ScopeState,
        now: float,
    ) -> Awaitable[None] | None:
        return self._dispatch(
            "on_state_snapshot",
            vendor=vendor,
            model=model,
            state=state,
            now=now,
        )


class _LoggerTelemetrySink:
    """Logger-only sink layered on top of cached metrics sinks."""

    def __init__(
        self,
        *,
        logger: logging.Logger,
        model_allowlist: set[str] | None = None,
        model_fallback: str = "other",
    ) -> None:
        self._logger = logger
        self._model_allowlist = (
            {self._normalize_label(part) for part in model_allowlist}
            if model_allowlist
            else None
        )
        self._model_fallback = self._normalize_label(model_fallback) or "other"

    def on_acquire_start(
        self,
        *,
        vendor: str,
        model: str,
        category: str | None,
        estimated_tokens: int,
    ) -> None:
        return None

    def on_acquire_granted(
        self,
        *,
        vendor: str,
        model: str,
        category: str | None,
        estimated_tokens: int,
        wait_seconds: float,
    ) -> None:
        return None

    def on_record_result(
        self,
        *,
        vendor: str,
        model: str,
        estimated_tokens: int,
        actual_tokens: int | None,
        status_code: int | None,
        is_rate_limited: bool,
        retry_after_seconds: float | None,
        source: str,
    ) -> None:
        if not is_rate_limited:
            return None
        scope = self._scope(vendor=vendor, model=model)
        self._log_loki_event(
            level=logging.WARNING,
            payload={
                "event": "rate_limited",
                "component": "adaptive_rate_limiter",
                "vendor": scope["vendor"],
                "model": scope["model"],
                "estimated_tokens": int(max(estimated_tokens, 0)),
                "actual_tokens": int(actual_tokens) if actual_tokens is not None else None,
                "status_code": status_code,
                "retry_after_seconds": retry_after_seconds,
                "source": source,
            },
        )

    def on_high_load(self, event: LoadEvent) -> None:
        scope = self._scope(vendor=event.vendor, model=event.model)
        self._log_loki_event(
            level=logging.WARNING,
            payload={
                "event": "high_load",
                "component": "adaptive_rate_limiter",
                "vendor": scope["vendor"],
                "model": scope["model"],
                "category": event.category,
                "wait_seconds": event.wait_seconds,
                "elapsed_seconds": event.elapsed_seconds,
                "threshold_seconds": event.threshold_seconds,
                "estimated_tokens": event.estimated_tokens,
            },
        )

    def on_stall(self, *, event: WaitEvent, action: StallAction) -> None:
        if action is not StallAction.CANCEL:
            return None
        scope = self._scope(vendor=event.vendor, model=event.model)
        self._log_loki_event(
            level=logging.ERROR,
            payload={
                "event": "stall_cancel",
                "component": "adaptive_rate_limiter",
                "vendor": scope["vendor"],
                "model": scope["model"],
                "category": event.category,
                "wait_seconds": event.wait_seconds,
                "elapsed_seconds": event.elapsed_seconds,
                "estimated_tokens": event.estimated_tokens,
            },
        )

    def on_state_snapshot(
        self,
        *,
        vendor: str,
        model: str,
        state: ScopeState,
        now: float,
    ) -> None:
        return None

    def _scope(self, *, vendor: str, model: str) -> dict[str, str]:
        vendor_key = self._normalize_label(vendor)
        model_key = self._normalize_label(model)
        if self._model_allowlist is not None and model_key not in self._model_allowlist:
            model_key = self._model_fallback
        return {
            "vendor": vendor_key,
            "model": model_key,
        }

    def _normalize_label(self, value: str) -> str:
        lowered = value.strip().lower()
        normalized = _LABEL_SANITIZE_RE.sub("_", lowered)
        return normalized.strip("_") or "unknown"

    def _log_loki_event(self, *, level: int, payload: dict[str, object]) -> None:
        self._logger.log(level, json.dumps(payload, sort_keys=True, separators=(",", ":")))


class PrometheusTelemetrySink:
    """Prometheus-first sink with sparse Loki-style logs and optional Tempo spans."""

    def __init__(
        self,
        *,
        namespace: str = "rl",
        registry: PrometheusCollectorRegistry | None = None,
        model_allowlist: set[str] | None = None,
        model_fallback: str = "other",
        wait_seconds_buckets: tuple[float, ...] = DEFAULT_WAIT_SECONDS_BUCKETS,
        logger: logging.Logger | None = None,
        log_events: bool = True,
        trace_events: bool = False,
        trace_baseline_sample_rate: float = DEFAULT_TRACE_BASELINE_SAMPLE_RATE,
        trace_slow_wait_seconds: float = DEFAULT_TRACE_SLOW_WAIT_SECONDS,
        random_fn: Callable[[], float] = random.random,
    ) -> None:
        if not _PROMETHEUS_AVAILABLE:
            raise ImportError(
                "PrometheusTelemetrySink requires 'prometheus-client'. "
                "Install it with pip install prometheus-client."
            )
        if not (0 <= trace_baseline_sample_rate <= 1):
            raise ValueError("trace_baseline_sample_rate must be in [0, 1]")
        if trace_slow_wait_seconds < 0:
            raise ValueError("trace_slow_wait_seconds must be >= 0")

        prefix = _metric_prefix(namespace)
        active_registry = registry or cast(PrometheusCollectorRegistry, REGISTRY)
        self._model_allowlist = (
            {self._normalize_label(part) for part in model_allowlist}
            if model_allowlist
            else None
        )
        self._model_fallback = self._normalize_label(model_fallback) or "other"
        self._logger = logger
        self._log_events = log_events and logger is not None
        self._trace_baseline_sample_rate = trace_baseline_sample_rate
        self._trace_slow_wait_seconds = trace_slow_wait_seconds
        self._random = random_fn
        self._tracer = None
        if trace_events and _OTEL_AVAILABLE:
            self._tracer = cast(Any, trace).get_tracer("rate_limiter.telemetry")

        histogram_buckets = tuple(wait_seconds_buckets)
        cache_key = (prefix, id(active_registry), histogram_buckets)
        cached_metrics = _PROM_METRICS_CACHE.get(cache_key)
        if cached_metrics is not None:
            self._requests_total = cached_metrics["requests_total"]
            self._grants_total = cached_metrics["grants_total"]
            self._wait_seconds = cached_metrics["wait_seconds"]
            self._tokens_estimated_total = cached_metrics["tokens_estimated_total"]
            self._tokens_actual_total = cached_metrics["tokens_actual_total"]
            self._results_total = cached_metrics["results_total"]
            self._rate_limited_total = cached_metrics["rate_limited_total"]
            self._high_load_total = cached_metrics["high_load_total"]
            self._stall_total = cached_metrics["stall_total"]
            self._learned_request_rate = cached_metrics["learned_request_rate"]
            self._learned_token_rate = cached_metrics["learned_token_rate"]
            self._cooldown_remaining_seconds = cached_metrics["cooldown_remaining_seconds"]
            self._success_count = cached_metrics["success_count"]
            self._failure_count = cached_metrics["failure_count"]
            return

        labels = ("vendor", "model")
        counter_factory = cast(Callable[..., Any], _PrometheusCounterFactory)
        gauge_factory = cast(Callable[..., Any], _PrometheusGaugeFactory)
        histogram_factory = cast(Callable[..., Any], _PrometheusHistogramFactory)
        self._requests_total = counter_factory(
            f"{prefix}_requests_total",
            "Number of acquire calls started.",
            labelnames=labels,
            registry=active_registry,
        )
        self._grants_total = counter_factory(
            f"{prefix}_grants_total",
            "Number of acquire calls granted.",
            labelnames=labels,
            registry=active_registry,
        )
        self._wait_seconds = histogram_factory(
            f"{prefix}_wait_seconds",
            "Acquire wait seconds.",
            labelnames=labels,
            buckets=histogram_buckets,
            registry=active_registry,
        )
        self._tokens_estimated_total = counter_factory(
            f"{prefix}_tokens_estimated_total",
            "Total estimated tokens from granted acquires.",
            labelnames=labels,
            registry=active_registry,
        )
        self._tokens_actual_total = counter_factory(
            f"{prefix}_tokens_actual_total",
            "Total actual tokens reported in record_result.",
            labelnames=labels,
            registry=active_registry,
        )
        self._results_total = counter_factory(
            f"{prefix}_upstream_results_total",
            "Results reported through record_result.",
            labelnames=("vendor", "model", "status_class"),
            registry=active_registry,
        )
        self._rate_limited_total = counter_factory(
            f"{prefix}_rate_limited_total",
            "Rate-limit outcomes reported through record_result.",
            labelnames=("vendor", "model", "source"),
            registry=active_registry,
        )
        self._high_load_total = counter_factory(
            f"{prefix}_high_load_total",
            "High-load signals emitted by limiter.",
            labelnames=labels,
            registry=active_registry,
        )
        self._stall_total = counter_factory(
            f"{prefix}_stall_total",
            "Stall hook invocations grouped by action.",
            labelnames=("vendor", "model", "action"),
            registry=active_registry,
        )
        self._learned_request_rate = gauge_factory(
            f"{prefix}_learned_request_rate",
            "Current learned request-per-second rate.",
            labelnames=labels,
            registry=active_registry,
        )
        self._learned_token_rate = gauge_factory(
            f"{prefix}_learned_token_rate",
            "Current learned token-per-second rate.",
            labelnames=labels,
            registry=active_registry,
        )
        self._cooldown_remaining_seconds = gauge_factory(
            f"{prefix}_cooldown_remaining_seconds",
            "Seconds until cooldown clears for this scope.",
            labelnames=labels,
            registry=active_registry,
        )
        self._success_count = gauge_factory(
            f"{prefix}_success_count",
            "Current success_count from adaptive state.",
            labelnames=labels,
            registry=active_registry,
        )
        self._failure_count = gauge_factory(
            f"{prefix}_failure_count",
            "Current failure_count from adaptive state.",
            labelnames=labels,
            registry=active_registry,
        )
        _PROM_METRICS_CACHE[cache_key] = {
            "requests_total": self._requests_total,
            "grants_total": self._grants_total,
            "wait_seconds": self._wait_seconds,
            "tokens_estimated_total": self._tokens_estimated_total,
            "tokens_actual_total": self._tokens_actual_total,
            "results_total": self._results_total,
            "rate_limited_total": self._rate_limited_total,
            "high_load_total": self._high_load_total,
            "stall_total": self._stall_total,
            "learned_request_rate": self._learned_request_rate,
            "learned_token_rate": self._learned_token_rate,
            "cooldown_remaining_seconds": self._cooldown_remaining_seconds,
            "success_count": self._success_count,
            "failure_count": self._failure_count,
        }

    def on_acquire_start(
        self,
        *,
        vendor: str,
        model: str,
        category: str | None,
        estimated_tokens: int,
    ) -> None:
        scope = self._scope(vendor=vendor, model=model)
        self._requests_total.labels(**scope).inc()

    def on_acquire_granted(
        self,
        *,
        vendor: str,
        model: str,
        category: str | None,
        estimated_tokens: int,
        wait_seconds: float,
    ) -> None:
        scope = self._scope(vendor=vendor, model=model)
        self._grants_total.labels(**scope).inc()
        self._wait_seconds.labels(**scope).observe(max(wait_seconds, 0.0))
        if estimated_tokens > 0:
            self._tokens_estimated_total.labels(**scope).inc(float(estimated_tokens))
        self._trace_event(
            "rate_limiter.acquire",
            attributes={
                "rl.vendor": scope["vendor"],
                "rl.model": scope["model"],
                "rl.category": category or "",
                "rl.estimated_tokens": int(max(estimated_tokens, 0)),
                "rl.wait_seconds": float(max(wait_seconds, 0.0)),
                "rl.blocked": bool(wait_seconds > 0),
            },
            force=wait_seconds >= self._trace_slow_wait_seconds,
        )

    def on_record_result(
        self,
        *,
        vendor: str,
        model: str,
        estimated_tokens: int,
        actual_tokens: int | None,
        status_code: int | None,
        is_rate_limited: bool,
        retry_after_seconds: float | None,
        source: str,
    ) -> None:
        scope = self._scope(vendor=vendor, model=model)
        self._results_total.labels(
            vendor=scope["vendor"],
            model=scope["model"],
            status_class=_status_class(status_code),
        ).inc()
        if actual_tokens is not None and actual_tokens > 0:
            self._tokens_actual_total.labels(**scope).inc(float(actual_tokens))
        if is_rate_limited:
            self._rate_limited_total.labels(
                vendor=scope["vendor"],
                model=scope["model"],
                source=source or "unknown",
            ).inc()
            self._log_loki_event(
                level=logging.WARNING,
                payload={
                    "event": "rate_limited",
                    "component": "adaptive_rate_limiter",
                    "vendor": scope["vendor"],
                    "model": scope["model"],
                    "estimated_tokens": int(max(estimated_tokens, 0)),
                    "actual_tokens": int(actual_tokens) if actual_tokens is not None else None,
                    "status_code": status_code,
                    "retry_after_seconds": retry_after_seconds,
                    "source": source,
                },
            )
        self._trace_event(
            "rate_limiter.record_result",
            attributes={
                "rl.vendor": scope["vendor"],
                "rl.model": scope["model"],
                "rl.estimated_tokens": int(max(estimated_tokens, 0)),
                "rl.actual_tokens": int(actual_tokens) if actual_tokens is not None else 0,
                "rl.status_code": int(status_code) if status_code is not None else 0,
                "rl.rate_limited": bool(is_rate_limited),
                "rl.rate_limit_source": source,
            },
            force=is_rate_limited,
        )

    def on_high_load(self, event: LoadEvent) -> None:
        scope = self._scope(vendor=event.vendor, model=event.model)
        self._high_load_total.labels(**scope).inc()
        self._log_loki_event(
            level=logging.WARNING,
            payload={
                "event": "high_load",
                "component": "adaptive_rate_limiter",
                "vendor": scope["vendor"],
                "model": scope["model"],
                "category": event.category,
                "wait_seconds": event.wait_seconds,
                "elapsed_seconds": event.elapsed_seconds,
                "threshold_seconds": event.threshold_seconds,
                "estimated_tokens": event.estimated_tokens,
            },
        )
        self._trace_event(
            "rate_limiter.high_load",
            attributes={
                "rl.vendor": scope["vendor"],
                "rl.model": scope["model"],
                "rl.category": event.category or "",
                "rl.wait_seconds": float(max(event.wait_seconds, 0.0)),
                "rl.elapsed_seconds": float(max(event.elapsed_seconds, 0.0)),
                "rl.threshold_seconds": float(max(event.threshold_seconds, 0.0)),
            },
            force=True,
        )

    def on_stall(self, *, event: WaitEvent, action: StallAction) -> None:
        scope = self._scope(vendor=event.vendor, model=event.model)
        self._stall_total.labels(
            vendor=scope["vendor"],
            model=scope["model"],
            action=action.value,
        ).inc()
        if action is StallAction.CANCEL:
            self._log_loki_event(
                level=logging.ERROR,
                payload={
                    "event": "stall_cancel",
                    "component": "adaptive_rate_limiter",
                    "vendor": scope["vendor"],
                    "model": scope["model"],
                    "category": event.category,
                    "wait_seconds": event.wait_seconds,
                    "elapsed_seconds": event.elapsed_seconds,
                    "estimated_tokens": event.estimated_tokens,
                },
            )
        self._trace_event(
            "rate_limiter.stall",
            attributes={
                "rl.vendor": scope["vendor"],
                "rl.model": scope["model"],
                "rl.category": event.category or "",
                "rl.wait_seconds": float(max(event.wait_seconds, 0.0)),
                "rl.elapsed_seconds": float(max(event.elapsed_seconds, 0.0)),
                "rl.stall_action": action.value,
            },
            force=action is StallAction.CANCEL,
        )

    def on_state_snapshot(
        self,
        *,
        vendor: str,
        model: str,
        state: ScopeState,
        now: float,
    ) -> None:
        scope = self._scope(vendor=vendor, model=model)
        self._learned_request_rate.labels(**scope).set(state.request_rate)
        self._learned_token_rate.labels(**scope).set(state.token_rate)
        self._cooldown_remaining_seconds.labels(**scope).set(
            max(0.0, state.cooldown_until - now)
        )
        self._success_count.labels(**scope).set(float(state.success_count))
        self._failure_count.labels(**scope).set(float(state.failure_count))

    def _scope(self, *, vendor: str, model: str) -> dict[str, str]:
        vendor_key = self._normalize_label(vendor)
        model_key = self._normalize_label(model)
        if self._model_allowlist is not None and model_key not in self._model_allowlist:
            model_key = self._model_fallback
        return {
            "vendor": vendor_key,
            "model": model_key,
        }

    def _normalize_label(self, value: str) -> str:
        lowered = value.strip().lower()
        normalized = _LABEL_SANITIZE_RE.sub("_", lowered)
        return normalized.strip("_") or "unknown"

    def _log_loki_event(self, *, level: int, payload: dict[str, object]) -> None:
        if not self._log_events or self._logger is None:
            return
        self._logger.log(level, json.dumps(payload, sort_keys=True, separators=(",", ":")))

    def _trace_event(
        self,
        name: str,
        *,
        attributes: Mapping[str, object],
        force: bool = False,
    ) -> None:
        if self._tracer is None:
            return
        if not force and self._random() > self._trace_baseline_sample_rate:
            return
        with self._tracer.start_as_current_span(name) as span:
            for key, value in attributes.items():
                if value is None:
                    continue
                span.set_attribute(key, value)


def combine_telemetry_sinks(*sinks: LimiterTelemetrySink | None) -> LimiterTelemetrySink:
    """Combine sinks while keeping None and no-op sinks cheap."""

    active = [
        sink
        for sink in sinks
        if sink is not None and type(sink) is not NoopTelemetrySink
    ]
    if not active:
        return NoopTelemetrySink()
    if len(active) == 1:
        return active[0]
    return CompositeTelemetrySink(active)


def build_telemetry_from_env(
    *,
    env: Mapping[str, str] | None = None,
    logger: logging.Logger | None = None,
) -> LimiterTelemetrySink:
    """Build optional telemetry sink from environment variables."""

    source = os.environ if env is None else env
    if not _as_bool(source.get("RL_TELEMETRY_ENABLED"), default=False):
        return NoopTelemetrySink()

    provider = (source.get("RL_TELEMETRY_PROVIDER") or "prometheus").strip().lower()
    if provider != "prometheus":
        _warn(logger, f"Unsupported RL_TELEMETRY_PROVIDER={provider!r}; using noop sink.")
        return NoopTelemetrySink()

    if not _PROMETHEUS_AVAILABLE:
        _warn(
            logger,
            "RL_TELEMETRY_ENABLED is true but prometheus-client is unavailable; using noop sink.",
        )
        return NoopTelemetrySink()

    namespace = (source.get("RL_TELEMETRY_NAMESPACE") or "rl").strip() or "rl"
    allowlist_raw = (source.get("RL_TELEMETRY_MODEL_ALLOWLIST") or "").strip()
    model_allowlist = _parse_csv_set(allowlist_raw)
    fallback = (source.get("RL_TELEMETRY_MODEL_FALLBACK") or "other").strip() or "other"
    log_events = _as_bool(source.get("RL_TELEMETRY_LOG_EVENTS"), default=True)
    trace_events = _as_bool(source.get("RL_TELEMETRY_TRACE_EVENTS"), default=False)
    trace_baseline_sample_rate = _as_float(
        source.get("RL_TELEMETRY_TRACE_BASELINE_SAMPLE_RATE"),
        default=DEFAULT_TRACE_BASELINE_SAMPLE_RATE,
    )
    trace_slow_wait_seconds = _as_float(
        source.get("RL_TELEMETRY_TRACE_SLOW_WAIT_SECONDS"),
        default=DEFAULT_TRACE_SLOW_WAIT_SECONDS,
    )
    cache_key = (
        namespace,
        allowlist_raw,
        fallback,
        str(trace_events),
        str(trace_baseline_sample_rate),
        str(trace_slow_wait_seconds),
    )
    cached = _ENV_TELEMETRY_CACHE.get(cache_key)
    if cached is None:
        cached = PrometheusTelemetrySink(
            namespace=namespace,
            model_allowlist=model_allowlist,
            model_fallback=fallback,
            logger=None,
            log_events=False,
            trace_events=trace_events,
            trace_baseline_sample_rate=trace_baseline_sample_rate,
            trace_slow_wait_seconds=trace_slow_wait_seconds,
        )
        _ENV_TELEMETRY_CACHE[cache_key] = cached

    if not log_events:
        return cached

    active_logger = logger or logging.getLogger("rate_limiter.telemetry")
    return combine_telemetry_sinks(
        cached,
        _LoggerTelemetrySink(
            logger=active_logger,
            model_allowlist=model_allowlist,
            model_fallback=fallback,
        ),
    )


def get_package_version() -> str:
    """Return the installed package version when available."""

    try:
        return metadata.version("adaptive-rate-limiter")
    except metadata.PackageNotFoundError:
        return "0.0.0"


def get_packaged_dashboard_text(filename: str = "rate-limiter-observability-dashboard.json") -> str:
    """Return bundled Grafana dashboard JSON text."""

    return resources.files("rate_limiter").joinpath("dashboards", filename).read_text(
        encoding="utf-8"
    )


def get_packaged_dashboard_json(filename: str = "rate-limiter-observability-dashboard.json") -> dict[str, Any]:
    """Return bundled Grafana dashboard JSON as a dictionary."""

    return cast(dict[str, Any], json.loads(get_packaged_dashboard_text(filename)))


def _metric_prefix(namespace: str) -> str:
    compact = _METRIC_NAME_RE.sub("_", namespace.strip())
    compact = re.sub(r"_+", "_", compact)
    compact = compact.strip("_")
    if not compact:
        return "rl"
    if compact[0].isdigit():
        compact = f"rl_{compact}"
    return compact


def _status_class(status_code: int | None) -> str:
    if status_code is None:
        return "unknown"
    if status_code == 429:
        return "429"
    if 200 <= status_code < 300:
        return "2xx"
    if 400 <= status_code < 500:
        return "4xx"
    if 500 <= status_code < 600:
        return "5xx"
    return "other"


def _as_bool(raw: str | None, *, default: bool) -> bool:
    if raw is None:
        return default
    lowered = raw.strip().lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    return default


def _as_float(raw: str | None, *, default: float) -> float:
    if raw is None:
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


def _parse_csv_set(raw: str) -> set[str] | None:
    if not raw:
        return None
    values = [part.strip().lower() for part in raw.split(",")]
    compact = {value for value in values if value}
    return compact or None


def _warn(logger: logging.Logger | None, message: str) -> None:
    if logger is None:
        return
    logger.warning(message)
