from __future__ import annotations

import math
from dataclasses import dataclass, field
from numbers import Integral


def _validate_optional_rate(name: str, value: float | None) -> None:
    if value is None:
        return
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if value <= 0:
        raise ValueError(f"{name} must be > 0")


def _validate_optional_positive_int(name: str, value: int | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")

    normalized = int(value)
    if normalized <= 0:
        raise ValueError(f"{name} must be > 0")
    return normalized


def _validate_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")

    normalized = int(value)
    if normalized <= 0:
        raise ValueError(f"{name} must be > 0")
    return normalized


def _validate_positive_float(name: str, value: float) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if value <= 0:
        raise ValueError(f"{name} must be > 0")


def _validate_nonnegative_float(name: str, value: float) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if value < 0:
        raise ValueError(f"{name} must be >= 0")


def _validate_fraction(name: str, value: float) -> None:
    _validate_positive_float(name, value)
    if value > 1.0:
        raise ValueError(f"{name} must be <= 1")


def _signature_milliseconds(seconds: float) -> int:
    return max(1, int(seconds * 1000))


@dataclass(frozen=True, slots=True)
class AdaptivePolicySettings:
    initial_rpm: float = 12.0
    min_rpm: float = 2.0
    max_rpm: float = 600.0
    default_ms_per_token: float = 25.0
    default_service_tokens: float = 256.0
    min_service_seconds: float = 0.1
    cooldown_after_rate_limit_seconds: float = 30.0
    increase_interval_seconds: float = 15.0
    increase_factor_per_window: float = 1.02
    min_successes_per_window: int = 8
    min_window_tokens: int = 4_096
    slowdown_tolerance: float = 1.15
    slowdown_decrease_factor: float = 0.9
    rate_limit_decrease_factor: float = 0.8
    min_decrease_interval_seconds: float = 20.0
    fast_ms_per_token_ewma_weight: float = 0.2
    slow_ms_per_token_ewma_weight: float = 0.05
    max_upward_step_fraction_per_interval: float = 0.02
    min_upward_step_rpm: float = 0.5

    def __post_init__(self) -> None:
        for field_name, value in (
            ("initial_rpm", self.initial_rpm),
            ("min_rpm", self.min_rpm),
            ("max_rpm", self.max_rpm),
            ("default_ms_per_token", self.default_ms_per_token),
            ("default_service_tokens", self.default_service_tokens),
            ("min_service_seconds", self.min_service_seconds),
            (
                "cooldown_after_rate_limit_seconds",
                self.cooldown_after_rate_limit_seconds,
            ),
            ("increase_interval_seconds", self.increase_interval_seconds),
            ("increase_factor_per_window", self.increase_factor_per_window),
            ("slowdown_tolerance", self.slowdown_tolerance),
            ("slowdown_decrease_factor", self.slowdown_decrease_factor),
            ("rate_limit_decrease_factor", self.rate_limit_decrease_factor),
            ("min_decrease_interval_seconds", self.min_decrease_interval_seconds),
            (
                "fast_ms_per_token_ewma_weight",
                self.fast_ms_per_token_ewma_weight,
            ),
            (
                "slow_ms_per_token_ewma_weight",
                self.slow_ms_per_token_ewma_weight,
            ),
            (
                "max_upward_step_fraction_per_interval",
                self.max_upward_step_fraction_per_interval,
            ),
            ("min_upward_step_rpm", self.min_upward_step_rpm),
        ):
            _validate_positive_float(field_name, value)

        normalized_successes = _validate_positive_int(
            "min_successes_per_window",
            self.min_successes_per_window,
        )
        if normalized_successes != self.min_successes_per_window:
            object.__setattr__(self, "min_successes_per_window", normalized_successes)

        normalized_window_tokens = _validate_positive_int(
            "min_window_tokens",
            self.min_window_tokens,
        )
        if normalized_window_tokens != self.min_window_tokens:
            object.__setattr__(self, "min_window_tokens", normalized_window_tokens)

        if self.min_rpm > self.initial_rpm:
            raise ValueError("min_rpm must be <= initial_rpm")
        if self.initial_rpm > self.max_rpm:
            raise ValueError("initial_rpm must be <= max_rpm")
        if self.increase_factor_per_window < 1.0:
            raise ValueError("increase_factor_per_window must be >= 1")
        if self.slowdown_tolerance < 1.0:
            raise ValueError("slowdown_tolerance must be >= 1")

        for field_name, value in (
            ("slowdown_decrease_factor", self.slowdown_decrease_factor),
            ("rate_limit_decrease_factor", self.rate_limit_decrease_factor),
            (
                "fast_ms_per_token_ewma_weight",
                self.fast_ms_per_token_ewma_weight,
            ),
            (
                "slow_ms_per_token_ewma_weight",
                self.slow_ms_per_token_ewma_weight,
            ),
            (
                "max_upward_step_fraction_per_interval",
                self.max_upward_step_fraction_per_interval,
            ),
        ):
            _validate_fraction(field_name, value)

        if self.fast_ms_per_token_ewma_weight < self.slow_ms_per_token_ewma_weight:
            raise ValueError(
                "fast_ms_per_token_ewma_weight must be >= slow_ms_per_token_ewma_weight"
            )

    @property
    def config_signature(self) -> str:
        return "|".join(
            [
                "adaptive:v2",
                f"init={format(self.initial_rpm, '.17g')}",
                f"min={format(self.min_rpm, '.17g')}",
                f"max={format(self.max_rpm, '.17g')}",
                f"mspt={format(self.default_ms_per_token, '.17g')}",
                f"svcTokens={format(self.default_service_tokens, '.17g')}",
                f"minSvcMs={_signature_milliseconds(self.min_service_seconds)}",
                (
                    "cooldownMs="
                    f"{_signature_milliseconds(self.cooldown_after_rate_limit_seconds)}"
                ),
                (
                    "upIntervalMs="
                    f"{_signature_milliseconds(self.increase_interval_seconds)}"
                ),
                f"upFactor={format(self.increase_factor_per_window, '.17g')}",
                f"minWins={self.min_successes_per_window}",
                f"minTokens={self.min_window_tokens}",
                f"slowTol={format(self.slowdown_tolerance, '.17g')}",
                f"slowDown={format(self.slowdown_decrease_factor, '.17g')}",
                f"rateLimitDown={format(self.rate_limit_decrease_factor, '.17g')}",
                (
                    "minDownIntervalMs="
                    f"{_signature_milliseconds(self.min_decrease_interval_seconds)}"
                ),
                f"fastEwma={format(self.fast_ms_per_token_ewma_weight, '.17g')}",
                f"slowEwma={format(self.slow_ms_per_token_ewma_weight, '.17g')}",
                (
                    "maxUpFrac="
                    f"{format(self.max_upward_step_fraction_per_interval, '.17g')}"
                ),
                f"minUpStep={format(self.min_upward_step_rpm, '.17g')}",
            ]
        )


@dataclass(frozen=True, slots=True)
class RateLimitBackoffSettings:
    enabled: bool = True
    base_seconds: float = 10.0
    max_seconds: float = 60.0
    multiplier: float = 2.0
    decay_step_seconds: float = 30.0
    min_increase_interval_seconds: float = 10.0

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError("enabled must be a bool")

        _validate_positive_float("base_seconds", self.base_seconds)
        _validate_positive_float("max_seconds", self.max_seconds)
        _validate_positive_float("multiplier", self.multiplier)
        _validate_positive_float("decay_step_seconds", self.decay_step_seconds)
        _validate_nonnegative_float(
            "min_increase_interval_seconds",
            self.min_increase_interval_seconds,
        )

        if self.max_seconds < self.base_seconds:
            raise ValueError("max_seconds must be >= base_seconds")
        if self.multiplier < 1.0:
            raise ValueError("multiplier must be >= 1")

    @property
    def config_signature(self) -> str:
        return "|".join(
            [
                "rlb:v2",
                f"enabled={1 if self.enabled else 0}",
                f"baseMs={_signature_milliseconds(self.base_seconds)}",
                f"maxMs={_signature_milliseconds(self.max_seconds)}",
                f"mult={format(self.multiplier, '.17g')}",
                f"decayMs={_signature_milliseconds(self.decay_step_seconds)}",
                (
                    "minIncreaseMs="
                    f"{_signature_milliseconds(max(0.001, self.min_increase_interval_seconds))}"
                ),
            ]
        )


@dataclass(frozen=True, slots=True)
class ModelLimits:
    rpm: float | None = None
    tpm: float | None = None
    rpd: int | None = None
    idle_ttl_seconds: float = 3_600.0

    def __post_init__(self) -> None:
        _validate_optional_rate("rpm", self.rpm)
        _validate_optional_rate("tpm", self.tpm)
        normalized_rpd = _validate_optional_positive_int("rpd", self.rpd)
        if normalized_rpd != self.rpd:
            object.__setattr__(self, "rpd", normalized_rpd)
        if not math.isfinite(self.idle_ttl_seconds):
            raise ValueError("idle_ttl_seconds must be finite")
        if self.idle_ttl_seconds <= 0:
            raise ValueError("idle_ttl_seconds must be > 0")

    @property
    def is_adaptive(self) -> bool:
        return self.rpm is None and self.tpm is None and self.rpd is None

    @property
    def config_signature(self) -> str:
        if self.is_adaptive:
            return "adaptive:v2"
        return "|".join(
            [
                "fixed:v2",
                "" if self.rpm is None else format(self.rpm, ".17g"),
                "" if self.tpm is None else format(self.tpm, ".17g"),
                "" if self.rpd is None else str(self.rpd),
            ]
        )


@dataclass(frozen=True, slots=True)
class RedisLimiterSettings:
    namespace: str = "essential-rate-limiter:v1"
    busy_threshold_seconds: float = 1_800.0
    queued_lease_seconds: float = 10.0
    running_lease_seconds: float = 90.0
    heartbeat_interval_seconds: float = 10.0
    min_poll_seconds: float = 0.05
    max_poll_seconds: float = 2.0
    reaper_batch_size: int = 128
    adaptive_policy: AdaptivePolicySettings = field(default_factory=AdaptivePolicySettings)
    rate_limit_backoff: RateLimitBackoffSettings = field(default_factory=RateLimitBackoffSettings)

    def __post_init__(self) -> None:
        for field_name, value in (
            ("busy_threshold_seconds", self.busy_threshold_seconds),
            ("queued_lease_seconds", self.queued_lease_seconds),
            ("running_lease_seconds", self.running_lease_seconds),
            ("heartbeat_interval_seconds", self.heartbeat_interval_seconds),
            ("min_poll_seconds", self.min_poll_seconds),
            ("max_poll_seconds", self.max_poll_seconds),
        ):
            if not math.isfinite(value):
                raise ValueError(f"{field_name} must be finite")
            if value <= 0:
                raise ValueError(f"{field_name} must be > 0")
        if self.max_poll_seconds < self.min_poll_seconds:
            raise ValueError("max_poll_seconds must be >= min_poll_seconds")
        if self.queued_lease_seconds <= self.max_poll_seconds:
            raise ValueError("queued_lease_seconds must be > max_poll_seconds")
        if self.running_lease_seconds <= self.heartbeat_interval_seconds:
            raise ValueError("running_lease_seconds must be > heartbeat_interval_seconds")
        if self.running_lease_seconds < self.heartbeat_interval_seconds * 3:
            raise ValueError(
                "running_lease_seconds must be at least 3x heartbeat_interval_seconds"
            )
        if self.reaper_batch_size <= 0:
            raise ValueError("reaper_batch_size must be > 0")
        if not isinstance(self.adaptive_policy, AdaptivePolicySettings):
            raise TypeError("adaptive_policy must be an AdaptivePolicySettings instance")
        if not isinstance(self.rate_limit_backoff, RateLimitBackoffSettings):
            raise TypeError("rate_limit_backoff must be a RateLimitBackoffSettings instance")
