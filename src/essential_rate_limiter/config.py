from __future__ import annotations

import math
from dataclasses import dataclass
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
            return "adaptive:v1"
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
