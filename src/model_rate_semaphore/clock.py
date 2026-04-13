from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Protocol

DEFAULT_DAILY_LIMIT_WINDOW_SECONDS = 86_400
DEFAULT_DAILY_LIMIT_RETENTION_WINDOWS = 3


class AsyncClock(Protocol):
    def now_us(self) -> int:
        ...

    async def sleep(self, delay_seconds: float) -> None:
        ...


class WallClock(Protocol):
    def now_epoch_seconds(self) -> int:
        ...


class MonotonicClock:
    def now_us(self) -> int:
        return time.monotonic_ns() // 1_000

    async def sleep(self, delay_seconds: float) -> None:
        await asyncio.sleep(delay_seconds)


class SystemWallClock:
    def now_epoch_seconds(self) -> int:
        return time.time_ns() // 1_000_000_000


@dataclass(frozen=True, slots=True)
class FixedWindow:
    window_id: int
    started_at_epoch_seconds: int
    resets_at_epoch_seconds: int
    expires_at_epoch_seconds: int

    def retry_after_seconds(self, *, now_epoch_seconds: int) -> float:
        return max(0.0, self.resets_at_epoch_seconds - now_epoch_seconds)


def fixed_window_for_epoch(
    now_epoch_seconds: int,
    *,
    window_seconds: int = DEFAULT_DAILY_LIMIT_WINDOW_SECONDS,
    retention_windows: int = DEFAULT_DAILY_LIMIT_RETENTION_WINDOWS,
) -> FixedWindow:
    if window_seconds <= 0:
        raise ValueError("window_seconds must be > 0")
    if retention_windows <= 0:
        raise ValueError("retention_windows must be > 0")

    window_id = now_epoch_seconds // window_seconds
    started_at_epoch_seconds = window_id * window_seconds
    resets_at_epoch_seconds = started_at_epoch_seconds + window_seconds
    expires_at_epoch_seconds = resets_at_epoch_seconds + (
        (retention_windows - 1) * window_seconds
    )
    return FixedWindow(
        window_id=window_id,
        started_at_epoch_seconds=started_at_epoch_seconds,
        resets_at_epoch_seconds=resets_at_epoch_seconds,
        expires_at_epoch_seconds=expires_at_epoch_seconds,
    )
