from __future__ import annotations

import asyncio
import time
from typing import Protocol


class AsyncClock(Protocol):
    def now_us(self) -> int:
        ...

    async def sleep(self, delay_seconds: float) -> None:
        ...


class MonotonicClock:
    def now_us(self) -> int:
        return time.monotonic_ns() // 1_000

    async def sleep(self, delay_seconds: float) -> None:
        await asyncio.sleep(delay_seconds)
