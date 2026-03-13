"""Example: use AdaptiveRateSemaphore with the official OpenAI async client.

Install dependencies before running:

    pip install openai
    pip install .

Set OPENAI_API_KEY in the environment, then run:

    python examples/openai_async_client.py
"""

from __future__ import annotations

import asyncio
import sys
import time
from dataclasses import dataclass
from typing import Any

import openai
from openai import AsyncOpenAI

from rate_limiter import (
    AdaptiveRateSemaphore,
    InMemoryStateStore,
    ScopePolicy,
    ScopeState,
    StallAction,
    VendorPolicy,
    WaitEvent,
)


def _normalize_headers(headers: Any) -> dict[str, str]:
    """Convert SDK/header objects into the mapping expected by record_result."""

    if headers is None or not hasattr(headers, "items"):
        return {}
    return {str(key): str(value) for key, value in headers.items()}


def _usage_total_tokens(response: Any) -> int | None:
    usage = getattr(response, "usage", None)
    total_tokens = getattr(usage, "total_tokens", None)
    return total_tokens if isinstance(total_tokens, int) else None


@dataclass(slots=True)
class QueueSnapshot:
    waiting: bool = False
    event: WaitEvent | None = None


class TerminalQueueReporter:
    """Print limiter wait state every few seconds while acquire() is blocked."""

    def __init__(
        self,
        *,
        vendor: str,
        model: str,
        interval_seconds: float = 5.0,
    ) -> None:
        self._limiter: AdaptiveRateSemaphore | None = None
        self._vendor = vendor
        self._model = model
        self._interval_seconds = interval_seconds
        self._lock = asyncio.Lock()
        self._snapshot = QueueSnapshot()
        self._stop_event = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    def attach_limiter(self, limiter: AdaptiveRateSemaphore) -> None:
        self._limiter = limiter

    async def start(self) -> None:
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is not None:
            await self._task

    async def on_wait(self, event: WaitEvent) -> None:
        async with self._lock:
            first_wait = not self._snapshot.waiting
            self._snapshot.waiting = True
            self._snapshot.event = event

        if first_wait:
            asyncio.create_task(self._print_wait_status(prefix="blocked"))

    async def on_stall(self, event: WaitEvent) -> StallAction:
        async with self._lock:
            self._snapshot.waiting = True
            self._snapshot.event = event

        asyncio.create_task(self._print_wait_status(prefix="stall"))
        return StallAction.CONTINUE

    async def mark_acquired(self) -> None:
        async with self._lock:
            event = self._snapshot.event
            self._snapshot.waiting = False

        if event is None:
            print("[rate-limiter] request granted immediately")
            return
        print(
            "[rate-limiter] request granted after "
            f"{event.elapsed_seconds:.1f}s of limiter wait"
        )

    async def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self._interval_seconds)
                break
            except asyncio.TimeoutError:
                pass

            waiting = await self._is_waiting()
            if waiting:
                await self._print_wait_status(prefix="status")

    async def _is_waiting(self) -> bool:
        async with self._lock:
            return self._snapshot.waiting

    async def _print_wait_status(self, *, prefix: str) -> None:
        async with self._lock:
            event = self._snapshot.event
        if event is None:
            return
        line = await self._format_wait_status(prefix=prefix, event=event)
        print(line)

    async def _format_wait_status(self, *, prefix: str, event: WaitEvent) -> str:
        if self._limiter is None:
            return (
                f"[rate-limiter] {prefix}: waiting={event.elapsed_seconds:.1f}s "
                f"retry_in~{event.wait_seconds:.1f}s"
            )
        state = await self._limiter.inspect_state(vendor=self._vendor, model=self._model)
        return _format_queue_status(prefix=prefix, event=event, state=state)


def _format_queue_status(*, prefix: str, event: WaitEvent, state: ScopeState) -> str:
    now = time.time()
    cooldown_remaining = max(0.0, state.cooldown_until - now)
    next_request = max(0.0, state.next_request_at - now)
    next_token = max(0.0, state.next_token_at - now)
    return (
        f"[rate-limiter] {prefix}: waiting={event.elapsed_seconds:.1f}s "
        f"retry_in~{event.wait_seconds:.1f}s cooldown={cooldown_remaining:.1f}s "
        f"next_request={next_request:.1f}s next_tokens={next_token:.1f}s "
        f"learned_rps={state.request_rate:.2f} learned_tps={state.token_rate:.0f}"
    )


async def stream_openai_with_limiter(
    *,
    client: AsyncOpenAI,
    limiter: AdaptiveRateSemaphore,
    queue_reporter: TerminalQueueReporter,
    model: str,
    prompt: str,
) -> str:
    estimated_tokens = await limiter.acquire(
        vendor="openai",
        model=model,
        category="responses",
    )
    await queue_reporter.mark_acquired()

    try:
        async with client.responses.stream(
            model=model,
            input=prompt,
        ) as stream:
            async for event in stream:
                if event.type == "response.output_text.delta":
                    sys.stdout.write(event.delta)
                    sys.stdout.flush()

            response = await stream.get_final_response()
    except openai.APIStatusError as exc:
        await limiter.record_result(
            vendor="openai",
            model=model,
            category="responses",
            estimated_tokens=estimated_tokens,
            headers=_normalize_headers(getattr(exc.response, "headers", None)),
            status_code=exc.status_code,
            error_message=str(exc),
        )
        raise

    await limiter.record_result(
        vendor="openai",
        model=model,
        category="responses",
        estimated_tokens=estimated_tokens,
        actual_tokens=_usage_total_tokens(response),
        status_code=200,
    )
    sys.stdout.write("\n")
    return response.output_text


async def main() -> None:
    model = "gpt-5.2"
    queue_reporter: TerminalQueueReporter | None = None
    limiter: AdaptiveRateSemaphore | None = None

    try:
        queue_reporter = TerminalQueueReporter(
            vendor="openai",
            model=model,
            interval_seconds=5.0,
        )
        limiter = AdaptiveRateSemaphore(
            store=InMemoryStateStore(),
            fail_open_on_error=False,
            on_wait=queue_reporter.on_wait,
            on_stall=queue_reporter.on_stall,
            policies={
                "openai": VendorPolicy(
                    base=ScopePolicy(
                        initial_request_rate=1.0,
                        max_request_rate=20.0,
                    )
                )
            },
        )
        queue_reporter.attach_limiter(limiter)
        await queue_reporter.start()

        # Disable SDK retries so the limiter can observe real 429 responses.
        async with AsyncOpenAI(max_retries=0) as client:
            answer = await stream_openai_with_limiter(
                client=client,
                limiter=limiter,
                queue_reporter=queue_reporter,
                model=model,
                prompt="Write a haiku about distributed rate limiting.",
            )
            print(f"\nFinal text length: {len(answer)}")
    finally:
        if queue_reporter is not None:
            await queue_reporter.stop()
        if limiter is not None:
            await limiter.aclose()


if __name__ == "__main__":
    asyncio.run(main())
