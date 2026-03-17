"""Synthetic benchmark for adaptive limiter growth under synthetic provider traffic.

The benchmark launches many fake "model runs" across multiple vendor/model
scopes. Each run:

1. waits on the limiter,
2. sleeps for a fixed duration to simulate model runtime,
3. records a successful result back into the limiter.

Optional synthetic provider caps can inject rate limits to exercise header-driven
or headerless discovery under flat or hierarchical upstream policies.

Artifacts are written under benchmark_results/<timestamp>/.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import statistics
import time
from collections import deque
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    HAS_MATPLOTLIB = True
except Exception:  # pragma: no cover - benchmark fallback
    HAS_MATPLOTLIB = False

from rate_limiter import (
    AdaptiveRateSemaphore,
    InMemoryStateStore,
    LoadEvent,
    ScopePolicy,
    ScopeState,
    StallAction,
    WaitEvent,
)


DEFAULT_VENDORS = ("openai", "anthropic", "google", "mistral")
DEFAULT_MODELS = ("small", "base", "large", "reasoning")


@dataclass(slots=True)
class RequestRecord:
    request_id: int
    vendor: str
    model: str
    submitted_s: float
    acquired_s: float
    completed_s: float
    wait_s: float
    run_s: float
    total_s: float
    estimated_tokens: int
    actual_tokens: int
    attempts: int
    rate_limited_attempts: int


@dataclass(slots=True)
class ScopeCounter:
    submitted: int = 0
    waiting: int = 0
    active: int = 0
    completed: int = 0
    rate_limited_attempts: int = 0
    peak_waiting: int = 0
    peak_active: int = 0


@dataclass(slots=True)
class GlobalSnapshot:
    submitted: int
    waiting: int
    active: int
    completed: int
    rate_limited_attempts: int


class FakeProviderRateLimit:
    """Sliding-window fake upstream cap, typically per vendor/model scope."""

    def __init__(self, *, limit_per_window: int, window_seconds: float) -> None:
        self._limit_per_window = limit_per_window
        self._window_seconds = window_seconds
        self._lock = asyncio.Lock()
        self._accepted: dict[tuple[str, str], deque[float]] = {}

    async def try_start(self, *, scope: tuple[str, str]) -> tuple[bool, float]:
        now = time.monotonic()
        async with self._lock:
            bucket = self._accepted.setdefault(scope, deque())
            self._prune(bucket, now)
            if len(bucket) < self._limit_per_window:
                bucket.append(now)
                return True, 0.0

            retry_after = self._window_seconds - (now - bucket[0])
            return False, max(retry_after, 0.0)

    async def snapshot(
        self,
        *,
        scopes: list[tuple[str, str]],
    ) -> tuple[int, int, dict[tuple[str, str], int]]:
        now = time.monotonic()
        async with self._lock:
            per_scope: dict[tuple[str, str], int] = {}
            aggregate = 0
            for scope in scopes:
                bucket = self._accepted.setdefault(scope, deque())
                self._prune(bucket, now)
                per_scope[scope] = len(bucket)
                aggregate += len(bucket)
            return aggregate, self._limit_per_window * len(scopes), per_scope

    def _prune(self, bucket: deque[float], now: float) -> None:
        while bucket and (now - bucket[0]) >= self._window_seconds:
            bucket.popleft()


class ProviderRateLimit(Protocol):
    async def try_start(self, *, scope: tuple[str, str]) -> tuple[bool, float]:
        ...

    async def snapshot(
        self,
        *,
        scopes: list[tuple[str, str]],
    ) -> tuple[int, int, dict[tuple[str, str], int]]:
        ...


class FakeHierarchicalProviderRateLimit:
    """Sliding-window fake upstream cap with vendor-wide and scope-specific limits."""

    def __init__(
        self,
        *,
        vendor_limit_per_window: int,
        window_seconds: float,
        scope_limit_overrides: Mapping[tuple[str, str], int] | None = None,
    ) -> None:
        self._vendor_limit_per_window = vendor_limit_per_window
        self._window_seconds = window_seconds
        self._scope_limit_overrides = {
            scope: limit
            for scope, limit in (scope_limit_overrides or {}).items()
            if limit > 0
        }
        self._lock = asyncio.Lock()
        self._accepted_by_vendor: dict[str, deque[float]] = {}
        self._accepted_by_scope: dict[tuple[str, str], deque[float]] = {}

    async def try_start(self, *, scope: tuple[str, str]) -> tuple[bool, float]:
        vendor, _model = scope
        now = time.monotonic()
        async with self._lock:
            vendor_bucket = self._accepted_by_vendor.setdefault(vendor, deque())
            scope_bucket = self._accepted_by_scope.setdefault(scope, deque())
            self._prune(vendor_bucket, now)
            self._prune(scope_bucket, now)

            retry_after = 0.0
            if self._vendor_limit_per_window > 0 and len(vendor_bucket) >= self._vendor_limit_per_window:
                retry_after = max(retry_after, self._window_seconds - (now - vendor_bucket[0]))

            scope_limit = self._scope_limit_overrides.get(scope)
            if scope_limit is not None and len(scope_bucket) >= scope_limit:
                retry_after = max(retry_after, self._window_seconds - (now - scope_bucket[0]))

            if retry_after > 0:
                return False, max(retry_after, 0.0)

            vendor_bucket.append(now)
            scope_bucket.append(now)
            return True, 0.0

    async def snapshot(
        self,
        *,
        scopes: list[tuple[str, str]],
    ) -> tuple[int, int, dict[tuple[str, str], int]]:
        now = time.monotonic()
        async with self._lock:
            per_scope: dict[tuple[str, str], int] = {}
            per_vendor_total: dict[str, int] = {}
            for scope in scopes:
                vendor, _model = scope
                vendor_bucket = self._accepted_by_vendor.setdefault(vendor, deque())
                scope_bucket = self._accepted_by_scope.setdefault(scope, deque())
                self._prune(vendor_bucket, now)
                self._prune(scope_bucket, now)
                per_scope[scope] = len(scope_bucket)
                per_vendor_total[vendor] = len(vendor_bucket)

            aggregate = sum(per_vendor_total.values())
            aggregate_cap = self._vendor_limit_per_window * len(per_vendor_total)
            return aggregate, aggregate_cap, per_scope

    def _prune(self, bucket: deque[float], now: float) -> None:
        while bucket and (now - bucket[0]) >= self._window_seconds:
            bucket.popleft()


class BenchmarkTracker:
    def __init__(self, scopes: list[tuple[str, str]]) -> None:
        self._lock = asyncio.Lock()
        self._global = ScopeCounter()
        self._scopes = {scope: ScopeCounter() for scope in scopes}
        self._records: list[RequestRecord] = []

    async def note_submitted(self, *, scope: tuple[str, str]) -> None:
        async with self._lock:
            self._global.submitted += 1
            self._global.waiting += 1
            self._global.peak_waiting = max(self._global.peak_waiting, self._global.waiting)

            counter = self._scopes[scope]
            counter.submitted += 1
            counter.waiting += 1
            counter.peak_waiting = max(counter.peak_waiting, counter.waiting)

    async def note_acquired(self, *, scope: tuple[str, str]) -> None:
        async with self._lock:
            self._global.waiting -= 1
            self._global.active += 1
            self._global.peak_active = max(self._global.peak_active, self._global.active)

            counter = self._scopes[scope]
            counter.waiting -= 1
            counter.active += 1
            counter.peak_active = max(counter.peak_active, counter.active)

    async def note_completed(
        self,
        *,
        scope: tuple[str, str],
        record: RequestRecord,
    ) -> None:
        async with self._lock:
            self._global.active -= 1
            self._global.completed += 1

            counter = self._scopes[scope]
            counter.active -= 1
            counter.completed += 1
            self._records.append(record)

    async def note_rate_limited(self, *, scope: tuple[str, str]) -> None:
        async with self._lock:
            self._global.rate_limited_attempts += 1
            self._scopes[scope].rate_limited_attempts += 1

    async def snapshot(self) -> tuple[GlobalSnapshot, dict[tuple[str, str], ScopeCounter]]:
        async with self._lock:
            global_copy = GlobalSnapshot(
                submitted=self._global.submitted,
                waiting=self._global.waiting,
                active=self._global.active,
                completed=self._global.completed,
                rate_limited_attempts=self._global.rate_limited_attempts,
            )
            scopes_copy = {
                scope: ScopeCounter(
                    submitted=counter.submitted,
                    waiting=counter.waiting,
                    active=counter.active,
                    completed=counter.completed,
                    rate_limited_attempts=counter.rate_limited_attempts,
                    peak_waiting=counter.peak_waiting,
                    peak_active=counter.peak_active,
                )
                for scope, counter in self._scopes.items()
            }
            return global_copy, scopes_copy

    async def records(self) -> list[RequestRecord]:
        async with self._lock:
            return list(self._records)


class HookStats:
    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._wait_events: dict[tuple[str, str], int] = {}
        self._stall_events: dict[tuple[str, str], int] = {}
        self._high_load_events: dict[tuple[str, str], int] = {}
        self._max_wait_seconds: dict[tuple[str, str], float] = {}

    async def on_wait(self, event: WaitEvent) -> None:
        key = (event.vendor, event.model)
        async with self._lock:
            self._wait_events[key] = self._wait_events.get(key, 0) + 1
            self._max_wait_seconds[key] = max(
                self._max_wait_seconds.get(key, 0.0),
                event.elapsed_seconds,
            )

    async def on_stall(self, event: WaitEvent) -> StallAction:
        key = (event.vendor, event.model)
        async with self._lock:
            self._stall_events[key] = self._stall_events.get(key, 0) + 1
            self._max_wait_seconds[key] = max(
                self._max_wait_seconds.get(key, 0.0),
                event.elapsed_seconds,
            )
        return StallAction.CONTINUE

    async def on_high_load(self, event: LoadEvent) -> None:
        key = (event.vendor, event.model)
        async with self._lock:
            self._high_load_events[key] = self._high_load_events.get(key, 0) + 1

    async def snapshot(self) -> dict[str, dict[tuple[str, str], float | int]]:
        async with self._lock:
            return {
                "wait_events": dict(self._wait_events),
                "stall_events": dict(self._stall_events),
                "high_load_events": dict(self._high_load_events),
                "max_wait_seconds": dict(self._max_wait_seconds),
            }


def build_scopes(vendors: tuple[str, ...], models: tuple[str, ...]) -> list[tuple[str, str]]:
    return [(vendor, f"{vendor}-{model}") for vendor in vendors for model in models]


def parse_model_limit_per_window(entries: list[str]) -> dict[str, int]:
    parsed: dict[str, int] = {}
    for entry in entries:
        raw = entry.strip()
        if not raw:
            continue
        model_suffix, separator, limit_text = raw.partition("=")
        if separator != "=" or not model_suffix.strip() or not limit_text.strip():
            raise ValueError(
                "model limit entries must be in the form model=limit, "
                f"received {entry!r}"
            )
        limit = int(limit_text)
        if limit <= 0:
            raise ValueError(f"model limit must be > 0, received {entry!r}")
        parsed[model_suffix.strip()] = limit
    return parsed


def build_scope_limit_overrides(
    *,
    vendors: tuple[str, ...],
    model_suffix_limits: Mapping[str, int],
) -> dict[tuple[str, str], int]:
    overrides: dict[tuple[str, str], int] = {}
    for vendor in vendors:
        for model_suffix, limit in model_suffix_limits.items():
            overrides[(vendor, f"{vendor}-{model_suffix}")] = limit
    return overrides


def benchmark_name_suffix(args: argparse.Namespace) -> str:
    parts: list[str] = []
    if args.api_limit_per_window > 0:
        parts.append(f"cap_{args.api_limit_per_window}_per_{int(args.api_window_seconds)}s")
    if args.vendor_api_limit_per_window > 0:
        parts.append(
            f"vendorcap_{args.vendor_api_limit_per_window}_per_{int(args.api_window_seconds)}s"
        )
    if args.model_limit_per_window:
        parts.append("modelcaps")
    if parts and args.provider_feedback_mode != "retry-after":
        parts.append(args.provider_feedback_mode.replace("-", "_"))
    if not parts:
        return ""
    return "_" + "_".join(parts)


async def synthetic_request(
    *,
    request_id: int,
    vendor: str,
    model: str,
    sleep_seconds: float,
    estimated_tokens: int,
    actual_tokens: int,
    limiter: AdaptiveRateSemaphore,
    tracker: BenchmarkTracker,
    provider_limit: ProviderRateLimit | None,
    provider_feedback_mode: str,
    started_at: float,
) -> None:
    scope = (vendor, model)
    submitted = time.monotonic()
    await tracker.note_submitted(scope=scope)
    attempts = 0
    rate_limited_attempts = 0

    while True:
        attempts += 1
        acquired_tokens = await limiter.acquire(
            vendor=vendor,
            model=model,
            category="synthetic",
            estimated_tokens=estimated_tokens,
        )

        if provider_limit is None:
            acquired = time.monotonic()
            await tracker.note_acquired(scope=scope)
            break

        accepted, retry_after = await provider_limit.try_start(scope=scope)
        if accepted:
            acquired = time.monotonic()
            await tracker.note_acquired(scope=scope)
            break

        rate_limited_attempts += 1
        await tracker.note_rate_limited(scope=scope)
        headers = (
            {"retry-after": f"{retry_after:.3f}"}
            if provider_feedback_mode == "retry-after"
            else None
        )
        await limiter.record_result(
            vendor=vendor,
            model=model,
            category="synthetic",
            estimated_tokens=acquired_tokens,
            actual_tokens=None,
            headers=headers,
            status_code=429,
            error_message="synthetic upstream rate limit",
        )

    await asyncio.sleep(sleep_seconds)

    await limiter.record_result(
        vendor=vendor,
        model=model,
        category="synthetic",
        estimated_tokens=acquired_tokens,
        actual_tokens=actual_tokens,
        status_code=200,
    )
    completed = time.monotonic()

    record = RequestRecord(
        request_id=request_id,
        vendor=vendor,
        model=model,
        submitted_s=submitted - started_at,
        acquired_s=acquired - started_at,
        completed_s=completed - started_at,
        wait_s=acquired - submitted,
        run_s=completed - acquired,
        total_s=completed - submitted,
        estimated_tokens=acquired_tokens,
        actual_tokens=actual_tokens,
        attempts=attempts,
        rate_limited_attempts=rate_limited_attempts,
    )
    await tracker.note_completed(scope=scope, record=record)


async def sample_timeline(
    *,
    limiter: AdaptiveRateSemaphore,
    tracker: BenchmarkTracker,
    scopes: list[tuple[str, str]],
    provider_limit: ProviderRateLimit | None,
    total_requests: int,
    sample_interval: float,
    started_at: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    global_rows: list[dict[str, Any]] = []
    scope_rows: list[dict[str, Any]] = []

    while True:
        snapshot, scope_counts = await tracker.snapshot()
        states = await asyncio.gather(
            *(limiter.inspect_state(vendor=vendor, model=model) for vendor, model in scopes)
        )
        sample_s = time.monotonic() - started_at
        if provider_limit is not None:
            (
                provider_recent_accepts,
                provider_limit_total,
                provider_per_scope,
            ) = await provider_limit.snapshot(scopes=scopes)
        else:
            provider_recent_accepts = 0
            provider_limit_total = 0
            provider_per_scope = {scope: 0 for scope in scopes}

        aggregate_request_rate = sum(state.request_rate for state in states)
        aggregate_token_rate = sum(state.token_rate for state in states)

        global_rows.append(
            {
                "sample_s": sample_s,
                "submitted": snapshot.submitted,
                "waiting": snapshot.waiting,
                "active": snapshot.active,
                "completed": snapshot.completed,
                "rate_limited_attempts": snapshot.rate_limited_attempts,
                "aggregate_request_rate": aggregate_request_rate,
                "aggregate_token_rate": aggregate_token_rate,
                "provider_recent_accepts": provider_recent_accepts,
                "provider_limit_total": provider_limit_total,
            }
        )

        for (vendor, model), state in zip(scopes, states, strict=True):
            counter = scope_counts[(vendor, model)]
            scope_rows.append(
                {
                    "sample_s": sample_s,
                    "vendor": vendor,
                    "model": model,
                    "submitted": counter.submitted,
                    "waiting": counter.waiting,
                    "active": counter.active,
                    "completed": counter.completed,
                    "request_rate": state.request_rate,
                    "token_rate": state.token_rate,
                    "cooldown_remaining": max(0.0, state.cooldown_until - time.time()),
                    "success_count": state.success_count,
                    "failure_count": state.failure_count,
                    "rate_limited_attempts": counter.rate_limited_attempts,
                    "provider_recent_accepts": provider_per_scope[(vendor, model)],
                }
            )

        if snapshot.completed >= total_requests:
            break
        await asyncio.sleep(sample_interval)

    return global_rows, scope_rows


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    idx = (len(values) - 1) * q
    lower = math.floor(idx)
    upper = math.ceil(idx)
    if lower == upper:
        return values[lower]
    fraction = idx - lower
    return values[lower] + ((values[upper] - values[lower]) * fraction)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize_scope(
    *,
    scope: tuple[str, str],
    records: list[RequestRecord],
    counter: ScopeCounter,
    final_state: ScopeState,
    hooks: dict[str, dict[tuple[str, str], float | int]],
) -> dict[str, Any]:
    waits = sorted(record.wait_s for record in records)
    totals = sorted(record.total_s for record in records)
    attempts = sorted(record.attempts for record in records)
    return {
        "vendor": scope[0],
        "model": scope[1],
        "requests": len(records),
        "avg_wait_s": statistics.fmean(waits) if waits else 0.0,
        "p50_wait_s": _percentile(waits, 0.50),
        "p95_wait_s": _percentile(waits, 0.95),
        "max_wait_s": max(waits, default=0.0),
        "avg_total_s": statistics.fmean(totals) if totals else 0.0,
        "peak_waiting": counter.peak_waiting,
        "peak_active": counter.peak_active,
        "rate_limited_attempts_total": counter.rate_limited_attempts,
        "avg_attempts": statistics.fmean(attempts) if attempts else 0.0,
        "max_attempts": max(attempts, default=0),
        "wait_events": int(hooks["wait_events"].get(scope, 0)),
        "stall_events": int(hooks["stall_events"].get(scope, 0)),
        "high_load_events": int(hooks["high_load_events"].get(scope, 0)),
        "hook_max_wait_s": float(hooks["max_wait_seconds"].get(scope, 0.0)),
        "final_request_rate": final_state.request_rate,
        "final_token_rate": final_state.token_rate,
        "final_success_count": final_state.success_count,
        "final_failure_count": final_state.failure_count,
    }


def write_markdown_summary(
    *,
    path: Path,
    config: dict[str, Any],
    summary: dict[str, Any],
    scope_rows: list[dict[str, Any]],
    plots: list[str],
) -> None:
    top_scopes = sorted(scope_rows, key=lambda row: row["final_request_rate"], reverse=True)[:8]
    lines = [
        "# Synthetic Adaptive Growth Benchmark",
        "",
        "## Configuration",
        "",
        f"- vendors: {config['vendors']}",
        f"- models_per_vendor: {config['models_per_vendor']}",
        f"- requests_per_scope: {config['requests_per_scope']}",
        f"- total_requests: {config['total_requests']}",
        f"- sleep_seconds: {config['sleep_seconds']}",
        f"- sample_interval_seconds: {config['sample_interval_seconds']}",
        f"- api_limit_per_window: {config['api_limit_per_window']}",
        f"- api_window_seconds: {config['api_window_seconds']}",
        "",
        "## Global Summary",
        "",
        f"- wall_seconds: {summary['wall_seconds']:.2f}",
        f"- peak_active_runs: {summary['peak_active_runs']}",
        f"- peak_waiting_runs: {summary['peak_waiting_runs']}",
        f"- total_rate_limited_attempts: {summary['total_rate_limited_attempts']}",
        f"- avg_attempts_per_request: {summary['avg_attempts_per_request']:.2f}",
        f"- max_attempts_per_request: {summary['max_attempts_per_request']}",
        f"- avg_wait_seconds: {summary['avg_wait_seconds']:.2f}",
        f"- p95_wait_seconds: {summary['p95_wait_seconds']:.2f}",
        f"- max_wait_seconds: {summary['max_wait_seconds']:.2f}",
        f"- avg_total_seconds: {summary['avg_total_seconds']:.2f}",
        "",
        "## Top Final Request Rates",
        "",
        "| Vendor | Model | Final Req/s | Avg Wait s | P95 Wait s | RL Attempts | Avg Attempts | Peak Active | Peak Waiting |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in top_scopes:
        lines.append(
            "| "
            f"{row['vendor']} | {row['model']} | {row['final_request_rate']:.2f} | "
            f"{row['avg_wait_s']:.2f} | {row['p95_wait_s']:.2f} | "
            f"{row['rate_limited_attempts_total']} | {row['avg_attempts']:.2f} | "
            f"{row['peak_active']} | {row['peak_waiting']} |"
        )

    if plots:
        lines.extend(["", "## Plots", ""])
        for plot in plots:
            lines.append(f"- {plot}")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_global(global_rows: list[dict[str, Any]], output_dir: Path) -> list[str]:
    if not HAS_MATPLOTLIB or not global_rows:
        return []

    xs = [row["sample_s"] for row in global_rows]
    active = [row["active"] for row in global_rows]
    waiting = [row["waiting"] for row in global_rows]
    submitted = [row["submitted"] for row in global_rows]
    completed = [row["completed"] for row in global_rows]
    aggregate_request_rate = [row["aggregate_request_rate"] for row in global_rows]
    rate_limited_attempts = [row["rate_limited_attempts"] for row in global_rows]
    provider_recent_accepts = [row["provider_recent_accepts"] for row in global_rows]
    provider_limit_total = [row["provider_limit_total"] for row in global_rows]

    plots: list[str] = []

    plt.figure(figsize=(12, 6))
    plt.plot(xs, active, label="active runs")
    plt.plot(xs, waiting, label="waiting runs")
    plt.xlabel("Seconds")
    plt.ylabel("Count")
    plt.title("Concurrent Runs And Waiting Backlog Over Time")
    plt.grid(True, alpha=0.3)
    plt.legend()
    first_plot = output_dir / "concurrency_over_time.png"
    plt.tight_layout()
    plt.savefig(first_plot, dpi=160)
    plt.close()
    plots.append(first_plot.name)

    plt.figure(figsize=(12, 6))
    plt.plot(xs, submitted, label="submitted")
    plt.plot(xs, completed, label="completed")
    plt.xlabel("Seconds")
    plt.ylabel("Count")
    plt.title("Submitted Vs Completed Requests")
    plt.grid(True, alpha=0.3)
    plt.legend()
    second_plot = output_dir / "submitted_vs_completed.png"
    plt.tight_layout()
    plt.savefig(second_plot, dpi=160)
    plt.close()
    plots.append(second_plot.name)

    plt.figure(figsize=(12, 6))
    plt.plot(xs, aggregate_request_rate, color="tab:green")
    plt.xlabel("Seconds")
    plt.ylabel("Aggregate learned request rate")
    plt.title("Aggregate Learned Request Rate Across All Scopes")
    plt.grid(True, alpha=0.3)
    third_plot = output_dir / "aggregate_request_rate.png"
    plt.tight_layout()
    plt.savefig(third_plot, dpi=160)
    plt.close()
    plots.append(third_plot.name)

    if any(value > 0 for value in rate_limited_attempts):
        plt.figure(figsize=(12, 6))
        plt.plot(xs, rate_limited_attempts, color="tab:red")
        plt.xlabel("Seconds")
        plt.ylabel("Cumulative rate-limited attempts")
        plt.title("Synthetic Upstream 429 Attempts Over Time")
        plt.grid(True, alpha=0.3)
        fourth_plot = output_dir / "rate_limited_attempts_over_time.png"
        plt.tight_layout()
        plt.savefig(fourth_plot, dpi=160)
        plt.close()
        plots.append(fourth_plot.name)

    if any(value > 0 for value in provider_limit_total):
        plt.figure(figsize=(12, 6))
        plt.plot(xs, provider_recent_accepts, label="accepted in last window")
        plt.plot(xs, provider_limit_total, label="provider window cap", linestyle="--")
        plt.xlabel("Seconds")
        plt.ylabel("Runs in provider window")
        plt.title("Provider Sliding-Window Occupancy")
        plt.grid(True, alpha=0.3)
        plt.legend()
        fifth_plot = output_dir / "provider_window_occupancy.png"
        plt.tight_layout()
        plt.savefig(fifth_plot, dpi=160)
        plt.close()
        plots.append(fifth_plot.name)

    return plots


def plot_scope_summary(scope_rows: list[dict[str, Any]], output_dir: Path) -> list[str]:
    if not HAS_MATPLOTLIB or not scope_rows:
        return []

    labels = [f"{row['vendor']}/{row['model']}" for row in scope_rows]
    values = [row["final_request_rate"] for row in scope_rows]

    plt.figure(figsize=(14, 8))
    plt.barh(labels, values)
    plt.xlabel("Final learned request rate")
    plt.ylabel("Scope")
    plt.title("Final Request Rate By Scope")
    plt.grid(True, axis="x", alpha=0.3)
    plot_path = output_dir / "final_request_rate_by_scope.png"
    plt.tight_layout()
    plt.savefig(plot_path, dpi=160)
    plt.close()
    return [plot_path.name]


async def run_benchmark(args: argparse.Namespace) -> Path:
    scopes = build_scopes(tuple(args.vendors), tuple(args.models))
    total_requests = len(scopes) * args.requests_per_scope
    started_at = time.monotonic()

    policy = ScopePolicy(
        initial_request_rate=args.initial_request_rate,
        max_request_rate=args.max_request_rate,
        min_request_rate=0.05,
        initial_token_rate=20_000.0,
        max_token_rate=200_000.0,
        request_additive_increase=args.request_additive_increase,
        token_additive_increase=500.0,
        multiplicative_backoff=0.5,
        startup_multiplier=args.startup_multiplier,
        startup_successes=args.startup_successes,
    )
    hooks = HookStats()
    limiter = AdaptiveRateSemaphore(
        store=InMemoryStateStore(),
        fail_open_on_error=False,
        default_policy=policy,
        on_wait=hooks.on_wait,
        on_stall=hooks.on_stall,
        on_high_load=hooks.on_high_load,
        stall_threshold_seconds=args.stall_threshold_seconds,
        high_load_wait_seconds=args.high_load_wait_seconds,
    )
    tracker = BenchmarkTracker(scopes)
    scope_limit_overrides = build_scope_limit_overrides(
        vendors=tuple(args.vendors),
        model_suffix_limits=parse_model_limit_per_window(args.model_limit_per_window),
    )
    provider_limit: ProviderRateLimit | None
    if args.vendor_api_limit_per_window > 0 or scope_limit_overrides:
        provider_limit = FakeHierarchicalProviderRateLimit(
            vendor_limit_per_window=args.vendor_api_limit_per_window,
            window_seconds=args.api_window_seconds,
            scope_limit_overrides=scope_limit_overrides,
        )
    elif args.api_limit_per_window > 0:
        provider_limit = FakeProviderRateLimit(
            limit_per_window=args.api_limit_per_window,
            window_seconds=args.api_window_seconds,
        )
    else:
        provider_limit = None

    result_dir = (
        Path("benchmark_results")
        / (
            "synthetic_adaptive_growth"
            + (
                benchmark_name_suffix(args)
                )
            + f"_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
        )
    )
    result_dir.mkdir(parents=True, exist_ok=True)

    sampler_task = asyncio.create_task(
        sample_timeline(
            limiter=limiter,
            tracker=tracker,
            scopes=scopes,
            provider_limit=provider_limit,
            total_requests=total_requests,
            sample_interval=args.sample_interval_seconds,
            started_at=started_at,
        )
    )

    tasks: list[asyncio.Task[None]] = []
    request_id = 0
    for vendor, model in scopes:
        for _ in range(args.requests_per_scope):
            request_id += 1
            tasks.append(
                asyncio.create_task(
                    synthetic_request(
                        request_id=request_id,
                        vendor=vendor,
                        model=model,
                        sleep_seconds=args.sleep_seconds,
                        estimated_tokens=args.estimated_tokens,
                        actual_tokens=args.actual_tokens,
                        limiter=limiter,
                        tracker=tracker,
                        provider_limit=provider_limit,
                        provider_feedback_mode=args.provider_feedback_mode,
                        started_at=started_at,
                    )
                )
            )

    try:
        await asyncio.gather(*tasks)
        global_rows, scope_timeline_rows = await sampler_task
        records = await tracker.records()
        snapshot, scope_counters = await tracker.snapshot()
        hook_snapshot = await hooks.snapshot()

        final_states = {
            scope: await limiter.inspect_state(vendor=scope[0], model=scope[1])
            for scope in scopes
        }
    finally:
        await limiter.aclose()

    request_rows = [asdict(record) for record in records]
    write_csv(result_dir / "request_records.csv", request_rows)
    write_csv(result_dir / "timeline_global.csv", global_rows)
    write_csv(result_dir / "timeline_scopes.csv", scope_timeline_rows)

    by_scope: dict[tuple[str, str], list[RequestRecord]] = {scope: [] for scope in scopes}
    for record in records:
        by_scope[(record.vendor, record.model)].append(record)

    scope_summary_rows = [
        summarize_scope(
            scope=scope,
            records=sorted(by_scope[scope], key=lambda record: record.request_id),
            counter=scope_counters[scope],
            final_state=final_states[scope],
            hooks=hook_snapshot,
        )
        for scope in scopes
    ]
    write_csv(result_dir / "scope_summary.csv", scope_summary_rows)

    waits = sorted(record.wait_s for record in records)
    totals = sorted(record.total_s for record in records)
    attempts = sorted(record.attempts for record in records)
    wall_seconds = max((record.completed_s for record in records), default=0.0)
    summary = {
        "total_requests": total_requests,
        "completed_requests": snapshot.completed,
        "wall_seconds": wall_seconds,
        "peak_active_runs": max((row["active"] for row in global_rows), default=0),
        "peak_waiting_runs": max((row["waiting"] for row in global_rows), default=0),
        "total_rate_limited_attempts": snapshot.rate_limited_attempts,
        "avg_attempts_per_request": statistics.fmean(attempts) if attempts else 0.0,
        "max_attempts_per_request": max(attempts, default=0),
        "avg_wait_seconds": statistics.fmean(waits) if waits else 0.0,
        "p50_wait_seconds": _percentile(waits, 0.50),
        "p95_wait_seconds": _percentile(waits, 0.95),
        "p99_wait_seconds": _percentile(waits, 0.99),
        "max_wait_seconds": max(waits, default=0.0),
        "avg_total_seconds": statistics.fmean(totals) if totals else 0.0,
        "sample_count": len(global_rows),
    }

    config = {
        "vendors": list(args.vendors),
        "models_per_vendor": list(args.models),
        "requests_per_scope": args.requests_per_scope,
        "total_requests": total_requests,
        "sleep_seconds": args.sleep_seconds,
        "estimated_tokens": args.estimated_tokens,
        "actual_tokens": args.actual_tokens,
        "sample_interval_seconds": args.sample_interval_seconds,
        "initial_request_rate": args.initial_request_rate,
        "max_request_rate": args.max_request_rate,
        "request_additive_increase": args.request_additive_increase,
        "startup_multiplier": args.startup_multiplier,
        "startup_successes": args.startup_successes,
        "api_limit_per_window": args.api_limit_per_window,
        "vendor_api_limit_per_window": args.vendor_api_limit_per_window,
        "model_limit_per_window": list(args.model_limit_per_window),
        "api_window_seconds": args.api_window_seconds,
        "provider_feedback_mode": args.provider_feedback_mode,
    }

    (result_dir / "summary.json").write_text(
        json.dumps({"config": config, "summary": summary}, indent=2),
        encoding="utf-8",
    )

    plots = plot_global(global_rows, result_dir)
    plots.extend(plot_scope_summary(scope_summary_rows, result_dir))
    write_markdown_summary(
        path=result_dir / "SUMMARY.md",
        config=config,
        summary=summary,
        scope_rows=scope_summary_rows,
        plots=plots,
    )

    print(json.dumps({"result_dir": str(result_dir), "summary": summary}, indent=2))
    return result_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vendors", nargs="+", default=list(DEFAULT_VENDORS))
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--requests-per-scope", type=int, default=40)
    parser.add_argument("--sleep-seconds", type=float, default=10.0)
    parser.add_argument("--estimated-tokens", type=int, default=120)
    parser.add_argument("--actual-tokens", type=int, default=120)
    parser.add_argument("--sample-interval-seconds", type=float, default=1.0)
    parser.add_argument("--initial-request-rate", type=float, default=0.5)
    parser.add_argument("--max-request-rate", type=float, default=8.0)
    parser.add_argument("--request-additive-increase", type=float, default=0.35)
    parser.add_argument("--startup-multiplier", type=float, default=1.35)
    parser.add_argument("--startup-successes", type=int, default=12)
    parser.add_argument("--stall-threshold-seconds", type=float, default=15.0)
    parser.add_argument("--high-load-wait-seconds", type=float, default=5.0)
    parser.add_argument("--api-limit-per-window", type=int, default=0)
    parser.add_argument("--vendor-api-limit-per-window", type=int, default=0)
    parser.add_argument(
        "--model-limit-per-window",
        nargs="*",
        default=[],
        help="Per logical model suffix override in the form model=limit, for example reasoning=20",
    )
    parser.add_argument("--api-window-seconds", type=float, default=60.0)
    parser.add_argument(
        "--provider-feedback-mode",
        choices=("retry-after", "status-only"),
        default="retry-after",
    )
    return parser.parse_args()


def main() -> None:
    asyncio.run(run_benchmark(parse_args()))


if __name__ == "__main__":
    main()
