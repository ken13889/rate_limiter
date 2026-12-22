from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import os
import statistics
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from essential_rate_limiter import (  # noqa: E402
    CompletionFeedback,
    CompletionStatus,
    DistributedRateLimiter,
    ModelLimits,
    ModelQueueMonitorRequest,
    collect_model_queue_stats,
)


DEFAULT_PROMPT = "write a long poem"
DEFAULT_REQUEST_COUNT = 50
DEFAULT_MAX_OUTPUT_TOKENS = 10_000
DEFAULT_REQUEST_TIMEOUT_SECONDS = 600.0
DEFAULT_SAMPLE_INTERVAL_SECONDS = 1.0
DEFAULT_BUSY_THRESHOLD_SECONDS = 3_600.0
DEFAULT_OPENAI_RPM = 500.0
DEFAULT_OPENAI_TPM = 200_000.0
DEFAULT_REQUEST_OVERHEAD_TOKENS = 128
DEFAULT_PROMPT_ESTIMATE_MULTIPLIER = 1.15
DEFAULT_OUTPUT_ROOT = ROOT / "cookbook" / "artifacts" / "live_poem_burst"
OPENAI_BASE_URL = "https://api.openai.com/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_REFERER = "https://github.com/ken13889/rate_limiter"
OPENROUTER_TITLE = "essential-rate-limiter cookbook burst probe"


@dataclass(frozen=True, slots=True)
class ScenarioConfig:
    provider: str
    api_key: str
    model: str
    redis_url: str
    prompt: str
    request_count: int
    max_output_tokens: int
    estimated_tokens: int
    busy_threshold_seconds: float
    request_timeout_seconds: float
    sample_interval_seconds: float
    artifact_dir: Path
    model_limits: ModelLimits
    openrouter_referer: str | None = None
    openrouter_title: str | None = None


@dataclass(slots=True)
class ProgressCounters:
    submitted: int = 0
    acquired: int = 0
    acquire_failed: int = 0
    provider_started: int = 0
    provider_succeeded: int = 0
    provider_failed: int = 0
    provider_rate_limited: int = 0
    cleanup_succeeded: int = 0
    cleanup_failed: int = 0
    completed: int = 0
    failed: int = 0
    provider_inflight_calls: int = 0
    peak_provider_inflight_calls: int = 0


@dataclass(frozen=True, slots=True)
class SnapshotSample:
    sample_index: int
    elapsed_seconds: float
    queue_length: int
    running_count: int
    priority_depth: int
    standard_depth: int
    eta_seconds: float
    queue_position: int | None
    submitted_jobs: int
    acquired_jobs: int
    completed_jobs: int
    failed_jobs: int
    provider_inflight_calls: int
    next_request_free_in_seconds: float
    next_token_free_in_seconds: float
    next_day_free_in_seconds: float


@dataclass(frozen=True, slots=True)
class EventRecord:
    event_index: int
    elapsed_seconds: float
    agent_index: int
    job_id: str
    stage: str
    waited_seconds: float | None
    provider_status_code: int | None
    provider_error_code: str | None
    provider_error_message: str | None
    queue_length: int | None
    running_count: int | None
    provider_inflight_calls: int | None
    message: str | None


@dataclass(frozen=True, slots=True)
class AgentResult:
    agent_index: int
    job_id: str
    ok: bool
    waited_seconds: float | None
    wall_clock_seconds: float
    provider_runtime_seconds: float | None
    provider_status_code: int | None
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    cost: float | None
    response_id: str | None
    response_model: str | None
    finish_reason: str | None
    raw_response_file: str | None
    output_file: str | None
    error_type: str | None
    error_code: str | None
    error_message: str | None


@dataclass(frozen=True, slots=True)
class ScenarioSummary:
    provider: str
    model: str
    namespace: str
    elapsed_seconds: float
    successful_agents: int
    failed_agents: int
    provider_rate_limited: int
    average_waited_seconds: float | None
    p95_waited_seconds: float | None
    average_provider_runtime_seconds: float | None
    p95_provider_runtime_seconds: float | None
    average_total_tokens: float | None
    p95_total_tokens: float | None
    peak_queue_length: int
    peak_running_count: int
    peak_provider_inflight_calls: int
    status_code_counts: dict[str, int]
    error_type_counts: dict[str, int]
    artifact_dir: str
    report_html: str


def _read_dotenv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[7:].strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        values[key] = value
    return values


def _env_text(dotenv: dict[str, str], *names: str, default: str | None = None) -> str | None:
    for name in names:
        value = dotenv.get(name)
        if value is not None and value.strip():
            return value.strip()
    for name in names:
        value = os.getenv(name)
        if value is not None and value.strip():
            return value.strip()
    return default


def _strip_provider_prefix(model_name: str) -> str:
    prefix, separator, remainder = model_name.partition(":")
    if separator and prefix:
        return remainder
    return model_name


def _estimate_prompt_tokens(prompt: str) -> int:
    return max(1, math.ceil(len(prompt) / 4))


def _estimate_total_tokens(prompt: str, max_output_tokens: int) -> int:
    prompt_tokens = _estimate_prompt_tokens(prompt)
    return (
        math.ceil(prompt_tokens * DEFAULT_PROMPT_ESTIMATE_MULTIPLIER)
        + max_output_tokens
        + DEFAULT_REQUEST_OVERHEAD_TOKENS
    )


def _average(values: list[float]) -> float | None:
    if not values:
        return None
    return float(statistics.fmean(values))


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(len(ordered) * fraction) - 1))
    return float(ordered[index])


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def _html_escape(value: Any) -> str:
    text = "" if value is None else str(value)
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _format_number(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "-"
    return f"{value:.{digits}f}"


def _openai_headers(api_key: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }


def _openrouter_headers(config: ScenarioConfig) -> dict[str, str]:
    headers = {
        "Authorization": f"Bearer {config.api_key}",
        "Content-Type": "application/json",
    }
    if config.openrouter_referer is not None:
        headers["HTTP-Referer"] = config.openrouter_referer
    if config.openrouter_title is not None:
        headers["X-OpenRouter-Title"] = config.openrouter_title
    return headers


def _safe_json(response: httpx.Response) -> dict[str, Any]:
    try:
        payload = response.json()
    except Exception:
        return {"raw_text": response.text}
    return payload if isinstance(payload, dict) else {"raw_json": payload}


def _openai_response_text(payload: dict[str, Any]) -> str:
    output_text = payload.get("output_text")
    if isinstance(output_text, str) and output_text:
        return output_text

    fragments: list[str] = []
    output = payload.get("output")
    if not isinstance(output, list):
        return ""
    for item in output:
        if not isinstance(item, dict):
            continue
        content = item.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") not in {"output_text", "text"}:
                continue
            text = part.get("text")
            if isinstance(text, str):
                fragments.append(text)
    return "".join(fragments)


def _openai_usage(payload: dict[str, Any]) -> tuple[int | None, int | None, int | None, float | None]:
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return None, None, None, None
    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")
    total_tokens = usage.get("total_tokens")
    resolved_input = input_tokens if isinstance(input_tokens, int) else None
    resolved_output = output_tokens if isinstance(output_tokens, int) else None
    resolved_total = total_tokens if isinstance(total_tokens, int) else None
    if resolved_total is None and resolved_input is not None and resolved_output is not None:
        resolved_total = resolved_input + resolved_output
    return resolved_input, resolved_output, resolved_total, None


def _openrouter_response_text(payload: dict[str, Any]) -> str:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first_choice = choices[0]
    if not isinstance(first_choice, dict):
        return ""
    message = first_choice.get("message")
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    fragments: list[str] = []
    for item in content:
        if not isinstance(item, dict):
            continue
        text = item.get("text")
        if isinstance(text, str):
            fragments.append(text)
    return "".join(fragments)


def _openrouter_usage(
    payload: dict[str, Any],
) -> tuple[int | None, int | None, int | None, float | None]:
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return None, None, None, None
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    total_tokens = usage.get("total_tokens")
    cost = usage.get("cost")
    resolved_prompt = prompt_tokens if isinstance(prompt_tokens, int) else None
    resolved_completion = completion_tokens if isinstance(completion_tokens, int) else None
    resolved_total = total_tokens if isinstance(total_tokens, int) else None
    if resolved_total is None and resolved_prompt is not None and resolved_completion is not None:
        resolved_total = resolved_prompt + resolved_completion
    resolved_cost = float(cost) if isinstance(cost, (int, float)) else None
    return resolved_prompt, resolved_completion, resolved_total, resolved_cost


def _provider_error_details(
    payload: dict[str, Any],
) -> tuple[str | None, str | None, str | None]:
    error = payload.get("error")
    if isinstance(error, dict):
        code = error.get("code")
        message = error.get("message")
        details = error.get("metadata")
        provider_name = None
        if isinstance(details, dict) and isinstance(details.get("provider_name"), str):
            provider_name = details.get("provider_name")
        return (
            None if code is None else str(code),
            message if isinstance(message, str) else None,
            provider_name,
        )

    message = payload.get("message")
    raw_text = payload.get("raw_text")
    fallback = message if isinstance(message, str) else raw_text if isinstance(raw_text, str) else None
    return None, fallback, None


async def _delete_namespace(client: Any, namespace: str) -> None:
    cursor = 0
    while True:
        cursor, keys = await client.scan(cursor=cursor, match=f"{namespace}:*", count=100)
        if keys:
            await client.delete(*keys)
        if cursor == 0:
            return


async def _record_event(
    events: list[EventRecord],
    *,
    started_at: float,
    agent_index: int,
    job_id: str,
    stage: str,
    waited_seconds: float | None = None,
    provider_status_code: int | None = None,
    provider_error_code: str | None = None,
    provider_error_message: str | None = None,
    queue_length: int | None = None,
    running_count: int | None = None,
    provider_inflight_calls: int | None = None,
    message: str | None = None,
) -> None:
    events.append(
        EventRecord(
            event_index=len(events) + 1,
            elapsed_seconds=time.perf_counter() - started_at,
            agent_index=agent_index,
            job_id=job_id,
            stage=stage,
            waited_seconds=waited_seconds,
            provider_status_code=provider_status_code,
            provider_error_code=provider_error_code,
            provider_error_message=provider_error_message,
            queue_length=queue_length,
            running_count=running_count,
            provider_inflight_calls=provider_inflight_calls,
            message=message,
        )
    )


async def _sample_stats(
    limiter: DistributedRateLimiter,
    *,
    config: ScenarioConfig,
    counters: ProgressCounters,
    samples: list[SnapshotSample],
    started_at: float,
    stop_event: asyncio.Event,
) -> None:
    request = ModelQueueMonitorRequest(
        model=config.model,
        limits=config.model_limits,
        estimated_tokens=config.estimated_tokens,
    )
    sample_index = 0
    while True:
        stats = (await collect_model_queue_stats(limiter, [request]))[config.model]
        sample_index += 1
        samples.append(
            SnapshotSample(
                sample_index=sample_index,
                elapsed_seconds=time.perf_counter() - started_at,
                queue_length=stats.queue_length,
                running_count=stats.running_count,
                priority_depth=stats.priority_depth,
                standard_depth=stats.standard_depth,
                eta_seconds=stats.eta_seconds,
                queue_position=stats.queue_position,
                submitted_jobs=counters.submitted,
                acquired_jobs=counters.acquired,
                completed_jobs=counters.completed,
                failed_jobs=counters.failed,
                provider_inflight_calls=counters.provider_inflight_calls,
                next_request_free_in_seconds=stats.next_request_free_in_seconds,
                next_token_free_in_seconds=stats.next_token_free_in_seconds,
                next_day_free_in_seconds=stats.next_day_free_in_seconds,
            )
        )
        if stop_event.is_set() and stats.queue_length == 0 and stats.running_count == 0:
            return
        await asyncio.sleep(config.sample_interval_seconds)


async def _provider_call(
    client: httpx.AsyncClient,
    *,
    config: ScenarioConfig,
    job_id: str,
) -> tuple[int, dict[str, Any], str, int | None, int | None, int | None, float | None, str | None, str | None, str | None]:
    if config.provider == "openai":
        response = await client.post(
            "/responses",
            headers=_openai_headers(config.api_key),
            json={
                "model": config.model,
                "input": config.prompt,
                "max_output_tokens": config.max_output_tokens,
            },
        )
        payload = _safe_json(response)
        input_tokens, output_tokens, total_tokens, cost = _openai_usage(payload)
        response_text = _openai_response_text(payload)
        response_id = payload.get("id") if isinstance(payload.get("id"), str) else None
        response_model = payload.get("model") if isinstance(payload.get("model"), str) else None
        finish_reason = None
        return (
            response.status_code,
            payload,
            response_text,
            input_tokens,
            output_tokens,
            total_tokens,
            cost,
            response_id,
            response_model,
            finish_reason,
        )

    response = await client.post(
        "/chat/completions",
        headers=_openrouter_headers(config),
        json={
            "model": config.model,
            "messages": [{"role": "user", "content": config.prompt}],
            "max_tokens": config.max_output_tokens,
        },
    )
    payload = _safe_json(response)
    input_tokens, output_tokens, total_tokens, cost = _openrouter_usage(payload)
    response_text = _openrouter_response_text(payload)
    response_id = payload.get("id") if isinstance(payload.get("id"), str) else None
    response_model = payload.get("model") if isinstance(payload.get("model"), str) else None
    choices = payload.get("choices")
    finish_reason = None
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        raw_finish = choices[0].get("finish_reason")
        if isinstance(raw_finish, str):
            finish_reason = raw_finish
    return (
        response.status_code,
        payload,
        response_text,
        input_tokens,
        output_tokens,
        total_tokens,
        cost,
        response_id,
        response_model,
        finish_reason,
    )


async def _run_agent(
    *,
    agent_index: int,
    client: httpx.AsyncClient,
    limiter: DistributedRateLimiter,
    observer_limiter: DistributedRateLimiter,
    config: ScenarioConfig,
    counters: ProgressCounters,
    events: list[EventRecord],
    started_at: float,
    start_event: asyncio.Event,
    raw_responses_dir: Path,
    responses_dir: Path,
) -> AgentResult:
    job_id = f"{config.provider}-burst-{agent_index:03d}"
    await start_event.wait()

    submitted_at = time.perf_counter()
    admitted_at: float | None = None
    provider_finished_at: float | None = None
    provider_status_code: int | None = None
    response_id: str | None = None
    response_model: str | None = None
    finish_reason: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    cost: float | None = None
    raw_response_file: str | None = None
    output_file: str | None = None
    error_type: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    cleanup_error: Exception | None = None
    lease = None
    provider_started = False

    counters.submitted += 1
    await _record_event(
        events,
        started_at=started_at,
        agent_index=agent_index,
        job_id=job_id,
        stage="submitted",
    )

    try:
        lease = await limiter.acquire(
            model=config.model,
            limits=config.model_limits,
            estimated_tokens=config.estimated_tokens,
            busy_threshold_seconds=config.busy_threshold_seconds,
            job_id=job_id,
        )
        admitted_at = time.perf_counter()
        counters.acquired += 1
        admitted_snapshot = await observer_limiter.snapshot(model=config.model)
        await _record_event(
            events,
            started_at=started_at,
            agent_index=agent_index,
            job_id=job_id,
            stage="acquire_succeeded",
            waited_seconds=lease.waited_seconds,
            queue_length=admitted_snapshot.priority_depth + admitted_snapshot.standard_depth,
            running_count=admitted_snapshot.running_count,
            provider_inflight_calls=counters.provider_inflight_calls,
        )

        provider_started = True
        counters.provider_started += 1
        counters.provider_inflight_calls += 1
        counters.peak_provider_inflight_calls = max(
            counters.peak_provider_inflight_calls,
            counters.provider_inflight_calls,
        )

        await _record_event(
            events,
            started_at=started_at,
            agent_index=agent_index,
            job_id=job_id,
            stage="provider_started",
            waited_seconds=lease.waited_seconds,
            queue_length=admitted_snapshot.priority_depth + admitted_snapshot.standard_depth,
            running_count=admitted_snapshot.running_count,
            provider_inflight_calls=counters.provider_inflight_calls,
        )

        (
            provider_status_code,
            payload,
            response_text,
            input_tokens,
            output_tokens,
            total_tokens,
            cost,
            response_id,
            response_model,
            finish_reason,
        ) = await _provider_call(client, config=config, job_id=job_id)
        provider_finished_at = time.perf_counter()

        raw_path = raw_responses_dir / f"{job_id}.json"
        raw_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        raw_response_file = str(raw_path)

        if provider_status_code < 400:
            counters.provider_succeeded += 1
            output_path = responses_dir / f"{job_id}.md"
            output_path.write_text(response_text, encoding="utf-8")
            output_file = str(output_path)
        else:
            counters.provider_failed += 1
            if provider_status_code == 429:
                counters.provider_rate_limited += 1
            error_type = f"HTTPStatusError:{provider_status_code}"
            error_code, error_message, _ = _provider_error_details(payload)

        provider_snapshot = await observer_limiter.snapshot(model=config.model)
        await _record_event(
            events,
            started_at=started_at,
            agent_index=agent_index,
            job_id=job_id,
            stage="provider_finished",
            waited_seconds=lease.waited_seconds,
            provider_status_code=provider_status_code,
            provider_error_code=error_code,
            provider_error_message=error_message,
            queue_length=provider_snapshot.priority_depth + provider_snapshot.standard_depth,
            running_count=provider_snapshot.running_count,
            provider_inflight_calls=counters.provider_inflight_calls,
        )
    except Exception as exc:
        if admitted_at is None:
            counters.acquire_failed += 1
            error_type = type(exc).__name__
            error_message = str(exc) or error_type
            await _record_event(
                events,
                started_at=started_at,
                agent_index=agent_index,
                job_id=job_id,
                stage="acquire_failed",
                message=error_message,
            )
        else:
            counters.provider_failed += 1
            provider_finished_at = time.perf_counter()
            error_type = type(exc).__name__
            error_message = str(exc) or error_type
            provider_snapshot = await observer_limiter.snapshot(model=config.model)
            await _record_event(
                events,
                started_at=started_at,
                agent_index=agent_index,
                job_id=job_id,
                stage="provider_exception",
                waited_seconds=lease.waited_seconds,
                provider_error_message=error_message,
                queue_length=provider_snapshot.priority_depth + provider_snapshot.standard_depth,
                running_count=provider_snapshot.running_count,
                provider_inflight_calls=counters.provider_inflight_calls,
            )
    finally:
        if provider_started:
            counters.provider_inflight_calls -= 1

        if lease is not None:
            provider_elapsed_seconds = None
            if admitted_at is not None and provider_finished_at is not None:
                provider_elapsed_seconds = max(0.0, provider_finished_at - admitted_at)

            feedback = CompletionFeedback(
                status=(
                    CompletionStatus.SUCCESS
                    if provider_status_code is not None and provider_status_code < 400
                    else CompletionStatus.RATE_LIMITED
                    if provider_status_code == 429
                    else CompletionStatus.ERROR
                ),
                output_tokens=output_tokens,
                total_tokens=total_tokens,
                elapsed_seconds=provider_elapsed_seconds,
            )
            try:
                await lease.complete(feedback)
                counters.cleanup_succeeded += 1
            except Exception as exc:
                cleanup_error = exc
                counters.cleanup_failed += 1

    wall_clock_seconds = time.perf_counter() - submitted_at
    provider_runtime_seconds = None
    if admitted_at is not None and provider_finished_at is not None:
        provider_runtime_seconds = provider_finished_at - admitted_at

    if cleanup_error is not None:
        cleanup_text = f"cleanup_error={type(cleanup_error).__name__}: {cleanup_error}"
        if error_message is None:
            error_type = type(cleanup_error).__name__
            error_message = cleanup_text
        else:
            error_message = f"{error_message}; {cleanup_text}"

    ok = (
        admitted_at is not None
        and provider_status_code is not None
        and provider_status_code < 400
        and cleanup_error is None
        and error_type is None
    )
    if ok:
        counters.completed += 1
    else:
        counters.failed += 1

    await _record_event(
        events,
        started_at=started_at,
        agent_index=agent_index,
        job_id=job_id,
        stage="finished",
        waited_seconds=None if lease is None else lease.waited_seconds,
        provider_status_code=provider_status_code,
        provider_error_code=error_code,
        provider_error_message=error_message,
        provider_inflight_calls=counters.provider_inflight_calls,
        message="success" if ok else error_message,
    )

    return AgentResult(
        agent_index=agent_index,
        job_id=job_id,
        ok=ok,
        waited_seconds=None if lease is None else lease.waited_seconds,
        wall_clock_seconds=wall_clock_seconds,
        provider_runtime_seconds=provider_runtime_seconds,
        provider_status_code=provider_status_code,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        cost=cost,
        response_id=response_id,
        response_model=response_model,
        finish_reason=finish_reason,
        raw_response_file=raw_response_file,
        output_file=output_file,
        error_type=error_type,
        error_code=error_code,
        error_message=error_message,
    )


def _svg_polyline(samples: list[SnapshotSample], extractor: Any) -> list[tuple[float, float]]:
    return [(sample.elapsed_seconds, float(extractor(sample))) for sample in samples]


def _render_svg_chart(
    *,
    title: str,
    y_label: str,
    series: list[tuple[str, str, list[tuple[float, float]]]],
    width: int = 960,
    height: int = 320,
) -> str:
    margin_left = 70
    margin_right = 24
    margin_top = 36
    margin_bottom = 42
    plot_width = width - margin_left - margin_right
    plot_height = height - margin_top - margin_bottom
    all_points = [point for _, _, points in series for point in points]
    if not all_points:
        return "<svg></svg>"

    x_max = max(point[0] for point in all_points)
    y_max = max(point[1] for point in all_points)
    x_max = max(1.0, x_max)
    y_max = max(1.0, y_max)

    def scale_x(value: float) -> float:
        return margin_left + (value / x_max) * plot_width

    def scale_y(value: float) -> float:
        return margin_top + plot_height - (value / y_max) * plot_height

    grid_lines: list[str] = []
    for tick in range(6):
        ratio = tick / 5
        y = margin_top + plot_height - (ratio * plot_height)
        value = y_max * ratio
        grid_lines.append(
            f'<line x1="{margin_left}" y1="{y:.1f}" x2="{width - margin_right}" y2="{y:.1f}" stroke="#d8dde3" stroke-width="1" />'
        )
        grid_lines.append(
            f'<text x="{margin_left - 8}" y="{y + 4:.1f}" font-size="11" text-anchor="end" fill="#44515f">{value:.0f}</text>'
        )
    for tick in range(6):
        ratio = tick / 5
        x = margin_left + (ratio * plot_width)
        value = x_max * ratio
        grid_lines.append(
            f'<line x1="{x:.1f}" y1="{margin_top}" x2="{x:.1f}" y2="{margin_top + plot_height}" stroke="#eef2f6" stroke-width="1" />'
        )
        grid_lines.append(
            f'<text x="{x:.1f}" y="{height - 14}" font-size="11" text-anchor="middle" fill="#44515f">{value:.0f}s</text>'
        )

    polylines: list[str] = []
    legend_items: list[str] = []
    legend_x = margin_left
    for index, (name, color, points) in enumerate(series):
        svg_points = " ".join(
            f"{scale_x(x_value):.1f},{scale_y(y_value):.1f}" for x_value, y_value in points
        )
        polylines.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2.4" points="{svg_points}" />'
        )
        item_x = legend_x + (index * 180)
        legend_items.append(
            f'<line x1="{item_x}" y1="18" x2="{item_x + 24}" y2="18" stroke="{color}" stroke-width="3" />'
            f'<text x="{item_x + 30}" y="22" font-size="12" fill="#22303d">{_html_escape(name)}</text>'
        )

    return (
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{_html_escape(title)}">'
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff" />'
        f'<text x="{margin_left}" y="20" font-size="16" font-weight="700" fill="#14202b">{_html_escape(title)}</text>'
        f'<text x="14" y="{margin_top + 10}" font-size="12" fill="#44515f">{_html_escape(y_label)}</text>'
        + "".join(grid_lines)
        + f'<rect x="{margin_left}" y="{margin_top}" width="{plot_width}" height="{plot_height}" fill="none" stroke="#9fb0c0" stroke-width="1" />'
        + "".join(polylines)
        + "".join(legend_items)
        + "</svg>"
    )


def _build_scenario_report_html(
    *,
    config: ScenarioConfig,
    summary: ScenarioSummary,
    samples: list[SnapshotSample],
    results: list[AgentResult],
    events: list[EventRecord],
) -> str:
    queue_chart = _render_svg_chart(
        title=f"{config.provider.title()} queue, running, and inflight",
        y_label="jobs",
        series=[
            ("queued", "#b35c00", _svg_polyline(samples, lambda sample: sample.queue_length)),
            ("running", "#005f99", _svg_polyline(samples, lambda sample: sample.running_count)),
            (
                "provider inflight",
                "#0a7a39",
                _svg_polyline(samples, lambda sample: sample.provider_inflight_calls),
            ),
        ],
    )
    completion_chart = _render_svg_chart(
        title=f"{config.provider.title()} cumulative completions and failures",
        y_label="jobs",
        series=[
            (
                "completed",
                "#1f7a8c",
                _svg_polyline(samples, lambda sample: sample.completed_jobs),
            ),
            ("failed", "#bb1e10", _svg_polyline(samples, lambda sample: sample.failed_jobs)),
            ("eta seconds", "#7a3db8", _svg_polyline(samples, lambda sample: sample.eta_seconds)),
        ],
    )

    top_failures = [result for result in results if not result.ok][:10]
    failure_rows = "".join(
        "<tr>"
        f"<td>{result.agent_index}</td>"
        f"<td>{_html_escape(result.job_id)}</td>"
        f"<td>{_html_escape(result.error_type)}</td>"
        f"<td>{_html_escape(result.error_code)}</td>"
        f"<td>{_html_escape(result.error_message)}</td>"
        "</tr>"
        for result in top_failures
    )
    if not failure_rows:
        failure_rows = '<tr><td colspan="5">No failed jobs</td></tr>'

    recent_events = "".join(
        "<tr>"
        f"<td>{event.event_index}</td>"
        f"<td>{event.elapsed_seconds:.2f}</td>"
        f"<td>{_html_escape(event.job_id)}</td>"
        f"<td>{_html_escape(event.stage)}</td>"
        f"<td>{_html_escape(event.message)}</td>"
        "</tr>"
        for event in events[-20:]
    )

    return f"""
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>{_html_escape(config.provider.title())} burst report</title>
  <style>
    body {{ font-family: "Segoe UI", Tahoma, sans-serif; margin: 24px; color: #1c2733; background: #f6f8fb; }}
    h1, h2 {{ margin: 0 0 12px; }}
    .panel {{ background: #ffffff; border: 1px solid #d8dde3; border-radius: 12px; padding: 18px; margin-bottom: 18px; box-shadow: 0 6px 18px rgba(20, 32, 43, 0.06); }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; }}
    .metric {{ background: #f8fafc; border: 1px solid #e4e9ef; border-radius: 10px; padding: 12px; }}
    .metric .label {{ font-size: 12px; color: #566575; text-transform: uppercase; letter-spacing: 0.04em; }}
    .metric .value {{ font-size: 22px; font-weight: 700; margin-top: 4px; }}
    table {{ width: 100%; border-collapse: collapse; }}
    th, td {{ border-bottom: 1px solid #e4e9ef; text-align: left; padding: 8px 10px; vertical-align: top; }}
    th {{ background: #f8fafc; }}
    code {{ font-family: Consolas, monospace; font-size: 12px; }}
  </style>
</head>
<body>
  <div class="panel">
    <h1>{_html_escape(config.provider.title())} Live Burst Report</h1>
    <p>Model <code>{_html_escape(config.model)}</code>, {config.request_count} requests, max output {config.max_output_tokens} tokens, estimated request cost {config.estimated_tokens} tokens.</p>
    <div class="grid">
      <div class="metric"><div class="label">Success Rate</div><div class="value">{_format_number((summary.successful_agents / config.request_count) * 100.0 if config.request_count else None)}%</div></div>
      <div class="metric"><div class="label">Failed Jobs</div><div class="value">{summary.failed_agents}</div></div>
      <div class="metric"><div class="label">Rate Limited</div><div class="value">{summary.provider_rate_limited}</div></div>
      <div class="metric"><div class="label">Peak Queue</div><div class="value">{summary.peak_queue_length}</div></div>
      <div class="metric"><div class="label">Peak Running</div><div class="value">{summary.peak_running_count}</div></div>
      <div class="metric"><div class="label">Peak Provider Inflight</div><div class="value">{summary.peak_provider_inflight_calls}</div></div>
      <div class="metric"><div class="label">Avg Wait</div><div class="value">{_format_number(summary.average_waited_seconds)}s</div></div>
      <div class="metric"><div class="label">P95 Wait</div><div class="value">{_format_number(summary.p95_waited_seconds)}s</div></div>
      <div class="metric"><div class="label">Avg Runtime</div><div class="value">{_format_number(summary.average_provider_runtime_seconds)}s</div></div>
      <div class="metric"><div class="label">P95 Runtime</div><div class="value">{_format_number(summary.p95_provider_runtime_seconds)}s</div></div>
      <div class="metric"><div class="label">Avg Total Tokens</div><div class="value">{_format_number(summary.average_total_tokens, 0)}</div></div>
      <div class="metric"><div class="label">Elapsed</div><div class="value">{_format_number(summary.elapsed_seconds)}s</div></div>
    </div>
  </div>
  <div class="panel">{queue_chart}</div>
  <div class="panel">{completion_chart}</div>
  <div class="panel">
    <h2>Failure Samples</h2>
    <table>
      <thead><tr><th>Agent</th><th>Job</th><th>Error Type</th><th>Error Code</th><th>Message</th></tr></thead>
      <tbody>{failure_rows}</tbody>
    </table>
  </div>
  <div class="panel">
    <h2>Recent Events</h2>
    <table>
      <thead><tr><th>#</th><th>Elapsed</th><th>Job</th><th>Stage</th><th>Message</th></tr></thead>
      <tbody>{recent_events}</tbody>
    </table>
  </div>
</body>
</html>
"""


async def _run_scenario(
    *,
    config: ScenarioConfig,
    redis_client: Any,
) -> ScenarioSummary:
    namespace = f"erl-cookbook-{config.provider}-{datetime.now(UTC).strftime('%Y%m%d%H%M%S')}"
    run_dir = config.artifact_dir
    raw_responses_dir = run_dir / "raw_responses"
    responses_dir = run_dir / "responses"
    raw_responses_dir.mkdir(parents=True, exist_ok=True)
    responses_dir.mkdir(parents=True, exist_ok=True)

    worker_limiter = DistributedRateLimiter.redis_from_url(config.redis_url, namespace=namespace)
    observer_limiter = DistributedRateLimiter.redis_from_url(config.redis_url, namespace=namespace)
    counters = ProgressCounters()
    samples: list[SnapshotSample] = []
    events: list[EventRecord] = []
    started_at = time.perf_counter()
    stop_event = asyncio.Event()
    start_event = asyncio.Event()
    sampler_task = asyncio.create_task(
        _sample_stats(
            observer_limiter,
            config=config,
            counters=counters,
            samples=samples,
            started_at=started_at,
            stop_event=stop_event,
        )
    )

    base_url = OPENAI_BASE_URL if config.provider == "openai" else OPENROUTER_BASE_URL
    limits = httpx.Limits(
        max_connections=config.request_count,
        max_keepalive_connections=config.request_count,
    )
    client = httpx.AsyncClient(
        base_url=base_url,
        timeout=config.request_timeout_seconds,
        limits=limits,
    )

    print(
        f"Starting {config.provider} probe: model={config.model}, requests={config.request_count}, "
        f"estimated_tokens={config.estimated_tokens}, output_dir={run_dir}"
    )

    try:
        tasks = [
            asyncio.create_task(
                _run_agent(
                    agent_index=index,
                    client=client,
                    limiter=worker_limiter,
                    observer_limiter=observer_limiter,
                    config=config,
                    counters=counters,
                    events=events,
                    started_at=started_at,
                    start_event=start_event,
                    raw_responses_dir=raw_responses_dir,
                    responses_dir=responses_dir,
                )
            )
            for index in range(1, config.request_count + 1)
        ]
        await asyncio.sleep(0)
        start_event.set()
        results = await asyncio.gather(*tasks)
        stop_event.set()
        await asyncio.wait_for(sampler_task, timeout=max(10.0, config.sample_interval_seconds * 8))
    finally:
        stop_event.set()
        if not sampler_task.done():
            sampler_task.cancel()
            try:
                await sampler_task
            except asyncio.CancelledError:
                pass
        await client.aclose()
        await worker_limiter.aclose()
        await observer_limiter.aclose()
        await _delete_namespace(redis_client, namespace)

    elapsed_seconds = time.perf_counter() - started_at
    sample_rows = [asdict(sample) for sample in samples]
    result_rows = [asdict(result) for result in results]
    event_rows = [asdict(event) for event in events]

    _write_csv(run_dir / "snapshot_samples.csv", sample_rows)
    _write_json(run_dir / "agent_results.json", result_rows)
    _write_jsonl(run_dir / "event_log.jsonl", event_rows)

    successful = [result for result in results if result.ok]
    waited_values = [result.waited_seconds for result in successful if result.waited_seconds is not None]
    runtime_values = [
        result.provider_runtime_seconds
        for result in successful
        if result.provider_runtime_seconds is not None
    ]
    total_token_values = [float(result.total_tokens) for result in successful if result.total_tokens is not None]
    peak_queue_length = max((sample.queue_length for sample in samples), default=0)
    peak_running_count = max((sample.running_count for sample in samples), default=0)
    peak_provider_inflight = max((sample.provider_inflight_calls for sample in samples), default=0)
    status_code_counts = Counter(
        str(result.provider_status_code)
        for result in results
        if result.provider_status_code is not None
    )
    error_type_counts = Counter(result.error_type for result in results if result.error_type is not None)

    summary = ScenarioSummary(
        provider=config.provider,
        model=config.model,
        namespace=namespace,
        elapsed_seconds=elapsed_seconds,
        successful_agents=len(successful),
        failed_agents=len(results) - len(successful),
        provider_rate_limited=counters.provider_rate_limited,
        average_waited_seconds=_average([float(value) for value in waited_values]),
        p95_waited_seconds=_percentile([float(value) for value in waited_values], 0.95),
        average_provider_runtime_seconds=_average([float(value) for value in runtime_values]),
        p95_provider_runtime_seconds=_percentile(
            [float(value) for value in runtime_values],
            0.95,
        ),
        average_total_tokens=_average(total_token_values),
        p95_total_tokens=_percentile(total_token_values, 0.95),
        peak_queue_length=peak_queue_length,
        peak_running_count=peak_running_count,
        peak_provider_inflight_calls=peak_provider_inflight,
        status_code_counts=dict(status_code_counts),
        error_type_counts=dict(error_type_counts),
        artifact_dir=str(run_dir),
        report_html=str(run_dir / "report.html"),
    )
    report_html = _build_scenario_report_html(
        config=config,
        summary=summary,
        samples=samples,
        results=results,
        events=events,
    )
    (run_dir / "report.html").write_text(report_html, encoding="utf-8")
    _write_json(run_dir / "summary.json", asdict(summary))

    print(
        json.dumps(
            {
                "provider": config.provider,
                "model": config.model,
                "successful_agents": summary.successful_agents,
                "failed_agents": summary.failed_agents,
                "provider_rate_limited": summary.provider_rate_limited,
                "peak_queue_length": summary.peak_queue_length,
                "peak_running_count": summary.peak_running_count,
                "report_html": summary.report_html,
            },
            indent=2,
        )
    )
    return summary


def _build_combined_report(run_root: Path, summaries: list[ScenarioSummary]) -> str:
    rows = "".join(
        "<tr>"
        f"<td>{_html_escape(summary.provider)}</td>"
        f"<td>{_html_escape(summary.model)}</td>"
        f"<td>{summary.successful_agents}</td>"
        f"<td>{summary.failed_agents}</td>"
        f"<td>{summary.provider_rate_limited}</td>"
        f"<td>{_format_number(summary.average_waited_seconds)}</td>"
        f"<td>{_format_number(summary.p95_waited_seconds)}</td>"
        f"<td>{summary.peak_queue_length}</td>"
        f"<td>{summary.peak_running_count}</td>"
        f'<td><a href="{Path(summary.provider) / Path(summary.report_html).name}">{_html_escape(Path(summary.report_html).name)}</a></td>'
        "</tr>"
        for summary in summaries
    )
    return f"""
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Live poem burst probe summary</title>
  <style>
    body {{ font-family: "Segoe UI", Tahoma, sans-serif; margin: 24px; color: #1c2733; background: #f6f8fb; }}
    .panel {{ background: #ffffff; border: 1px solid #d8dde3; border-radius: 12px; padding: 18px; box-shadow: 0 6px 18px rgba(20, 32, 43, 0.06); }}
    table {{ width: 100%; border-collapse: collapse; }}
    th, td {{ border-bottom: 1px solid #e4e9ef; text-align: left; padding: 8px 10px; }}
    th {{ background: #f8fafc; }}
  </style>
</head>
<body>
  <div class="panel">
    <h1>Live Poem Burst Probe Summary</h1>
    <p>Artifacts root: <code>{_html_escape(run_root)}</code></p>
    <table>
      <thead>
        <tr>
          <th>Provider</th>
          <th>Model</th>
          <th>Success</th>
          <th>Failed</th>
          <th>429s</th>
          <th>Avg Wait (s)</th>
          <th>P95 Wait (s)</th>
          <th>Peak Queue</th>
          <th>Peak Running</th>
          <th>Report</th>
        </tr>
      </thead>
      <tbody>{rows}</tbody>
    </table>
  </div>
</body>
</html>
"""


def _build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run live OpenAI and OpenRouter limiter burst probes with artifact reports.",
    )
    parser.add_argument(
        "--providers",
        nargs="+",
        choices=["openai", "openrouter"],
        default=["openai", "openrouter"],
        help="Providers to run sequentially.",
    )
    parser.add_argument("--request-count", type=int, default=DEFAULT_REQUEST_COUNT)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-output-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS)
    parser.add_argument(
        "--request-timeout-seconds",
        type=float,
        default=DEFAULT_REQUEST_TIMEOUT_SECONDS,
    )
    parser.add_argument(
        "--sample-interval-seconds",
        type=float,
        default=DEFAULT_SAMPLE_INTERVAL_SECONDS,
    )
    parser.add_argument(
        "--busy-threshold-seconds",
        type=float,
        default=DEFAULT_BUSY_THRESHOLD_SECONDS,
    )
    parser.add_argument(
        "--redis-url",
        default=None,
        help="Override Redis URL. Defaults to TEST_REDIS_URL or REDIS_URL or redis://localhost:6379/15.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory where run artifacts are written. Defaults to cookbook/artifacts/live_poem_burst/<timestamp>.",
    )
    return parser


def _build_scenarios(args: argparse.Namespace, dotenv: dict[str, str], run_root: Path) -> list[ScenarioConfig]:
    redis_url = args.redis_url or _env_text(
        dotenv,
        "TEST_REDIS_URL",
        "REDIS_URL",
        default="redis://localhost:6379/15",
    )
    if redis_url is None:
        raise ValueError("Redis URL could not be resolved.")

    estimated_tokens = _estimate_total_tokens(args.prompt, args.max_output_tokens)
    scenarios: list[ScenarioConfig] = []
    for provider in args.providers:
        if provider == "openai":
            api_key = _env_text(dotenv, "OPENAI_API_KEY")
            if api_key is None:
                raise ValueError("OPENAI_API_KEY was not found in the environment or .env")
            model_name = _env_text(
                dotenv,
                "OPENAI_DEFAULT_MODEL",
                "OPENAI_MODEL",
                default="gpt-5-nano",
            )
            if model_name is None:
                raise ValueError("OPENAI_DEFAULT_MODEL or OPENAI_MODEL must be configured")
            scenarios.append(
                ScenarioConfig(
                    provider="openai",
                    api_key=api_key,
                    model=_strip_provider_prefix(model_name),
                    redis_url=redis_url,
                    prompt=args.prompt,
                    request_count=args.request_count,
                    max_output_tokens=args.max_output_tokens,
                    estimated_tokens=estimated_tokens,
                    busy_threshold_seconds=args.busy_threshold_seconds,
                    request_timeout_seconds=args.request_timeout_seconds,
                    sample_interval_seconds=args.sample_interval_seconds,
                    artifact_dir=run_root / "openai",
                    model_limits=ModelLimits(rpm=DEFAULT_OPENAI_RPM, tpm=DEFAULT_OPENAI_TPM),
                )
            )
            continue

        api_key = _env_text(dotenv, "OPENROUTER_API_KEY")
        if api_key is None:
            raise ValueError("OPENROUTER_API_KEY was not found in the environment or .env")
        model_name = _env_text(dotenv, "OPENROUTER_MODEL")
        if model_name is None:
            raise ValueError("OPENROUTER_MODEL was not found in the environment or .env")
        scenarios.append(
            ScenarioConfig(
                provider="openrouter",
                api_key=api_key,
                model=model_name,
                redis_url=redis_url,
                prompt=args.prompt,
                request_count=args.request_count,
                max_output_tokens=args.max_output_tokens,
                estimated_tokens=estimated_tokens,
                busy_threshold_seconds=args.busy_threshold_seconds,
                request_timeout_seconds=args.request_timeout_seconds,
                sample_interval_seconds=args.sample_interval_seconds,
                artifact_dir=run_root / "openrouter",
                model_limits=ModelLimits(),
                openrouter_referer=OPENROUTER_REFERER,
                openrouter_title=OPENROUTER_TITLE,
            )
        )
    return scenarios


async def _main_async(args: argparse.Namespace) -> int:
    dotenv = _read_dotenv(ROOT / ".env")
    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    run_root = Path(args.output_dir) if args.output_dir else DEFAULT_OUTPUT_ROOT / timestamp
    run_root.mkdir(parents=True, exist_ok=True)

    scenarios = _build_scenarios(args, dotenv, run_root)
    if not scenarios:
        raise ValueError("No providers selected.")

    redis_asyncio = __import__("redis.asyncio", fromlist=["from_url"])
    redis_client = redis_asyncio.from_url(scenarios[0].redis_url, decode_responses=True)
    try:
        await redis_client.ping()
        summaries = [await _run_scenario(config=config, redis_client=redis_client) for config in scenarios]
    finally:
        await redis_client.aclose()

    combined_payload = {
        "run_root": str(run_root),
        "generated_at": datetime.now(UTC).isoformat(),
        "request_count_per_provider": args.request_count,
        "prompt": args.prompt,
        "max_output_tokens": args.max_output_tokens,
        "scenarios": [asdict(summary) for summary in summaries],
    }
    _write_json(run_root / "combined_summary.json", combined_payload)
    (run_root / "combined_report.html").write_text(
        _build_combined_report(run_root, summaries),
        encoding="utf-8",
    )
    print(json.dumps(combined_payload, indent=2))
    print(f"Combined HTML report: {run_root / 'combined_report.html'}")
    return 0


def main() -> int:
    parser = _build_argument_parser()
    args = parser.parse_args()
    return asyncio.run(_main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())