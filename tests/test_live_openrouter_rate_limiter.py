from __future__ import annotations

import asyncio
import csv
import json
import math
import os
import statistics
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pytest

from essential_rate_limiter import (
    DistributedRateLimiter,
    ModelLimits,
    ModelQueueMonitorRequest,
    collect_model_queue_stats,
)

httpx = pytest.importorskip("httpx")

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
PROMPT_TEMPLATE = (
    "Reply with exactly one short line in plain text: '{job_id} ok'. Do not add anything else."
)
DEFAULT_AGENT_COUNT = 45
DEFAULT_MAX_OUTPUT_TOKENS = 32
DEFAULT_OPENROUTER_RPM = 30.0
DEFAULT_REQUEST_OVERHEAD_TOKENS = 64
DEFAULT_PROMPT_ESTIMATE_MULTIPLIER = 1.2
DEFAULT_REQUEST_TIMEOUT_SECONDS = 60.0
DEFAULT_SAMPLE_INTERVAL_SECONDS = 0.25
DEFAULT_REFERER = "https://github.com/ken13889/rate_limiter"
DEFAULT_TITLE = "essential-rate-limiter live test"
RUN_LIVE_OPENROUTER_LIMITER_TEST = os.getenv("RUN_LIVE_OPENROUTER_LIMITER_TEST", "").strip() == "1"
ROOT = Path(__file__).resolve().parents[1]

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(
        not RUN_LIVE_OPENROUTER_LIMITER_TEST,
        reason=(
            "Set RUN_LIVE_OPENROUTER_LIMITER_TEST=1 to run this live OpenRouter limiter probe."
        ),
    ),
]


@dataclass(frozen=True, slots=True)
class LiveOpenRouterConfig:
    api_key: str
    model: str
    redis_url: str
    prompt_template: str
    agent_count: int
    max_output_tokens: int
    estimated_tokens: int
    rpm: float
    busy_threshold_seconds: float
    request_timeout_seconds: float
    sample_interval_seconds: float
    referer: str | None
    title: str | None
    artifact_root: Path


@dataclass(slots=True)
class ProgressCounters:
    submitted: int = 0
    acquired: int = 0
    acquire_failed: int = 0
    provider_started: int = 0
    provider_succeeded: int = 0
    provider_failed: int = 0
    provider_rate_limited: int = 0
    release_succeeded: int = 0
    release_failed: int = 0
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
    message: str | None
    waited_seconds: float | None
    provider_status_code: int | None
    provider_error_code: str | None
    provider_error_message: str | None
    provider_name: str | None
    queue_length: int | None
    running_count: int | None
    provider_inflight_calls: int | None


@dataclass(frozen=True, slots=True)
class AgentResult:
    agent_index: int
    job_id: str
    ok: bool
    waited_seconds: float | None
    wall_clock_seconds: float
    provider_runtime_seconds: float | None
    provider_status_code: int | None
    response_id: str | None
    response_model: str | None
    finish_reason: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    cost: float | None
    provider_name: str | None
    retry_count: int
    raw_response_file: str | None
    output_file: str | None
    error_type: str | None
    error_code: str | None
    error_message: str | None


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


def _env_float(dotenv: dict[str, str], *names: str, default: float) -> float:
    value = _env_text(dotenv, *names)
    return default if value is None else float(value)


def _env_int(dotenv: dict[str, str], *names: str, default: int) -> int:
    value = _env_text(dotenv, *names)
    return default if value is None else int(value)


def _estimate_prompt_tokens(prompt: str) -> int:
    return max(1, math.ceil(len(prompt) / 4))


def _estimate_total_tokens(
    *,
    prompt_template: str,
    max_output_tokens: int,
    request_overhead_tokens: int,
    prompt_estimate_multiplier: float,
) -> int:
    prompt_tokens = _estimate_prompt_tokens(prompt_template.format(job_id="job-000"))
    scaled_prompt_tokens = math.ceil(prompt_tokens * prompt_estimate_multiplier)
    return scaled_prompt_tokens + max_output_tokens + request_overhead_tokens


def _default_busy_threshold_seconds(*, agent_count: int, rpm: float) -> float:
    request_seconds = (agent_count * 60.0) / rpm if rpm > 0 else 0.0
    return max(900.0, request_seconds * 2.0)


def _artifact_root(dotenv: dict[str, str], tmp_path: Path) -> Path:
    configured = _env_text(dotenv, "LIVE_OPENROUTER_ARTIFACT_DIR")
    if configured is None:
        return tmp_path / "live_openrouter_rate_limiter"
    path = Path(configured)
    if path.is_absolute():
        return path
    return ROOT / path


def _build_config(dotenv: dict[str, str], tmp_path: Path) -> LiveOpenRouterConfig:
    api_key = _env_text(dotenv, "OPENROUTER_API_KEY")
    if api_key is None:
        pytest.fail("OPENROUTER_API_KEY was not found in the environment or .env")

    model = _env_text(dotenv, "OPENROUTER_MODEL")
    if model is None:
        pytest.fail("OPENROUTER_MODEL was not found in the environment or .env")

    redis_url = _env_text(
        dotenv,
        "TEST_REDIS_URL",
        "REDIS_URL",
        default="redis://localhost:6379/15",
    )
    agent_count = _env_int(dotenv, "LIVE_OPENROUTER_AGENT_COUNT", default=DEFAULT_AGENT_COUNT)
    max_output_tokens = _env_int(
        dotenv,
        "LIVE_OPENROUTER_MAX_OUTPUT_TOKENS",
        default=DEFAULT_MAX_OUTPUT_TOKENS,
    )
    prompt_template = _env_text(
        dotenv,
        "LIVE_OPENROUTER_PROMPT_TEMPLATE",
        default=PROMPT_TEMPLATE,
    )
    request_overhead_tokens = _env_int(
        dotenv,
        "LIVE_OPENROUTER_REQUEST_OVERHEAD_TOKENS",
        default=DEFAULT_REQUEST_OVERHEAD_TOKENS,
    )
    prompt_estimate_multiplier = _env_float(
        dotenv,
        "LIVE_OPENROUTER_PROMPT_ESTIMATE_MULTIPLIER",
        default=DEFAULT_PROMPT_ESTIMATE_MULTIPLIER,
    )
    estimated_tokens = _env_int(
        dotenv,
        "LIVE_OPENROUTER_ESTIMATED_TOKENS",
        default=_estimate_total_tokens(
            prompt_template=prompt_template,
            max_output_tokens=max_output_tokens,
            request_overhead_tokens=request_overhead_tokens,
            prompt_estimate_multiplier=prompt_estimate_multiplier,
        ),
    )
    rpm = _env_float(dotenv, "LIVE_OPENROUTER_RPM", default=DEFAULT_OPENROUTER_RPM)
    busy_threshold_seconds = _env_float(
        dotenv,
        "LIVE_OPENROUTER_BUSY_THRESHOLD_SECONDS",
        default=_default_busy_threshold_seconds(agent_count=agent_count, rpm=rpm),
    )
    request_timeout_seconds = _env_float(
        dotenv,
        "LIVE_OPENROUTER_REQUEST_TIMEOUT_SECONDS",
        default=DEFAULT_REQUEST_TIMEOUT_SECONDS,
    )
    sample_interval_seconds = _env_float(
        dotenv,
        "LIVE_OPENROUTER_SAMPLE_INTERVAL_SECONDS",
        default=DEFAULT_SAMPLE_INTERVAL_SECONDS,
    )
    referer = _env_text(dotenv, "LIVE_OPENROUTER_REFERER", default=DEFAULT_REFERER)
    title = _env_text(dotenv, "LIVE_OPENROUTER_TITLE", default=DEFAULT_TITLE)

    return LiveOpenRouterConfig(
        api_key=api_key,
        model=model,
        redis_url=redis_url,
        prompt_template=prompt_template,
        agent_count=agent_count,
        max_output_tokens=max_output_tokens,
        estimated_tokens=estimated_tokens,
        rpm=rpm,
        busy_threshold_seconds=busy_threshold_seconds,
        request_timeout_seconds=request_timeout_seconds,
        sample_interval_seconds=sample_interval_seconds,
        referer=referer,
        title=title,
        artifact_root=_artifact_root(dotenv, tmp_path),
    )


def _request_headers(config: LiveOpenRouterConfig) -> dict[str, str]:
    headers = {
        "Authorization": f"Bearer {config.api_key}",
        "Content-Type": "application/json",
    }
    if config.referer is not None:
        headers["HTTP-Referer"] = config.referer
    if config.title is not None:
        headers["X-OpenRouter-Title"] = config.title
    return headers


def _request_payload(config: LiveOpenRouterConfig, *, job_id: str) -> dict[str, Any]:
    return {
        "model": config.model,
        "messages": [
            {
                "role": "user",
                "content": config.prompt_template.format(job_id=job_id),
            }
        ],
        "max_tokens": config.max_output_tokens,
        "temperature": 0,
    }


def _safe_json(response: Any) -> Any:
    try:
        return response.json()
    except Exception:
        return {"raw_text": response.text}


def _extract_usage(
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


def _extract_response_text(payload: dict[str, Any]) -> str:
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
    if isinstance(content, list):
        fragments: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    fragments.append(text)
        return "".join(fragments)
    return ""


def _extract_finish_reason(payload: dict[str, Any]) -> str | None:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    first_choice = choices[0]
    if not isinstance(first_choice, dict):
        return None
    finish_reason = first_choice.get("finish_reason")
    return finish_reason if isinstance(finish_reason, str) else None


def _extract_error_details(payload: dict[str, Any]) -> tuple[str | None, str | None, str | None]:
    error = payload.get("error")
    if not isinstance(error, dict):
        raw_text = payload.get("raw_text")
        raw_message = raw_text if isinstance(raw_text, str) else None
        return None, raw_message, None

    code = error.get("code")
    message = error.get("message")
    metadata = error.get("metadata")
    provider_name: str | None = None
    raw_message: str | None = None
    if isinstance(metadata, dict):
        provider_name = (
            metadata.get("provider_name")
            if isinstance(metadata.get("provider_name"), str)
            else None
        )
        raw_message = metadata.get("raw") if isinstance(metadata.get("raw"), str) else None

    resolved_code = str(code) if code is not None else None
    resolved_message = message if isinstance(message, str) else raw_message
    return resolved_code, resolved_message, provider_name


def _average(values: list[float]) -> float | None:
    if not values:
        return None
    return float(statistics.fmean(values))


async def _delete_namespace(client: object, namespace: str) -> None:
    cursor = 0
    pattern = f"{namespace}:*"
    while True:
        cursor, keys = await client.scan(cursor=cursor, match=pattern, count=100)
        if keys:
            await client.delete(*keys)
        if cursor == 0:
            return


async def _sample_stats(
    limiter: DistributedRateLimiter,
    *,
    model: str,
    model_limits: ModelLimits,
    estimated_tokens: int,
    counters: ProgressCounters,
    samples: list[SnapshotSample],
    started_at: float,
    stop_event: asyncio.Event,
    sample_interval_seconds: float,
) -> None:
    request = ModelQueueMonitorRequest(
        model=model,
        limits=model_limits,
        estimated_tokens=estimated_tokens,
    )
    sample_index = 0
    while True:
        stats = (await collect_model_queue_stats(limiter, [request]))[model]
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
        if stop_event.is_set() and stats.running_count == 0 and stats.queue_length == 0:
            return
        await asyncio.sleep(sample_interval_seconds)


async def _record_event(
    events: list[EventRecord],
    *,
    started_at: float,
    agent_index: int,
    job_id: str,
    stage: str,
    event_index: int,
    message: str | None = None,
    waited_seconds: float | None = None,
    provider_status_code: int | None = None,
    provider_error_code: str | None = None,
    provider_error_message: str | None = None,
    provider_name: str | None = None,
    queue_length: int | None = None,
    running_count: int | None = None,
    provider_inflight_calls: int | None = None,
) -> None:
    events.append(
        EventRecord(
            event_index=event_index,
            elapsed_seconds=time.perf_counter() - started_at,
            agent_index=agent_index,
            job_id=job_id,
            stage=stage,
            message=message,
            waited_seconds=waited_seconds,
            provider_status_code=provider_status_code,
            provider_error_code=provider_error_code,
            provider_error_message=provider_error_message,
            provider_name=provider_name,
            queue_length=queue_length,
            running_count=running_count,
            provider_inflight_calls=provider_inflight_calls,
        )
    )


async def _run_agent(
    *,
    agent_index: int,
    client: Any,
    limiter: DistributedRateLimiter,
    observer_limiter: DistributedRateLimiter,
    config: LiveOpenRouterConfig,
    model_limits: ModelLimits,
    headers: dict[str, str],
    raw_responses_dir: Path,
    responses_dir: Path,
    counters: ProgressCounters,
    events: list[EventRecord],
    started_at: float,
    start_event: asyncio.Event,
) -> AgentResult:
    job_id = f"openrouter-live-agent-{agent_index:03d}"
    await start_event.wait()

    submitted_at = time.perf_counter()
    counters.submitted += 1
    await _record_event(
        events,
        started_at=started_at,
        agent_index=agent_index,
        job_id=job_id,
        stage="submitted",
        event_index=len(events) + 1,
    )

    admitted_at: float | None = None
    provider_finished_at: float | None = None
    lease = None
    raw_response_file: str | None = None
    output_file: str | None = None
    provider_status_code: int | None = None
    response_id: str | None = None
    response_model: str | None = None
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    cost: float | None = None
    provider_name: str | None = None
    error_type: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    provider_inflight_started = False
    provider_outcome_recorded = False
    release_error: Exception | None = None

    try:
        await _record_event(
            events,
            started_at=started_at,
            agent_index=agent_index,
            job_id=job_id,
            stage="acquire_started",
            event_index=len(events) + 1,
        )
        lease = await limiter.acquire(
            model=config.model,
            limits=model_limits,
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
            event_index=len(events) + 1,
            waited_seconds=lease.waited_seconds,
            queue_length=admitted_snapshot.priority_depth + admitted_snapshot.standard_depth,
            running_count=admitted_snapshot.running_count,
            provider_inflight_calls=counters.provider_inflight_calls,
        )

        counters.provider_started += 1
        counters.provider_inflight_calls += 1
        counters.peak_provider_inflight_calls = max(
            counters.peak_provider_inflight_calls,
            counters.provider_inflight_calls,
        )
        provider_inflight_started = True
        await _record_event(
            events,
            started_at=started_at,
            agent_index=agent_index,
            job_id=job_id,
            stage="provider_request_started",
            event_index=len(events) + 1,
            waited_seconds=lease.waited_seconds,
            queue_length=admitted_snapshot.priority_depth + admitted_snapshot.standard_depth,
            running_count=admitted_snapshot.running_count,
            provider_inflight_calls=counters.provider_inflight_calls,
        )

        response = await client.post(
            "/chat/completions",
            headers=headers,
            json=_request_payload(config, job_id=job_id),
        )
        provider_finished_at = time.perf_counter()
        provider_status_code = response.status_code
        payload = _safe_json(response)

        raw_path = raw_responses_dir / f"{job_id}.json"
        raw_response_file = str(raw_path)
        raw_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        if provider_status_code < 400:
            counters.provider_succeeded += 1
            provider_outcome_recorded = True
            response_id = payload.get("id") if isinstance(payload.get("id"), str) else None
            response_model = payload.get("model") if isinstance(payload.get("model"), str) else None
            finish_reason = _extract_finish_reason(payload)
            prompt_tokens, completion_tokens, total_tokens, cost = _extract_usage(payload)
            response_text = _extract_response_text(payload)
            output_path = responses_dir / f"{job_id}.md"
            output_path.write_text(response_text, encoding="utf-8")
            output_file = str(output_path)
        else:
            counters.provider_failed += 1
            provider_outcome_recorded = True
            if provider_status_code == 429:
                counters.provider_rate_limited += 1
            error_type = f"HTTPStatusError:{provider_status_code}"
            error_code, error_message, provider_name = _extract_error_details(payload)

        response_snapshot = await observer_limiter.snapshot(model=config.model)
        await _record_event(
            events,
            started_at=started_at,
            agent_index=agent_index,
            job_id=job_id,
            stage="provider_response",
            event_index=len(events) + 1,
            waited_seconds=lease.waited_seconds,
            provider_status_code=provider_status_code,
            provider_error_code=error_code,
            provider_error_message=error_message,
            provider_name=provider_name,
            queue_length=response_snapshot.priority_depth + response_snapshot.standard_depth,
            running_count=response_snapshot.running_count,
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
                event_index=len(events) + 1,
                message=error_message,
            )
        else:
            if not provider_outcome_recorded:
                counters.provider_failed += 1
            error_type = type(exc).__name__
            error_message = str(exc) or error_type
            provider_finished_at = time.perf_counter()
            response_snapshot = await observer_limiter.snapshot(model=config.model)
            await _record_event(
                events,
                started_at=started_at,
                agent_index=agent_index,
                job_id=job_id,
                stage="provider_exception",
                event_index=len(events) + 1,
                message=error_message,
                waited_seconds=None if lease is None else lease.waited_seconds,
                queue_length=response_snapshot.priority_depth + response_snapshot.standard_depth,
                running_count=response_snapshot.running_count,
                provider_inflight_calls=counters.provider_inflight_calls,
            )
    finally:
        if provider_inflight_started:
            counters.provider_inflight_calls -= 1

        if lease is not None:
            try:
                await lease.release()
                counters.release_succeeded += 1
                released_snapshot = await observer_limiter.snapshot(model=config.model)
                await _record_event(
                    events,
                    started_at=started_at,
                    agent_index=agent_index,
                    job_id=job_id,
                    stage="release_succeeded",
                    event_index=len(events) + 1,
                    waited_seconds=lease.waited_seconds,
                    queue_length=(
                        released_snapshot.priority_depth + released_snapshot.standard_depth
                    ),
                    running_count=released_snapshot.running_count,
                    provider_inflight_calls=counters.provider_inflight_calls,
                )
            except Exception as exc:
                counters.release_failed += 1
                release_error = exc
                released_snapshot = await observer_limiter.snapshot(model=config.model)
                await _record_event(
                    events,
                    started_at=started_at,
                    agent_index=agent_index,
                    job_id=job_id,
                    stage="release_failed",
                    event_index=len(events) + 1,
                    waited_seconds=lease.waited_seconds,
                    message=str(exc) or type(exc).__name__,
                    queue_length=(
                        released_snapshot.priority_depth + released_snapshot.standard_depth
                    ),
                    running_count=released_snapshot.running_count,
                    provider_inflight_calls=counters.provider_inflight_calls,
                )

    finished_at = time.perf_counter()
    provider_runtime_seconds = None
    if admitted_at is not None and provider_finished_at is not None:
        provider_runtime_seconds = provider_finished_at - admitted_at

    if release_error is not None:
        release_message = f"release_error={type(release_error).__name__}: {release_error}"
        if error_message is None:
            error_type = type(release_error).__name__
            error_message = release_message
        else:
            error_message = f"{error_message}; {release_message}"

    ok = (
        admitted_at is not None
        and provider_status_code is not None
        and provider_status_code < 400
        and release_error is None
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
        event_index=len(events) + 1,
        message="success" if ok else error_message,
        waited_seconds=None if lease is None else lease.waited_seconds,
        provider_status_code=provider_status_code,
        provider_error_code=error_code,
        provider_error_message=error_message,
        provider_name=provider_name,
        provider_inflight_calls=counters.provider_inflight_calls,
    )

    return AgentResult(
        agent_index=agent_index,
        job_id=job_id,
        ok=ok,
        waited_seconds=None if lease is None else lease.waited_seconds,
        wall_clock_seconds=finished_at - submitted_at,
        provider_runtime_seconds=provider_runtime_seconds,
        provider_status_code=provider_status_code,
        response_id=response_id,
        response_model=response_model,
        finish_reason=finish_reason,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        cost=cost,
        provider_name=provider_name,
        retry_count=0,
        raw_response_file=raw_response_file,
        output_file=output_file,
        error_type=error_type,
        error_code=error_code,
        error_message=error_message,
    )


def _write_snapshot_csv(path: Path, samples: list[SnapshotSample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(samples[0]).keys()))
        writer.writeheader()
        for sample in samples:
            writer.writerow(asdict(sample))


def _write_results_json(path: Path, results: list[AgentResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [asdict(result) for result in results]
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_events_jsonl(path: Path, events: list[EventRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for event in events:
            handle.write(json.dumps(asdict(event)) + "\n")


def _maybe_write_plot(path: Path, samples: list[SnapshotSample]) -> bool:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return False

    elapsed = [sample.elapsed_seconds for sample in samples]
    queued = [sample.queue_length for sample in samples]
    running = [sample.running_count for sample in samples]
    provider_inflight = [sample.provider_inflight_calls for sample in samples]

    figure, axis = plt.subplots(figsize=(10, 6))
    axis.step(elapsed, queued, where="post", linewidth=2.0, label="queued jobs", color="#bb5500")
    axis.step(elapsed, running, where="post", linewidth=2.0, label="running jobs", color="#005f99")
    axis.step(
        elapsed,
        provider_inflight,
        where="post",
        linewidth=2.0,
        label="provider inflight",
        color="#117733",
    )
    axis.set_title("Essential rate limiter OpenRouter burst probe")
    axis.set_xlabel("Elapsed seconds")
    axis.set_ylabel("Jobs")
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return True


def _build_summary(
    *,
    config: LiveOpenRouterConfig,
    namespace: str,
    elapsed_seconds: float,
    counters: ProgressCounters,
    samples: list[SnapshotSample],
    results: list[AgentResult],
    summary_path: Path,
    snapshot_csv_path: Path,
    results_json_path: Path,
    events_jsonl_path: Path,
    responses_dir: Path,
    raw_responses_dir: Path,
    plot_path: Path | None,
) -> dict[str, Any]:
    successful = [result for result in results if result.ok]
    failed = [result for result in results if not result.ok]
    waited = [result.waited_seconds for result in successful if result.waited_seconds is not None]
    runtimes = [
        result.provider_runtime_seconds
        for result in successful
        if result.provider_runtime_seconds is not None
    ]
    total_tokens = [
        float(result.total_tokens) for result in successful if result.total_tokens is not None
    ]
    peak_queue_length = max((sample.queue_length for sample in samples), default=0)
    peak_running_count = max((sample.running_count for sample in samples), default=0)
    peak_provider_inflight = max(
        (sample.provider_inflight_calls for sample in samples),
        default=0,
    )

    status_code_counts: dict[str, int] = {}
    error_type_counts: dict[str, int] = {}
    provider_name_counts: dict[str, int] = {}
    for result in results:
        if result.provider_status_code is not None:
            key = str(result.provider_status_code)
            status_code_counts[key] = status_code_counts.get(key, 0) + 1
        if result.error_type is not None:
            error_type_counts[result.error_type] = error_type_counts.get(result.error_type, 0) + 1
        if result.provider_name is not None:
            provider_name_counts[result.provider_name] = (
                provider_name_counts.get(result.provider_name, 0) + 1
            )

    return {
        "model": config.model,
        "namespace": namespace,
        "redis_url": config.redis_url,
        "prompt_template": config.prompt_template,
        "agent_count": config.agent_count,
        "model_limits": {"rpm": config.rpm, "tpm": None, "rpd": None},
        "estimated_tokens": config.estimated_tokens,
        "max_output_tokens": config.max_output_tokens,
        "busy_threshold_seconds": config.busy_threshold_seconds,
        "request_timeout_seconds": config.request_timeout_seconds,
        "sample_interval_seconds": config.sample_interval_seconds,
        "elapsed_seconds": elapsed_seconds,
        "submitted_agents": counters.submitted,
        "acquired_agents": counters.acquired,
        "acquire_failed_agents": counters.acquire_failed,
        "successful_agents": len(successful),
        "failed_agents": len(failed),
        "provider_started": counters.provider_started,
        "provider_succeeded": counters.provider_succeeded,
        "provider_failed": counters.provider_failed,
        "provider_rate_limited": counters.provider_rate_limited,
        "release_succeeded": counters.release_succeeded,
        "release_failed": counters.release_failed,
        "average_waited_seconds": _average(waited),
        "average_provider_runtime_seconds": _average(runtimes),
        "average_total_tokens": _average(total_tokens),
        "peak_queue_length": peak_queue_length,
        "peak_running_count": peak_running_count,
        "peak_provider_inflight_calls": peak_provider_inflight,
        "status_code_counts": status_code_counts,
        "error_type_counts": error_type_counts,
        "provider_name_counts": provider_name_counts,
        "sample_count": len(samples),
        "artifacts": {
            "summary_json": str(summary_path),
            "snapshot_csv": str(snapshot_csv_path),
            "results_json": str(results_json_path),
            "events_jsonl": str(events_jsonl_path),
            "responses_dir": str(responses_dir),
            "raw_responses_dir": str(raw_responses_dir),
            "queue_plot_png": None if plot_path is None else str(plot_path),
        },
    }


async def test_live_openrouter_45_agent_burst_logs_queue_and_provider_outcomes(
    redis_client: object,
    tmp_path: Path,
) -> None:
    dotenv = _read_dotenv(ROOT / ".env")
    config = _build_config(dotenv, tmp_path)
    namespace = f"erl-live-openrouter-{uuid.uuid4().hex}"
    run_dir = config.artifact_root / namespace
    responses_dir = run_dir / "responses"
    raw_responses_dir = run_dir / "raw_responses"
    responses_dir.mkdir(parents=True, exist_ok=True)
    raw_responses_dir.mkdir(parents=True, exist_ok=True)

    snapshot_csv_path = run_dir / "snapshot_samples.csv"
    results_json_path = run_dir / "agent_results.json"
    events_jsonl_path = run_dir / "event_log.jsonl"
    summary_path = run_dir / "summary.json"
    plot_path = run_dir / "queue_running_jobs.png"

    worker_limiter = DistributedRateLimiter.redis_from_url(config.redis_url, namespace=namespace)
    observer_limiter = DistributedRateLimiter.redis_from_url(config.redis_url, namespace=namespace)
    model_limits = ModelLimits(rpm=config.rpm)
    counters = ProgressCounters()
    samples: list[SnapshotSample] = []
    events: list[EventRecord] = []
    started_at = time.perf_counter()
    stop_event = asyncio.Event()
    start_event = asyncio.Event()
    sampler_task = asyncio.create_task(
        _sample_stats(
            observer_limiter,
            model=config.model,
            model_limits=model_limits,
            estimated_tokens=config.estimated_tokens,
            counters=counters,
            samples=samples,
            started_at=started_at,
            stop_event=stop_event,
            sample_interval_seconds=config.sample_interval_seconds,
        )
    )

    limits = httpx.Limits(
        max_connections=config.agent_count,
        max_keepalive_connections=config.agent_count,
    )
    client = httpx.AsyncClient(
        base_url=OPENROUTER_BASE_URL,
        timeout=config.request_timeout_seconds,
        limits=limits,
    )
    headers = _request_headers(config)

    try:
        tasks = [
            asyncio.create_task(
                _run_agent(
                    agent_index=index,
                    client=client,
                    limiter=worker_limiter,
                    observer_limiter=observer_limiter,
                    config=config,
                    model_limits=model_limits,
                    headers=headers,
                    raw_responses_dir=raw_responses_dir,
                    responses_dir=responses_dir,
                    counters=counters,
                    events=events,
                    started_at=started_at,
                    start_event=start_event,
                )
            )
            for index in range(1, config.agent_count + 1)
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
            with pytest.raises(asyncio.CancelledError):
                await sampler_task
        await client.aclose()
        await worker_limiter.aclose()
        await observer_limiter.aclose()
        await _delete_namespace(redis_client, namespace)

    elapsed_seconds = time.perf_counter() - started_at
    assert samples, "Expected at least one snapshot sample"
    assert len(results) == config.agent_count

    _write_snapshot_csv(snapshot_csv_path, samples)
    _write_results_json(results_json_path, results)
    _write_events_jsonl(events_jsonl_path, events)
    plot_written = _maybe_write_plot(plot_path, samples)
    summary = _build_summary(
        config=config,
        namespace=namespace,
        elapsed_seconds=elapsed_seconds,
        counters=counters,
        samples=samples,
        results=results,
        summary_path=summary_path,
        snapshot_csv_path=snapshot_csv_path,
        results_json_path=results_json_path,
        events_jsonl_path=events_jsonl_path,
        responses_dir=responses_dir,
        raw_responses_dir=raw_responses_dir,
        plot_path=plot_path if plot_written else None,
    )
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

    assert summary_path.exists()
    assert snapshot_csv_path.exists()
    assert results_json_path.exists()
    assert events_jsonl_path.exists()
