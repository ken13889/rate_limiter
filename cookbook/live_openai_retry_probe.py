from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import statistics
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from redis import asyncio as redis_asyncio

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from essential_rate_limiter import (  # noqa: E402
    AdaptivePolicySettings,
    CompletionFeedback,
    DistributedRateLimiter,
    ModelLimits,
    RateLimitBackoffSettings,
    RedisLimiterSettings,
)
from essential_rate_limiter_retry import (  # noqa: E402
    RateLimitedRequest,
    RateLimitedRetryExecutor,
    RetryPolicy,
    default_result_feedback,
)
import essential_rate_limiter_retry.executor as retry_executor_module  # noqa: E402

OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_OUTPUT_ROOT = ROOT / "cookbook" / "artifacts" / "live_openai_retry"
DEFAULT_AGENT_COUNT = 2000
DEFAULT_PROMPT = "Write a poem about math"
DEFAULT_MAX_OUTPUT_TOKENS = 1000
DEFAULT_REQUEST_TIMEOUT_SECONDS = 120.0
DEFAULT_BUSY_THRESHOLD_SECONDS = 3600.0
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_INITIAL_RPM = 5000.0
DEFAULT_MAX_CONNECTIONS = 256
INTERESTING_HEADER_TOKENS = (
    "retry",
    "rate",
    "limit",
    "remaining",
    "reset",
    "quota",
    "used",
)


@dataclass(frozen=True, slots=True)
class ProbeConfig:
    api_key: str
    model: str
    redis_url: str
    prompt: str
    agent_count: int
    max_output_tokens: int
    estimated_tokens: int
    request_timeout_seconds: float
    busy_threshold_seconds: float
    max_attempts: int
    initial_rpm: float
    max_connections: int
    max_active_jobs: int
    artifact_root: Path


@dataclass(frozen=True, slots=True)
class AttemptRecord:
    agent_index: int
    base_job_id: str
    limiter_job_id: str
    attempt_number: int
    duration_seconds: float
    status_code: int | None
    ok: bool
    retry_after_seconds: float | None
    success_wait_hint_seconds: float | None
    response_headers: dict[str, str]
    interesting_headers: dict[str, str]
    response_id: str | None
    response_model: str | None
    finish_reason: str | None
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    text_preview: str | None
    error_type: str | None
    error_code: str | None
    error_message: str | None
    raw_body_file: str | None


@dataclass(frozen=True, slots=True)
class AgentResult:
    agent_index: int
    base_job_id: str
    ok: bool
    attempts: int
    wall_clock_seconds: float
    final_text_preview: str | None
    final_total_tokens: int | None
    final_wait_hint_seconds: float | None
    error_type: str | None
    error_message: str | None


@dataclass(frozen=True, slots=True)
class ProbeSummary:
    model: str
    request_count: int
    elapsed_seconds: float
    success_count: int
    failed_count: int
    total_attempts: int
    rate_limited_attempts: int
    retry_hint_count: int
    success_wait_hint_count: int
    average_success_wait_hint_seconds: float | None
    max_success_wait_hint_seconds: float | None
    max_attempts_per_job: int
    average_attempts_per_job: float
    average_wall_clock_seconds: float | None
    p95_wall_clock_seconds: float | None
    average_attempt_duration_seconds: float | None
    p95_attempt_duration_seconds: float | None
    average_total_tokens: float | None
    p95_total_tokens: float | None
    attempt_status_code_counts: dict[str, int]
    error_type_counts: dict[str, int]
    interesting_header_name_counts: dict[str, int]
    artifact_dir: str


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
        value = os.getenv(name)
        if value is not None and value.strip():
            return value.strip()
    for name in names:
        value = dotenv.get(name)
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
    return _estimate_prompt_tokens(prompt) + max_output_tokens + 64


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


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _lowercase_headers(headers: httpx.Headers) -> dict[str, str]:
    return {key.lower(): value for key, value in headers.items()}


def _interesting_headers(headers: dict[str, str]) -> dict[str, str]:
    return {
        key: value
        for key, value in headers.items()
        if any(token in key for token in INTERESTING_HEADER_TOKENS)
    }


def _safe_json(response: httpx.Response) -> Any:
    try:
        return response.json()
    except Exception:
        return {"raw_text": response.text}


def _serialize_body(payload: Any) -> str:
    if isinstance(payload, (dict, list)):
        return json.dumps(payload, indent=2)
    return str(payload)


def _text_preview(text: str | None, limit: int = 160) -> str | None:
    if text is None:
        return None
    normalized = " ".join(text.split())
    if not normalized:
        return None
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 3] + "..."


def _openai_success_fields(payload: Any) -> tuple[str | None, str | None, str | None, int | None, int | None, int | None, str | None]:
    if not isinstance(payload, dict):
        return None, None, None, None, None, None, None

    response_id = payload.get("id") if isinstance(payload.get("id"), str) else None
    response_model = payload.get("model") if isinstance(payload.get("model"), str) else None

    output_text = payload.get("output_text")
    text = output_text if isinstance(output_text, str) else None
    finish_reason = None
    output = payload.get("output")
    if text is None and isinstance(output, list):
        fragments: list[str] = []
        for item in output:
            if not isinstance(item, dict):
                continue
            content = item.get("content")
            if not isinstance(content, list):
                continue
            for part in content:
                if not isinstance(part, dict):
                    continue
                text_part = part.get("text")
                if isinstance(text_part, str):
                    fragments.append(text_part)
            if finish_reason is None:
                raw_finish = item.get("status")
                if isinstance(raw_finish, str):
                    finish_reason = raw_finish
        text = "".join(fragments) or None

    usage = payload.get("usage")
    input_tokens = None
    output_tokens = None
    total_tokens = None
    if isinstance(usage, dict):
        input_tokens = usage.get("input_tokens") if isinstance(usage.get("input_tokens"), int) else None
        output_tokens = usage.get("output_tokens") if isinstance(usage.get("output_tokens"), int) else None
        total_tokens = usage.get("total_tokens") if isinstance(usage.get("total_tokens"), int) else None
        if total_tokens is None and input_tokens is not None and output_tokens is not None:
            total_tokens = input_tokens + output_tokens

    return response_id, response_model, finish_reason, input_tokens, output_tokens, total_tokens, text


def _error_fields(payload: Any) -> tuple[str | None, str | None, str | None]:
    if not isinstance(payload, dict):
        return None, None, None
    error = payload.get("error")
    if isinstance(error, dict):
        error_type = error.get("type") if isinstance(error.get("type"), str) else None
        raw_code = error.get("code")
        error_code = str(raw_code) if raw_code is not None else None
        error_message = error.get("message") if isinstance(error.get("message"), str) else None
        return error_type, error_code, error_message
    message = payload.get("message")
    if isinstance(message, str):
        return None, None, message
    raw_text = payload.get("raw_text")
    if isinstance(raw_text, str):
        return None, None, raw_text
    return None, None, None


def _openai_success_wait_hint_seconds(headers: dict[str, str]) -> float | None:
    candidates: list[float] = []
    for name in ("x-ratelimit-reset-requests", "x-ratelimit-reset-tokens"):
        seconds = retry_executor_module._parse_retry_after_seconds(headers.get(name))
        if seconds is not None:
            candidates.append(seconds)
    if not candidates:
        return None
    return max(candidates)


async def _delete_namespace(redis_client: Any, namespace: str) -> None:
    cursor = 0
    while True:
        cursor, keys = await redis_client.scan(cursor=cursor, match=f"{namespace}:*", count=100)
        if keys:
            await redis_client.delete(*keys)
        if cursor == 0:
            return


async def _run_probe(
    *,
    config: ProbeConfig,
    redis_client: Any,
) -> ProbeSummary:
    namespace = f"erl-live-openai-retry-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{os.getpid()}"
    settings = RedisLimiterSettings(
        namespace=namespace,
        busy_threshold_seconds=config.busy_threshold_seconds,
        adaptive_policy=AdaptivePolicySettings(
            initial_rpm=config.initial_rpm,
            max_rpm=max(config.initial_rpm, 600.0),
            cooldown_after_rate_limit_seconds=1.0,
            min_successes_per_window=1,
            min_window_tokens=1,
        ),
        rate_limit_backoff=RateLimitBackoffSettings(
            enabled=True,
            base_seconds=0.1,
            max_seconds=1.0,
            multiplier=2.0,
            decay_step_seconds=30.0,
        ),
    )
    limiter = DistributedRateLimiter.redis_from_url(config.redis_url, settings=settings)
    executor = RateLimitedRetryExecutor(
        limiter,
        retry_policy=RetryPolicy(
            max_attempts=config.max_attempts,
            max_elapsed_seconds=config.busy_threshold_seconds,
            initial_backoff_seconds=0.0,
            jitter_ratio=0.0,
            rate_limit_local_delay_seconds=0.0,
        ),
    )
    run_dir = config.artifact_root
    raw_dir = run_dir / "raw_attempts"
    raw_dir.mkdir(parents=True, exist_ok=True)
    execute_semaphore = asyncio.Semaphore(config.max_active_jobs)

    attempt_records: list[AttemptRecord] = []

    async def operation(client: httpx.AsyncClient, context: Any) -> dict[str, Any]:
        started_at = time.perf_counter()
        response = await client.post(
            "/responses",
            headers={
                "Authorization": f"Bearer {config.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": config.model,
                "input": config.prompt,
                "max_output_tokens": config.max_output_tokens,
            },
        )
        payload = _safe_json(response)
        raw_path = raw_dir / f"{context.limiter_job_id}.json"
        _write_text(raw_path, _serialize_body(payload))
        headers = _lowercase_headers(response.headers)
        interesting_headers = _interesting_headers(headers)
        duration_seconds = time.perf_counter() - started_at

        if response.status_code >= 400:
            error_type, error_code, error_message = _error_fields(payload)
            try:
                response.raise_for_status()
            except httpx.HTTPStatusError as exc:
                attempt_records.append(
                    AttemptRecord(
                        agent_index=int(context.base_job_id.rsplit("-", 1)[-1]),
                        base_job_id=context.base_job_id,
                        limiter_job_id=context.limiter_job_id,
                        attempt_number=context.attempt_number,
                        duration_seconds=duration_seconds,
                        status_code=response.status_code,
                        ok=False,
                        retry_after_seconds=retry_executor_module._extract_rate_limit_retry_after_seconds(exc),
                        success_wait_hint_seconds=None,
                        response_headers=headers,
                        interesting_headers=interesting_headers,
                        response_id=None,
                        response_model=None,
                        finish_reason=None,
                        input_tokens=None,
                        output_tokens=None,
                        total_tokens=None,
                        text_preview=None,
                        error_type=error_type or type(exc).__name__,
                        error_code=error_code,
                        error_message=error_message or str(exc),
                        raw_body_file=str(raw_path),
                    )
                )
                raise

        (
            response_id,
            response_model,
            finish_reason,
            input_tokens,
            output_tokens,
            total_tokens,
            text,
        ) = _openai_success_fields(payload)
        wait_hint_seconds = _openai_success_wait_hint_seconds(headers)
        text_preview = _text_preview(text)
        attempt_records.append(
            AttemptRecord(
                agent_index=int(context.base_job_id.rsplit("-", 1)[-1]),
                base_job_id=context.base_job_id,
                limiter_job_id=context.limiter_job_id,
                attempt_number=context.attempt_number,
                duration_seconds=duration_seconds,
                status_code=response.status_code,
                ok=True,
                retry_after_seconds=None,
                success_wait_hint_seconds=wait_hint_seconds,
                response_headers=headers,
                interesting_headers=interesting_headers,
                response_id=response_id,
                response_model=response_model,
                finish_reason=finish_reason,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
                text_preview=text_preview,
                error_type=None,
                error_code=None,
                error_message=None,
                raw_body_file=str(raw_path),
            )
        )
        return {
            "response_headers": headers,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "text_preview": text_preview,
            "success_wait_hint_seconds": wait_hint_seconds,
            "provider_elapsed_seconds": duration_seconds,
        }

    def result_feedback(result: dict[str, Any], context: Any, elapsed_seconds: float) -> CompletionFeedback:
        provider_elapsed_seconds = result.get("provider_elapsed_seconds")
        effective_elapsed_seconds = (
            elapsed_seconds
            if not isinstance(provider_elapsed_seconds, (int, float))
            else max(0.0, float(provider_elapsed_seconds))
        )
        base_feedback = default_result_feedback(result, context, effective_elapsed_seconds)
        return CompletionFeedback(
            output_tokens=result.get("output_tokens"),
            total_tokens=result.get("total_tokens"),
            elapsed_seconds=base_feedback.elapsed_seconds,
            rate_limit_retry_after_seconds=base_feedback.rate_limit_retry_after_seconds,
        )

    async def run_agent(agent_index: int, start_event: asyncio.Event, client: httpx.AsyncClient) -> AgentResult:
        base_job_id = f"agent-{agent_index:04d}"
        request = RateLimitedRequest(
            provider_name="openai",
            model=config.model,
            limits=ModelLimits(),
            estimated_tokens=config.estimated_tokens,
            operation_name="responses.create",
            busy_threshold_seconds=config.busy_threshold_seconds,
            job_id=base_job_id,
        )
        await start_event.wait()
        started_at = time.perf_counter()

        try:
            async with execute_semaphore:
                result = await executor.execute(
                    client,
                    operation,
                    request=request,
                    result_feedback=result_feedback,
                )
            attempts = max(
                (record.attempt_number for record in attempt_records if record.base_job_id == base_job_id),
                default=0,
            )
            return AgentResult(
                agent_index=agent_index,
                base_job_id=base_job_id,
                ok=True,
                attempts=attempts,
                wall_clock_seconds=time.perf_counter() - started_at,
                final_text_preview=result.get("text_preview"),
                final_total_tokens=result.get("total_tokens"),
                final_wait_hint_seconds=result.get("success_wait_hint_seconds"),
                error_type=None,
                error_message=None,
            )
        except Exception as exc:
            attempts = max(
                (record.attempt_number for record in attempt_records if record.base_job_id == base_job_id),
                default=0,
            )
            return AgentResult(
                agent_index=agent_index,
                base_job_id=base_job_id,
                ok=False,
                attempts=attempts,
                wall_clock_seconds=time.perf_counter() - started_at,
                final_text_preview=None,
                final_total_tokens=None,
                final_wait_hint_seconds=None,
                error_type=type(exc).__name__,
                error_message=str(exc),
            )

    limits = httpx.Limits(
        max_connections=config.max_connections,
        max_keepalive_connections=0,
    )
    timeout = httpx.Timeout(config.request_timeout_seconds)
    started_at = time.perf_counter()
    async with httpx.AsyncClient(base_url=OPENAI_BASE_URL, timeout=timeout, limits=limits, http2=False) as client:
        start_event = asyncio.Event()
        tasks = [
            asyncio.create_task(run_agent(agent_index, start_event, client))
            for agent_index in range(1, config.agent_count + 1)
        ]
        await asyncio.sleep(0)
        start_event.set()
        results = await asyncio.gather(*tasks)
    elapsed_seconds = time.perf_counter() - started_at

    status_code_counts = Counter(
        str(record.status_code)
        for record in attempt_records
        if record.status_code is not None
    )
    error_type_counts = Counter(result.error_type for result in results if result.error_type is not None)
    header_name_counts = Counter(
        header_name
        for record in attempt_records
        for header_name in record.interesting_headers
    )
    wall_clock_values = [result.wall_clock_seconds for result in results]
    attempt_duration_values = [record.duration_seconds for record in attempt_records]
    total_token_values = [
        float(result.final_total_tokens)
        for result in results
        if result.final_total_tokens is not None
    ]
    success_wait_hints = [
        record.success_wait_hint_seconds
        for record in attempt_records
        if record.success_wait_hint_seconds is not None
    ]
    summary = ProbeSummary(
        model=config.model,
        request_count=config.agent_count,
        elapsed_seconds=elapsed_seconds,
        success_count=sum(1 for result in results if result.ok),
        failed_count=sum(1 for result in results if not result.ok),
        total_attempts=len(attempt_records),
        rate_limited_attempts=sum(1 for record in attempt_records if record.status_code == 429),
        retry_hint_count=sum(1 for record in attempt_records if record.retry_after_seconds is not None),
        success_wait_hint_count=len(success_wait_hints),
        average_success_wait_hint_seconds=_average([float(value) for value in success_wait_hints]),
        max_success_wait_hint_seconds=max(success_wait_hints, default=None),
        max_attempts_per_job=max((result.attempts for result in results), default=0),
        average_attempts_per_job=float(statistics.fmean([float(result.attempts) for result in results])),
        average_wall_clock_seconds=_average(wall_clock_values),
        p95_wall_clock_seconds=_percentile(wall_clock_values, 0.95),
        average_attempt_duration_seconds=_average(attempt_duration_values),
        p95_attempt_duration_seconds=_percentile(attempt_duration_values, 0.95),
        average_total_tokens=_average(total_token_values),
        p95_total_tokens=_percentile(total_token_values, 0.95),
        attempt_status_code_counts=dict(status_code_counts),
        error_type_counts=dict(error_type_counts),
        interesting_header_name_counts=dict(header_name_counts),
        artifact_dir=str(run_dir),
    )

    _write_json(run_dir / "attempts.json", [asdict(record) for record in attempt_records])
    _write_json(run_dir / "agent_results.json", [asdict(result) for result in results])
    _write_json(run_dir / "summary.json", asdict(summary))
    _write_text(
        run_dir / "summary.md",
        "\n".join(
            [
                "# OpenAI Retry Probe Summary",
                "",
                f"- Model: {config.model}",
                f"- Requests: {config.agent_count}",
                f"- Success: {summary.success_count}",
                f"- Failed: {summary.failed_count}",
                f"- Total attempts: {summary.total_attempts}",
                f"- 429 attempts: {summary.rate_limited_attempts}",
                f"- Retry-hint attempts: {summary.retry_hint_count}",
                f"- Success wait-hint attempts: {summary.success_wait_hint_count}",
                f"- Avg success wait hint: {summary.average_success_wait_hint_seconds}",
                f"- Max success wait hint: {summary.max_success_wait_hint_seconds}",
                f"- Max attempts/job: {summary.max_attempts_per_job}",
                f"- Elapsed seconds: {summary.elapsed_seconds}",
                f"- Status codes: {json.dumps(summary.attempt_status_code_counts, sort_keys=True)}",
                f"- Error types: {json.dumps(summary.error_type_counts, sort_keys=True)}",
                f"- Interesting headers: {json.dumps(summary.interesting_header_name_counts, sort_keys=True)}",
            ]
        ),
    )

    print(json.dumps(asdict(summary), indent=2))

    await limiter.aclose()
    await _delete_namespace(redis_client, namespace)
    return summary


def _build_config(args: argparse.Namespace) -> ProbeConfig:
    dotenv = _read_dotenv(ROOT / ".env")
    api_key = _env_text(dotenv, "OPENAI_API_KEY")
    if api_key is None:
        raise ValueError("OPENAI_API_KEY was not found in the environment or .env")
    raw_model = _env_text(dotenv, "OPENAI_MODEL", "OPENAI_DEFAULT_MODEL", default="gpt-5-nano")
    if raw_model is None:
        raise ValueError("OPENAI_MODEL or OPENAI_DEFAULT_MODEL must be configured")
    redis_url = args.redis_url or _env_text(
        dotenv,
        "TEST_REDIS_URL",
        "REDIS_URL",
        default="redis://127.0.0.1:6379/15",
    )
    if redis_url is None:
        raise ValueError("Redis URL could not be resolved")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    artifact_root = Path(args.output_dir) if args.output_dir else DEFAULT_OUTPUT_ROOT / timestamp
    if not artifact_root.is_absolute():
        artifact_root = ROOT / artifact_root

    return ProbeConfig(
        api_key=api_key,
        model=_strip_provider_prefix(raw_model),
        redis_url=redis_url,
        prompt=args.prompt,
        agent_count=args.agent_count,
        max_output_tokens=args.max_output_tokens,
        estimated_tokens=_estimate_total_tokens(args.prompt, args.max_output_tokens),
        request_timeout_seconds=args.request_timeout_seconds,
        busy_threshold_seconds=args.busy_threshold_seconds,
        max_attempts=args.max_attempts,
        initial_rpm=args.initial_rpm,
        max_connections=max(1, min(args.max_connections, args.agent_count)),
        max_active_jobs=max(1, min(args.max_active_jobs, args.agent_count)),
        artifact_root=artifact_root,
    )


def _build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a live OpenAI retry probe through the adaptive rate limiter and retry executor.",
    )
    parser.add_argument("--agent-count", type=int, default=DEFAULT_AGENT_COUNT)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-output-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS)
    parser.add_argument("--request-timeout-seconds", type=float, default=DEFAULT_REQUEST_TIMEOUT_SECONDS)
    parser.add_argument("--busy-threshold-seconds", type=float, default=DEFAULT_BUSY_THRESHOLD_SECONDS)
    parser.add_argument("--max-attempts", type=int, default=DEFAULT_MAX_ATTEMPTS)
    parser.add_argument("--initial-rpm", type=float, default=DEFAULT_INITIAL_RPM)
    parser.add_argument("--max-connections", type=int, default=DEFAULT_MAX_CONNECTIONS)
    parser.add_argument("--max-active-jobs", type=int, default=DEFAULT_MAX_CONNECTIONS)
    parser.add_argument("--redis-url", default=None)
    parser.add_argument("--output-dir", default=None)
    return parser


async def _main_async(args: argparse.Namespace) -> int:
    config = _build_config(args)
    config.artifact_root.mkdir(parents=True, exist_ok=True)
    redis_client = redis_asyncio.from_url(config.redis_url, decode_responses=True)
    try:
        await redis_client.ping()
        await _run_probe(config=config, redis_client=redis_client)
        return 0
    finally:
        await redis_client.aclose()


def main() -> int:
    parser = _build_argument_parser()
    args = parser.parse_args()
    try:
        return asyncio.run(_main_async(args))
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"live_openai_retry_probe failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())