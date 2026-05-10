from __future__ import annotations

import argparse
import asyncio
import hashlib
import inspect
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

try:
    import openai  # type: ignore[import-not-found]
except ImportError:
    openai = None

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
    RetryDecision,
    RetryPolicy,
    default_exception_classifier,
    default_result_feedback,
)
import essential_rate_limiter_retry.executor as retry_executor_module  # noqa: E402

DEFAULT_OUTPUT_ROOT = ROOT / "cookbook" / "artifacts" / "live_openai_retry"
DEFAULT_AGENT_COUNT = 2000
DEFAULT_PROMPT = "Write a poem about math"
DEFAULT_MAX_OUTPUT_TOKENS = 1000
DEFAULT_REQUEST_TIMEOUT_SECONDS = 120.0
DEFAULT_BUSY_THRESHOLD_SECONDS = 3600.0
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_INITIAL_RPM = 5000.0
DEFAULT_MAX_CONNECTIONS = 256
DEFAULT_MAX_FRONT_REQUEUES = 1
DEFAULT_INITIAL_BACKOFF_SECONDS = 0.5
DEFAULT_RATE_LIMIT_LOCAL_DELAY_SECONDS = 0.25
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
    max_front_requeues: int
    initial_backoff_seconds: float
    rate_limit_local_delay_seconds: float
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
    attempt_number_counts: dict[str, int]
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
        value = dotenv.get(name)
        if value is not None and value.strip():
            return value.strip()
    for name in names:
        value = os.getenv(name)
        if value is not None and value.strip():
            return value.strip()
    return default


def _fingerprint_secret(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]


def _warn_on_env_override(dotenv: dict[str, str], name: str) -> None:
    env_value = os.getenv(name)
    dotenv_value = dotenv.get(name)
    if env_value is None or dotenv_value is None:
        return

    env_text = env_value.strip()
    dotenv_text = dotenv_value.strip()
    if not env_text or not dotenv_text or env_text == dotenv_text:
        return

    if name.endswith(("_KEY", "_TOKEN", "_SECRET")):
        detail = f"env={_fingerprint_secret(env_text)} .env={_fingerprint_secret(dotenv_text)}"
    else:
        detail = f"env={env_text} .env={dotenv_text}"
    print(
        f"warning: using the .env value for {name} instead of a different shell value ({detail})",
        file=sys.stderr,
    )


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


def _payload_to_data(payload: Any) -> Any:
    if isinstance(payload, (dict, list)):
        return payload

    model_dump = getattr(payload, "model_dump", None)
    if callable(model_dump):
        try:
            return model_dump(mode="json")
        except TypeError:
            return model_dump()

    to_dict = getattr(payload, "to_dict", None)
    if callable(to_dict):
        return to_dict()

    to_json_dict = getattr(payload, "to_json_dict", None)
    if callable(to_json_dict):
        return to_json_dict()

    return str(payload)


def _serialize_payload(payload: Any) -> str:
    data = _payload_to_data(payload)
    if isinstance(data, (dict, list)):
        return json.dumps(data, indent=2)
    return str(data)


def _headers_dict(headers: Any) -> dict[str, str]:
    if headers is None:
        return {}
    items = getattr(headers, "items", None)
    if not callable(items):
        return {}
    return {str(key).lower(): str(value) for key, value in items()}


def _interesting_headers(headers: dict[str, str]) -> dict[str, str]:
    return {
        key: value
        for key, value in headers.items()
        if any(token in key for token in INTERESTING_HEADER_TOKENS)
    }


def _safe_response_payload(response: Any) -> Any:
    if response is None:
        return None

    json_method = getattr(response, "json", None)
    if callable(json_method):
        if inspect.iscoroutinefunction(json_method):
            json_method = None
        if json_method is not None:
            try:
                payload = json_method()
            except Exception:
                payload = None
            if payload is not None:
                if inspect.isawaitable(payload):
                    close = getattr(payload, "close", None)
                    if callable(close):
                        close()
                else:
                    return payload

    text = getattr(response, "text", None)
    if isinstance(text, str) and text:
        return {"raw_text": text}
    return None


def _exception_payload(exc: BaseException) -> Any:
    for attr_name in ("body", "response_json", "response_body"):
        candidate = getattr(exc, attr_name, None)
        if candidate is not None:
            return candidate

    response = getattr(exc, "response", None)
    payload = _safe_response_payload(response)
    if payload is not None:
        return payload
    return {"error": str(exc)}


def _exception_status_code(exc: BaseException) -> int | None:
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        return status_code

    response = getattr(exc, "response", None)
    response_status_code = None if response is None else getattr(response, "status_code", None)
    return response_status_code if isinstance(response_status_code, int) else None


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
    data = _payload_to_data(payload)
    if not isinstance(data, dict):
        return None, None, None, None, None, None, None

    response_id = data.get("id") if isinstance(data.get("id"), str) else None
    response_model = data.get("model") if isinstance(data.get("model"), str) else None

    output_text = data.get("output_text")
    text = output_text if isinstance(output_text, str) else None
    finish_reason = None
    output = data.get("output")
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

    usage = data.get("usage")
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
    data = _payload_to_data(payload)
    if not isinstance(data, dict):
        return None, None, None

    direct_type = data.get("type") if isinstance(data.get("type"), str) else None
    direct_code = data.get("code")
    direct_message = data.get("message") if isinstance(data.get("message"), str) else None
    if direct_type is not None or direct_code is not None or direct_message is not None:
        return direct_type, (str(direct_code) if direct_code is not None else None), direct_message

    error = data.get("error")
    if isinstance(error, dict):
        error_type = error.get("type") if isinstance(error.get("type"), str) else None
        raw_code = error.get("code")
        error_code = str(raw_code) if raw_code is not None else None
        error_message = error.get("message") if isinstance(error.get("message"), str) else None
        return error_type, error_code, error_message
    message = data.get("message")
    if isinstance(message, str):
        return None, None, message
    raw_text = data.get("raw_text")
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


def _is_insufficient_quota_error(exc: BaseException) -> bool:
    error_type, error_code, error_message = _error_fields(_exception_payload(exc))
    fragments = [
        fragment
        for fragment in (error_type, error_code, error_message, str(exc))
        if isinstance(fragment, str) and fragment.strip()
    ]
    if not fragments:
        return False
    haystack = " ".join(fragments).lower()
    return "insufficient_quota" in haystack or ("quota" in haystack and "billing" in haystack)


def _result_error_type(exc: BaseException) -> str:
    code = getattr(exc, "code", None)
    if isinstance(code, str) and code.strip():
        return code
    return type(exc).__name__


async def _delete_namespace(redis_client: Any, namespace: str) -> None:
    cursor = 0
    while True:
        cursor, keys = await redis_client.scan(cursor=cursor, match=f"{namespace}:*", count=100)
        if keys:
            await redis_client.delete(*keys)
        if cursor == 0:
            return


async def _cleanup_limiter_namespace(*, limiter: Any, redis_client: Any, namespace: str) -> None:
    try:
        await limiter.aclose()
    except Exception as exc:
        print(f"warning: failed to close limiter for namespace {namespace}: {exc}", file=sys.stderr)
    try:
        await _delete_namespace(redis_client, namespace)
    except Exception as exc:
        print(f"warning: failed to delete redis namespace {namespace}: {exc}", file=sys.stderr)


async def _best_effort_close(resource: Any, *, name: str) -> None:
    try:
        await resource.close()
    except Exception as exc:
        print(f"warning: failed to close {name}: {exc}", file=sys.stderr)


async def _run_probe(
    *,
    config: ProbeConfig,
    redis_client: Any,
) -> ProbeSummary:
    if openai is None:
        raise RuntimeError("The 'openai' package is required. Install the cookbook extras or 'openai'.")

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
    try:
        execute_semaphore = asyncio.Semaphore(config.max_active_jobs)
        executor = RateLimitedRetryExecutor(
            limiter,
            retry_policy=RetryPolicy(
                max_attempts=config.max_attempts,
                max_elapsed_seconds=config.busy_threshold_seconds,
                initial_backoff_seconds=config.initial_backoff_seconds,
                jitter_ratio=0.0,
                rate_limit_retry_to_front=True,
                rate_limit_retry_to_front_max_requeues=config.max_front_requeues,
                rate_limit_local_delay_seconds=config.rate_limit_local_delay_seconds,
            ),
            attempt_execution_gate=execute_semaphore,
        )

        def classify_exception(exc: BaseException, context: Any) -> RetryDecision:
            if context.request.provider_name == "openai" and _is_insufficient_quota_error(exc):
                return RetryDecision(
                    retryable=False,
                    user_code="insufficient_quota",
                    user_message="The OpenAI account does not have enough quota to serve this request.",
                )
            return default_exception_classifier(exc, context)

        run_dir = config.artifact_root
        raw_dir = run_dir / "raw_attempts"
        raw_dir.mkdir(parents=True, exist_ok=True)

        attempt_records: list[AttemptRecord] = []

        async def operation(client: Any, context: Any) -> dict[str, Any]:
            started_at = time.perf_counter()
            raw_path = raw_dir / f"{context.limiter_job_id}.json"
            try:
                raw_response = await client.responses.with_raw_response.create(
                    model=config.model,
                    input=config.prompt,
                    max_output_tokens=config.max_output_tokens,
                )
                payload = raw_response.parse()
                _write_text(raw_path, _serialize_payload(payload))
                headers = _headers_dict(raw_response.headers)
                interesting_headers = _interesting_headers(headers)
                duration_seconds = time.perf_counter() - started_at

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
                        status_code=getattr(raw_response, "status_code", 200),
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
            except Exception as exc:
                duration_seconds = time.perf_counter() - started_at
                payload = _exception_payload(exc)
                _write_text(raw_path, _serialize_payload(payload))
                headers = _headers_dict(getattr(getattr(exc, "response", None), "headers", None))
                interesting_headers = _interesting_headers(headers)
                error_type, error_code, error_message = _error_fields(payload)
                attempt_records.append(
                    AttemptRecord(
                        agent_index=int(context.base_job_id.rsplit("-", 1)[-1]),
                        base_job_id=context.base_job_id,
                        limiter_job_id=context.limiter_job_id,
                        attempt_number=context.attempt_number,
                        duration_seconds=duration_seconds,
                        status_code=_exception_status_code(exc),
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
                result = await executor.execute(
                    client,
                    operation,
                    request=request,
                    classify_exception=classify_exception,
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
                    error_type=_result_error_type(exc),
                    error_message=str(exc),
                )

        limits = httpx.Limits(
            max_connections=config.max_connections,
            max_keepalive_connections=0,
        )
        timeout = httpx.Timeout(config.request_timeout_seconds)
        started_at = time.perf_counter()
        client = openai.AsyncOpenAI(
            api_key=config.api_key,
            max_retries=0,
            timeout=timeout,
            http_client=httpx.AsyncClient(timeout=timeout, limits=limits, http2=False),
        )
        try:
            start_event = asyncio.Event()
            tasks = [
                asyncio.create_task(run_agent(agent_index, start_event, client))
                for agent_index in range(1, config.agent_count + 1)
            ]
            await asyncio.sleep(0)
            start_event.set()
            results = await asyncio.gather(*tasks)
        finally:
            await _best_effort_close(client, name="openai client")
        elapsed_seconds = time.perf_counter() - started_at

        status_code_counts = Counter(
            str(record.status_code)
            for record in attempt_records
            if record.status_code is not None
        )
        attempt_number_counts = Counter(str(record.attempt_number) for record in attempt_records)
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
            rate_limited_attempts=sum(
                1
                for record in attempt_records
                if record.status_code == 429 and record.error_code != "insufficient_quota"
            ),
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
            attempt_number_counts=dict(attempt_number_counts),
            attempt_status_code_counts=dict(status_code_counts),
            error_type_counts=dict(error_type_counts),
            interesting_header_name_counts=dict(header_name_counts),
            artifact_dir=str(run_dir),
        )

        _write_json(run_dir / "attempts.json", [asdict(record) for record in attempt_records])
        _write_json(run_dir / "agent_results.json", [asdict(result) for result in results])
        _write_json(run_dir / "summary.json", asdict(summary))
        _write_json(
            run_dir / "run_config.json",
            {
                "model": config.model,
                "agent_count": config.agent_count,
                "max_attempts": config.max_attempts,
                "initial_backoff_seconds": config.initial_backoff_seconds,
                "rate_limit_local_delay_seconds": config.rate_limit_local_delay_seconds,
                "initial_rpm": config.initial_rpm,
                "max_connections": config.max_connections,
                "max_active_jobs": config.max_active_jobs,
                "max_front_requeues": config.max_front_requeues,
                "busy_threshold_seconds": config.busy_threshold_seconds,
                "request_timeout_seconds": config.request_timeout_seconds,
                "estimated_tokens": config.estimated_tokens,
                "redis_url": config.redis_url,
                "artifact_root": str(config.artifact_root),
            },
        )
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
                    f"- Attempt number distribution: {json.dumps(summary.attempt_number_counts, sort_keys=True)}",
                    f"- Elapsed seconds: {summary.elapsed_seconds}",
                    f"- Status codes: {json.dumps(summary.attempt_status_code_counts, sort_keys=True)}",
                    f"- Error types: {json.dumps(summary.error_type_counts, sort_keys=True)}",
                    f"- Interesting headers: {json.dumps(summary.interesting_header_name_counts, sort_keys=True)}",
                ]
            ),
        )

        print(json.dumps(asdict(summary), indent=2))
        return summary
    finally:
        await _cleanup_limiter_namespace(limiter=limiter, redis_client=redis_client, namespace=namespace)


def _build_config(args: argparse.Namespace) -> ProbeConfig:
    dotenv = _read_dotenv(ROOT / ".env")
    _warn_on_env_override(dotenv, "OPENAI_API_KEY")
    _warn_on_env_override(dotenv, "OPENAI_MODEL")
    if args.agent_count <= 0:
        raise ValueError("--agent-count must be > 0")
    if args.max_output_tokens <= 0:
        raise ValueError("--max-output-tokens must be > 0")
    if args.request_timeout_seconds <= 0:
        raise ValueError("--request-timeout-seconds must be > 0")
    if args.busy_threshold_seconds <= 0:
        raise ValueError("--busy-threshold-seconds must be > 0")
    if args.max_attempts <= 0:
        raise ValueError("--max-attempts must be > 0")
    if args.initial_rpm <= 0:
        raise ValueError("--initial-rpm must be > 0")
    if args.max_connections <= 0:
        raise ValueError("--max-connections must be > 0")
    if args.max_active_jobs <= 0:
        raise ValueError("--max-active-jobs must be > 0")
    if args.max_front_requeues < 0:
        raise ValueError("--max-front-requeues must be >= 0")
    if args.initial_backoff_seconds < 0:
        raise ValueError("--initial-backoff-seconds must be >= 0")
    if args.rate_limit_local_delay_seconds < 0:
        raise ValueError("--rate-limit-local-delay-seconds must be >= 0")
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
        max_front_requeues=max(0, args.max_front_requeues),
        initial_backoff_seconds=max(0.0, args.initial_backoff_seconds),
        rate_limit_local_delay_seconds=max(0.0, args.rate_limit_local_delay_seconds),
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
    parser.add_argument("--max-front-requeues", type=int, default=DEFAULT_MAX_FRONT_REQUEUES)
    parser.add_argument("--initial-backoff-seconds", type=float, default=DEFAULT_INITIAL_BACKOFF_SECONDS)
    parser.add_argument(
        "--rate-limit-local-delay-seconds",
        type=float,
        default=DEFAULT_RATE_LIMIT_LOCAL_DELAY_SECONDS,
    )
    parser.add_argument("--redis-url", default=None)
    parser.add_argument("--output-dir", default=None)
    return parser


async def _main_async(args: argparse.Namespace) -> int:
    config = _build_config(args)
    config.artifact_root.mkdir(parents=True, exist_ok=True)
    redis_client = redis_asyncio.from_url(config.redis_url, decode_responses=True)
    try:
        await redis_client.ping()
        summary = await _run_probe(config=config, redis_client=redis_client)
        return 0 if summary.failed_count == 0 else 1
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