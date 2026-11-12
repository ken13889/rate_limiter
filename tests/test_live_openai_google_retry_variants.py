from __future__ import annotations

import asyncio
import hashlib
import importlib
import inspect
import json
import math
import os
import statistics
import sys
import time
import uuid
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

import essential_rate_limiter.retry as retry_executor_module
from essential_rate_limiter import (
    AdaptivePolicySettings,
    CompletionFeedback,
    DistributedRateLimiter,
    ModelLimits,
    RateLimitBackoffSettings,
    RateLimitedRequest,
    RateLimitedRetryExecutor,
    RedisLimiterSettings,
    RetryDecision,
    RetryPolicy,
    default_exception_classifier,
    default_result_feedback,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = ROOT / "cookbook" / "artifacts" / "live_openai_google_retry_variants"
DEFAULT_TOTAL_REQUESTS = 1000
DEFAULT_PROMPT = "Hi!"
DEFAULT_MAX_OUTPUT_TOKENS = 100
DEFAULT_REQUEST_TIMEOUT_SECONDS = 90.0
DEFAULT_SAMPLE_INTERVAL_SECONDS = 5.0
DEFAULT_INTER_SCENARIO_DELAY_SECONDS = 120.0
DEFAULT_TOTAL_WALL_CLOCK_SECONDS = 600.0
DEFAULT_SCENARIO_WALL_CLOCK_SECONDS = 240.0
DEFAULT_BUSY_THRESHOLD_SECONDS = 14_400.0
DEFAULT_MAX_ATTEMPTS = 12
DEFAULT_INITIAL_BACKOFF_SECONDS = 0.5
DEFAULT_FIXED_RPM = 100_000.0
DEFAULT_FIXED_TPM = 50_000_000.0
DEFAULT_FIXED_RPD = 10_000_000
DEFAULT_ADAPTIVE_INITIAL_RPM = 1000.0
RUN_LIVE_OPENAI_GOOGLE_RETRY_VARIANTS_TEST = (
    os.getenv("RUN_LIVE_OPENAI_GOOGLE_RETRY_VARIANTS_TEST", "").strip() == "1"
)
INTERESTING_HEADER_TOKENS = (
    "retry",
    "rate",
    "limit",
    "remaining",
    "reset",
    "quota",
    "used",
)

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(
        not RUN_LIVE_OPENAI_GOOGLE_RETRY_VARIANTS_TEST,
        reason=(
            "Set RUN_LIVE_OPENAI_GOOGLE_RETRY_VARIANTS_TEST=1 to run this"
            " billed live OpenAI+Google retry test."
        ),
    ),
]


@dataclass(frozen=True, slots=True)
class ProviderConfig:
    name: str
    provider_name: str
    model: str
    prompt: str
    max_output_tokens: int
    estimated_tokens: int
    operation_name: str
    request_count: int


@dataclass(frozen=True, slots=True)
class RunConfig:
    openai_api_key: str
    google_api_key: str
    redis_url: str
    artifact_root: Path
    total_requests: int
    request_timeout_seconds: float
    sample_interval_seconds: float
    inter_scenario_delay_seconds: float
    total_wall_clock_seconds: float
    per_scenario_wall_clock_seconds: float
    busy_threshold_seconds: float
    max_attempts: int
    initial_backoff_seconds: float
    fixed_limits: ModelLimits
    adaptive_initial_rpm: float
    openai: ProviderConfig
    google: ProviderConfig


@dataclass(frozen=True, slots=True)
class ScenarioConfig:
    name: str
    limits: ModelLimits
    settings: RedisLimiterSettings
    wall_clock_seconds: float


@dataclass(frozen=True, slots=True)
class AttemptRecord:
    scenario: str
    provider: str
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
    scenario: str
    provider: str
    agent_index: int
    base_job_id: str
    ok: bool
    attempts: int
    wall_clock_seconds: float
    final_total_tokens: int | None
    final_wait_hint_seconds: float | None
    error_type: str | None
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


def _env_text(dotenv: Mapping[str, str], *names: str, default: str | None = None) -> str | None:
    for name in names:
        value = dotenv.get(name)
        if value is not None and value.strip():
            return value.strip()
    for name in names:
        value = os.getenv(name)
        if value is not None and value.strip():
            return value.strip()
    return default


def _env_int(dotenv: Mapping[str, str], *names: str, default: int) -> int:
    value = _env_text(dotenv, *names)
    return default if value is None else int(value)


def _env_float(dotenv: Mapping[str, str], *names: str, default: float) -> float:
    value = _env_text(dotenv, *names)
    return default if value is None else float(value)


def _fingerprint_secret(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]


def _warn_on_env_override(dotenv: Mapping[str, str], name: str) -> None:
    dotenv_value = dotenv.get(name)
    env_value = os.getenv(name)
    if dotenv_value is None or env_value is None:
        return

    dotenv_text = dotenv_value.strip()
    env_text = env_value.strip()
    if not dotenv_text or not env_text or dotenv_text == env_text:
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


def _payload_to_data(payload: Any) -> Any:
    if payload is None or isinstance(payload, (dict, list, str, int, float, bool)):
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


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_jsonl_line(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True))
        handle.write("\n")


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _headers_dict(headers: Any) -> dict[str, str]:
    if headers is None:
        return {}
    items = getattr(headers, "items", None)
    if not callable(items):
        return {}
    return {str(key).lower(): str(value) for key, value in items()}


def _interesting_headers(headers: Mapping[str, str]) -> dict[str, str]:
    return {
        key: value
        for key, value in headers.items()
        if any(token in key for token in INTERESTING_HEADER_TOKENS)
    }


def _text_preview(text: str | None, limit: int = 160) -> str | None:
    if text is None:
        return None
    normalized = " ".join(text.split())
    if not normalized:
        return None
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 3] + "..."


def _safe_response_payload(response: Any) -> Any:
    if response is None:
        return None
    json_method = getattr(response, "json", None)
    if callable(json_method) and not inspect.iscoroutinefunction(json_method):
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
    for candidate in (getattr(exc, "status_code", None), getattr(exc, "code", None)):
        if isinstance(candidate, int):
            return candidate
    response = getattr(exc, "response", None)
    status_code = None if response is None else getattr(response, "status_code", None)
    return status_code if isinstance(status_code, int) else None


def _error_fields(payload: Any) -> tuple[str | None, str | None, str | None]:
    data = _payload_to_data(payload)
    if not isinstance(data, dict):
        return None, None, None
    if any(key in data for key in ("message", "type", "code")):
        error_type = data.get("type") if isinstance(data.get("type"), str) else None
        raw_code = data.get("code")
        error_code = str(raw_code) if raw_code is not None else None
        error_message = data.get("message") if isinstance(data.get("message"), str) else None
        if error_type is not None or error_code is not None or error_message is not None:
            return error_type, error_code, error_message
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


def _openai_success_fields(payload: Any) -> tuple[int | None, int | None, int | None, str | None]:
    data = _payload_to_data(payload)
    if not isinstance(data, dict):
        return None, None, None, None
    usage = data.get("usage")
    input_tokens = None
    output_tokens = None
    total_tokens = None
    if isinstance(usage, dict):
        input_tokens = (
            usage.get("input_tokens") if isinstance(usage.get("input_tokens"), int) else None
        )
        output_tokens = (
            usage.get("output_tokens") if isinstance(usage.get("output_tokens"), int) else None
        )
        total_tokens = (
            usage.get("total_tokens") if isinstance(usage.get("total_tokens"), int) else None
        )
        if total_tokens is None and input_tokens is not None and output_tokens is not None:
            total_tokens = input_tokens + output_tokens

    text = data.get("output_text") if isinstance(data.get("output_text"), str) else None
    if text is None:
        output = data.get("output")
        if isinstance(output, list):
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
            text = "".join(fragments) or None
    return input_tokens, output_tokens, total_tokens, text


def _gemini_success_fields(payload: Any) -> tuple[int | None, int | None, int | None, str | None]:
    data = _payload_to_data(payload)
    if not isinstance(data, dict):
        return None, None, None, None

    text_fragments: list[str] = []
    candidates = data.get("candidates")
    if isinstance(candidates, list) and candidates:
        first_candidate = candidates[0]
        if isinstance(first_candidate, dict):
            content = first_candidate.get("content")
            if isinstance(content, dict):
                parts = content.get("parts")
                if isinstance(parts, list):
                    for part in parts:
                        if not isinstance(part, dict):
                            continue
                        text = part.get("text")
                        if isinstance(text, str):
                            text_fragments.append(text)

    usage = data.get("usageMetadata")
    if not isinstance(usage, dict):
        usage = data.get("usage_metadata")
    input_tokens = None
    output_tokens = None
    total_tokens = None
    if isinstance(usage, dict):
        input_tokens = (
            usage.get("promptTokenCount")
            if isinstance(usage.get("promptTokenCount"), int)
            else None
        )
        if input_tokens is None and isinstance(usage.get("prompt_token_count"), int):
            input_tokens = usage.get("prompt_token_count")
        output_tokens = (
            usage.get("candidatesTokenCount")
            if isinstance(usage.get("candidatesTokenCount"), int)
            else None
        )
        if output_tokens is None and isinstance(usage.get("candidates_token_count"), int):
            output_tokens = usage.get("candidates_token_count")
        total_tokens = (
            usage.get("totalTokenCount") if isinstance(usage.get("totalTokenCount"), int) else None
        )
        if total_tokens is None and isinstance(usage.get("total_token_count"), int):
            total_tokens = usage.get("total_token_count")
        if total_tokens is None and input_tokens is not None and output_tokens is not None:
            total_tokens = input_tokens + output_tokens

    text = "".join(text_fragments).strip() or None
    return input_tokens, output_tokens, total_tokens, text


def _openai_success_wait_hint_seconds(headers: Mapping[str, str]) -> float | None:
    candidates: list[float] = []
    for name in ("retry-after", "x-ratelimit-reset-requests", "x-ratelimit-reset-tokens"):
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


def _average(values: list[float]) -> float | None:
    if not values:
        return None
    return float(statistics.fmean(values))


async def _delete_namespace(redis_client: Any, namespace: str) -> None:
    cursor = 0
    while True:
        cursor, keys = await redis_client.scan(cursor=cursor, match=f"{namespace}:*", count=100)
        if keys:
            await redis_client.delete(*keys)
        if cursor == 0:
            return


async def _best_effort_aclose(resource: Any) -> None:
    try:
        await resource.aclose()
    except Exception:
        return


async def _best_effort_close(resource: Any) -> None:
    close = getattr(resource, "close", None)
    if close is None:
        return
    try:
        result = close()
        if inspect.isawaitable(result):
            await result
    except Exception:
        return


def _result_feedback(
    result: dict[str, Any], context: Any, elapsed_seconds: float
) -> CompletionFeedback:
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


def _request_count_split(total_requests: int) -> tuple[int, int]:
    openai_requests = total_requests // 2
    google_requests = total_requests - openai_requests
    return openai_requests, google_requests


def _build_run_config(dotenv: Mapping[str, str]) -> RunConfig:
    _warn_on_env_override(dotenv, "OPENAI_API_KEY")
    _warn_on_env_override(dotenv, "OPENAI_MODEL")
    _warn_on_env_override(dotenv, "GOOGLE_API_KEY")
    _warn_on_env_override(dotenv, "GOOGLE_MODEL")

    openai_api_key = _env_text(dotenv, "OPENAI_API_KEY")
    if openai_api_key is None:
        pytest.fail("OPENAI_API_KEY was not found in .env or the environment")

    google_api_key = _env_text(dotenv, "GOOGLE_API_KEY")
    if google_api_key is None:
        pytest.fail("GOOGLE_API_KEY was not found in .env or the environment")

    raw_openai_model = _env_text(
        dotenv, "OPENAI_MODEL", "OPENAI_DEFAULT_MODEL", default="gpt-5-nano"
    )
    raw_google_model = _env_text(
        dotenv, "GOOGLE_MODEL", "GOOGLE_DEFAULT_MODEL", default="gemini-2.5-flash-lite"
    )
    redis_url = _env_text(
        dotenv, "TEST_REDIS_URL", "REDIS_URL", default="redis://127.0.0.1:6379/15"
    )

    if raw_openai_model is None or raw_google_model is None or redis_url is None:
        pytest.fail("Required live test configuration is missing from .env or the environment")

    total_requests = _env_int(
        dotenv,
        "LIVE_OPENAI_GOOGLE_RETRY_VARIANTS_TOTAL_REQUESTS",
        default=DEFAULT_TOTAL_REQUESTS,
    )
    max_output_tokens = _env_int(
        dotenv,
        "LIVE_OPENAI_GOOGLE_RETRY_VARIANTS_MAX_OUTPUT_TOKENS",
        default=DEFAULT_MAX_OUTPUT_TOKENS,
    )
    prompt = _env_text(
        dotenv,
        "LIVE_OPENAI_GOOGLE_RETRY_VARIANTS_PROMPT",
        default=DEFAULT_PROMPT,
    )
    request_timeout_seconds = _env_float(
        dotenv,
        "LIVE_OPENAI_GOOGLE_RETRY_VARIANTS_REQUEST_TIMEOUT_SECONDS",
        default=DEFAULT_REQUEST_TIMEOUT_SECONDS,
    )
    sample_interval_seconds = _env_float(
        dotenv,
        "LIVE_OPENAI_GOOGLE_RETRY_VARIANTS_SAMPLE_INTERVAL_SECONDS",
        default=DEFAULT_SAMPLE_INTERVAL_SECONDS,
    )
    inter_scenario_delay_seconds = _env_float(
        dotenv,
        "LIVE_OPENAI_GOOGLE_RETRY_VARIANTS_INTER_SCENARIO_DELAY_SECONDS",
        default=DEFAULT_INTER_SCENARIO_DELAY_SECONDS,
    )
    total_wall_clock_seconds = _env_float(
        dotenv,
        "LIVE_OPENAI_GOOGLE_RETRY_VARIANTS_TOTAL_WALL_CLOCK_SECONDS",
        default=DEFAULT_TOTAL_WALL_CLOCK_SECONDS,
    )
    per_scenario_wall_clock_seconds = _env_float(
        dotenv,
        "LIVE_OPENAI_GOOGLE_RETRY_VARIANTS_PER_SCENARIO_WALL_CLOCK_SECONDS",
        default=DEFAULT_SCENARIO_WALL_CLOCK_SECONDS,
    )
    busy_threshold_seconds = _env_float(
        dotenv,
        "LIVE_OPENAI_GOOGLE_RETRY_VARIANTS_BUSY_THRESHOLD_SECONDS",
        default=DEFAULT_BUSY_THRESHOLD_SECONDS,
    )
    max_attempts = _env_int(
        dotenv,
        "LIVE_OPENAI_GOOGLE_RETRY_VARIANTS_MAX_ATTEMPTS",
        default=DEFAULT_MAX_ATTEMPTS,
    )
    initial_backoff_seconds = _env_float(
        dotenv,
        "LIVE_OPENAI_GOOGLE_RETRY_VARIANTS_INITIAL_BACKOFF_SECONDS",
        default=DEFAULT_INITIAL_BACKOFF_SECONDS,
    )
    fixed_rpm = _env_float(
        dotenv, "LIVE_OPENAI_GOOGLE_RETRY_VARIANTS_FIXED_RPM", default=DEFAULT_FIXED_RPM
    )
    fixed_tpm = _env_float(
        dotenv, "LIVE_OPENAI_GOOGLE_RETRY_VARIANTS_FIXED_TPM", default=DEFAULT_FIXED_TPM
    )
    fixed_rpd = _env_int(
        dotenv, "LIVE_OPENAI_GOOGLE_RETRY_VARIANTS_FIXED_RPD", default=DEFAULT_FIXED_RPD
    )
    adaptive_initial_rpm = _env_float(
        dotenv,
        "LIVE_OPENAI_GOOGLE_RETRY_VARIANTS_ADAPTIVE_INITIAL_RPM",
        default=DEFAULT_ADAPTIVE_INITIAL_RPM,
    )

    configured_output_root = _env_text(dotenv, "LIVE_OPENAI_GOOGLE_RETRY_VARIANTS_ARTIFACT_DIR")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    artifact_root = (
        Path(configured_output_root)
        if configured_output_root is not None
        else DEFAULT_OUTPUT_ROOT / timestamp
    )
    if not artifact_root.is_absolute():
        artifact_root = ROOT / artifact_root

    openai_requests, google_requests = _request_count_split(total_requests)
    openai_model = _strip_provider_prefix(raw_openai_model)
    google_model = _strip_provider_prefix(raw_google_model)

    return RunConfig(
        openai_api_key=openai_api_key,
        google_api_key=google_api_key,
        redis_url=redis_url,
        artifact_root=artifact_root,
        total_requests=total_requests,
        request_timeout_seconds=request_timeout_seconds,
        sample_interval_seconds=sample_interval_seconds,
        inter_scenario_delay_seconds=inter_scenario_delay_seconds,
        total_wall_clock_seconds=total_wall_clock_seconds,
        per_scenario_wall_clock_seconds=per_scenario_wall_clock_seconds,
        busy_threshold_seconds=busy_threshold_seconds,
        max_attempts=max_attempts,
        initial_backoff_seconds=initial_backoff_seconds,
        fixed_limits=ModelLimits(rpm=fixed_rpm, tpm=fixed_tpm, rpd=fixed_rpd),
        adaptive_initial_rpm=adaptive_initial_rpm,
        openai=ProviderConfig(
            name="openai",
            provider_name="openai",
            model=openai_model,
            prompt=prompt or DEFAULT_PROMPT,
            max_output_tokens=max_output_tokens,
            estimated_tokens=_estimate_total_tokens(prompt or DEFAULT_PROMPT, max_output_tokens),
            operation_name="responses.create",
            request_count=openai_requests,
        ),
        google=ProviderConfig(
            name="google",
            provider_name="google",
            model=google_model,
            prompt=prompt or DEFAULT_PROMPT,
            max_output_tokens=max_output_tokens,
            estimated_tokens=_estimate_total_tokens(prompt or DEFAULT_PROMPT, max_output_tokens),
            operation_name="models.generate_content",
            request_count=google_requests,
        ),
    )


def _build_scenarios(config: RunConfig) -> list[ScenarioConfig]:
    fixed_settings = RedisLimiterSettings(
        busy_threshold_seconds=config.busy_threshold_seconds,
        rate_limit_backoff=RateLimitBackoffSettings(
            enabled=True,
            base_seconds=config.initial_backoff_seconds,
            max_seconds=30.0,
            multiplier=2.0,
            decay_step_seconds=60.0,
        ),
    )
    adaptive_settings = RedisLimiterSettings(
        busy_threshold_seconds=config.busy_threshold_seconds,
        adaptive_policy=AdaptivePolicySettings(
            initial_rpm=config.adaptive_initial_rpm,
            min_rpm=1.0,
            max_rpm=max(config.adaptive_initial_rpm, 1500.0),
            cooldown_after_rate_limit_seconds=1.0,
            min_successes_per_window=1,
            min_window_tokens=1,
        ),
        rate_limit_backoff=RateLimitBackoffSettings(
            enabled=True,
            base_seconds=config.initial_backoff_seconds,
            max_seconds=30.0,
            multiplier=2.0,
            decay_step_seconds=60.0,
        ),
    )
    return [
        ScenarioConfig(
            name="fixed-high-limits",
            limits=config.fixed_limits,
            settings=fixed_settings,
            wall_clock_seconds=config.per_scenario_wall_clock_seconds,
        ),
        ScenarioConfig(
            name="adaptive-initrpm-1000",
            limits=ModelLimits(),
            settings=adaptive_settings,
            wall_clock_seconds=config.per_scenario_wall_clock_seconds,
        ),
    ]


def _status_snapshot(
    *,
    scenario: ScenarioConfig,
    config: RunConfig,
    started_at: float,
    attempt_records: list[AttemptRecord],
    agent_results: list[AgentResult],
    provider_snapshots: dict[str, dict[str, Any] | None],
) -> dict[str, Any]:
    attempt_records_view = list(attempt_records)
    agent_results_view = list(agent_results)
    total_completed = len(agent_results_view)
    provider_status: dict[str, Any] = {}
    for provider in (config.openai, config.google):
        provider_attempts = [
            record for record in attempt_records_view if record.provider == provider.name
        ]
        provider_results = [
            result for result in agent_results_view if result.provider == provider.name
        ]
        jobs_without_attempts = sum(1 for result in provider_results if result.attempts == 0)
        provider_status[provider.name] = {
            "requests_total": provider.request_count,
            "requests_completed": len(provider_results),
            "requests_pending": max(0, provider.request_count - len(provider_results)),
            "request_successes": sum(1 for result in provider_results if result.ok),
            "request_failures": sum(1 for result in provider_results if not result.ok),
            "jobs_without_attempts": jobs_without_attempts,
            "attempts_recorded": len(provider_attempts),
            "rate_limited_attempts": sum(
                1 for record in provider_attempts if record.status_code == 429
            ),
            "retry_hint_attempts": sum(
                1 for record in provider_attempts if record.retry_after_seconds is not None
            ),
            "attempt_status_counts": dict(
                Counter(
                    str(record.status_code)
                    for record in provider_attempts
                    if record.status_code is not None
                )
            ),
            "error_type_counts": dict(
                Counter(
                    record.error_type
                    for record in provider_attempts
                    if record.error_type is not None
                )
            ),
            "job_error_type_counts": dict(
                Counter(
                    result.error_type
                    for result in provider_results
                    if result.error_type is not None
                )
            ),
            "snapshot": provider_snapshots.get(provider.name),
        }

    return {
        "scenario": scenario.name,
        "elapsed_seconds": time.perf_counter() - started_at,
        "total_requests": config.total_requests,
        "requests_completed": total_completed,
        "requests_pending": max(0, config.total_requests - total_completed),
        "providers": provider_status,
    }


async def _status_sampler(
    *,
    limiter: DistributedRateLimiter,
    scenario: ScenarioConfig,
    config: RunConfig,
    run_dir: Path,
    started_at: float,
    attempt_records: list[AttemptRecord],
    agent_results: list[AgentResult],
    stop_event: asyncio.Event,
) -> None:
    latest_status_path = run_dir / "status_latest.json"
    status_samples_path = run_dir / "status_samples.jsonl"
    while True:
        provider_snapshots: dict[str, dict[str, Any] | None] = {}
        for provider in (config.openai, config.google):
            try:
                provider_snapshots[provider.name] = asdict(
                    await limiter.snapshot(model=provider.model)
                )
            except Exception as exc:
                provider_snapshots[provider.name] = {"snapshot_error": type(exc).__name__}

        payload = _status_snapshot(
            scenario=scenario,
            config=config,
            started_at=started_at,
            attempt_records=attempt_records,
            agent_results=agent_results,
            provider_snapshots=provider_snapshots,
        )
        _write_json(latest_status_path, payload)
        _write_jsonl_line(status_samples_path, payload)

        if stop_event.is_set():
            return
        await asyncio.sleep(config.sample_interval_seconds)


def _classify_exception(exc: BaseException, context: Any) -> RetryDecision:
    if context.request.provider_name == "openai" and _is_insufficient_quota_error(exc):
        return RetryDecision(
            retryable=False,
            user_code="insufficient_quota",
            user_message="The OpenAI account does not have enough quota to serve this request.",
        )
    return default_exception_classifier(exc, context)


async def _run_scenario(
    *,
    config: RunConfig,
    scenario: ScenarioConfig,
    redis_client: Any,
    openai_module: Any,
    genai_module: Any,
    genai_types: Any,
    run_dir: Path,
) -> dict[str, Any]:
    namespace = f"erl-live-openai-google-{scenario.name}-{uuid.uuid4().hex}"
    settings = RedisLimiterSettings(
        namespace=namespace,
        busy_threshold_seconds=scenario.settings.busy_threshold_seconds,
        adaptive_policy=scenario.settings.adaptive_policy,
        rate_limit_backoff=scenario.settings.rate_limit_backoff,
    )
    limiter = DistributedRateLimiter.redis_from_url(config.redis_url, settings=settings)
    executor = RateLimitedRetryExecutor(
        limiter,
        retry_policy=RetryPolicy(
            max_attempts=config.max_attempts,
            max_elapsed_seconds=scenario.wall_clock_seconds,
            initial_backoff_seconds=config.initial_backoff_seconds,
            jitter_ratio=0.0,
            rate_limit_retry_to_front=True,
            rate_limit_retry_to_front_max_requeues=1,
            rate_limit_local_delay_seconds=0.25,
        ),
    )
    openai_client = openai_module.AsyncOpenAI(
        api_key=config.openai_api_key,
        max_retries=0,
        timeout=config.request_timeout_seconds,
    )
    google_owner = genai_module.Client(
        api_key=config.google_api_key,
        http_options=genai_types.HttpOptions(apiVersion="v1beta"),
    )
    google_client = google_owner.aio

    attempt_records: list[AttemptRecord] = []
    agent_results: list[AgentResult] = []
    raw_attempt_dirs = {
        config.openai.name: run_dir / config.openai.name / "raw_attempts",
        config.google.name: run_dir / config.google.name / "raw_attempts",
    }
    for raw_attempt_dir in raw_attempt_dirs.values():
        raw_attempt_dir.mkdir(parents=True, exist_ok=True)

    clients = {
        config.openai.name: openai_client,
        config.google.name: google_client,
    }

    started_at = time.perf_counter()
    stop_event = asyncio.Event()
    sampler_task = asyncio.create_task(
        _status_sampler(
            limiter=limiter,
            scenario=scenario,
            config=config,
            run_dir=run_dir,
            started_at=started_at,
            attempt_records=attempt_records,
            agent_results=agent_results,
            stop_event=stop_event,
        )
    )

    async def openai_operation(client: Any, context: Any) -> dict[str, Any]:
        raw_path = raw_attempt_dirs[config.openai.name] / f"{context.limiter_job_id}.json"
        operation_started_at = time.perf_counter()
        try:
            raw_response = await client.responses.with_raw_response.create(
                model=config.openai.model,
                input=config.openai.prompt,
                max_output_tokens=config.openai.max_output_tokens,
            )
            payload = raw_response.parse()
            _write_text(raw_path, _serialize_payload(payload))
            headers = _headers_dict(raw_response.headers)
            duration_seconds = time.perf_counter() - operation_started_at
            input_tokens, output_tokens, total_tokens, text = _openai_success_fields(payload)
            success_wait_hint_seconds = _openai_success_wait_hint_seconds(headers)
            attempt_records.append(
                AttemptRecord(
                    scenario=scenario.name,
                    provider=config.openai.name,
                    agent_index=int(context.base_job_id.rsplit("-", 1)[-1]),
                    base_job_id=context.base_job_id,
                    limiter_job_id=context.limiter_job_id,
                    attempt_number=context.attempt_number,
                    duration_seconds=duration_seconds,
                    status_code=getattr(raw_response, "status_code", 200),
                    ok=True,
                    retry_after_seconds=None,
                    success_wait_hint_seconds=success_wait_hint_seconds,
                    response_headers=headers,
                    interesting_headers=_interesting_headers(headers),
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    total_tokens=total_tokens,
                    text_preview=_text_preview(text),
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
                "success_wait_hint_seconds": success_wait_hint_seconds,
                "provider_elapsed_seconds": duration_seconds,
            }
        except Exception as exc:
            duration_seconds = time.perf_counter() - operation_started_at
            payload = _exception_payload(exc)
            _write_text(raw_path, _serialize_payload(payload))
            headers = _headers_dict(getattr(getattr(exc, "response", None), "headers", None))
            error_type, error_code, error_message = _error_fields(payload)
            attempt_records.append(
                AttemptRecord(
                    scenario=scenario.name,
                    provider=config.openai.name,
                    agent_index=int(context.base_job_id.rsplit("-", 1)[-1]),
                    base_job_id=context.base_job_id,
                    limiter_job_id=context.limiter_job_id,
                    attempt_number=context.attempt_number,
                    duration_seconds=duration_seconds,
                    status_code=_exception_status_code(exc),
                    ok=False,
                    retry_after_seconds=retry_executor_module._extract_rate_limit_retry_after_seconds(
                        exc
                    ),
                    success_wait_hint_seconds=None,
                    response_headers=headers,
                    interesting_headers=_interesting_headers(headers),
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

    async def google_operation(client: Any, context: Any) -> dict[str, Any]:
        raw_path = raw_attempt_dirs[config.google.name] / f"{context.limiter_job_id}.json"
        operation_started_at = time.perf_counter()
        try:
            response = await client.models.generate_content(
                model=config.google.model,
                contents=config.google.prompt,
                config=genai_types.GenerateContentConfig(
                    maxOutputTokens=config.google.max_output_tokens,
                    temperature=0,
                ),
            )
            _write_text(raw_path, _serialize_payload(response))
            duration_seconds = time.perf_counter() - operation_started_at
            response_data = _payload_to_data(response)
            headers: dict[str, str] = {}
            if isinstance(response_data, dict):
                sdk_http_response = response_data.get("sdk_http_response")
                if isinstance(sdk_http_response, dict):
                    headers = _headers_dict(sdk_http_response.get("headers"))
            input_tokens, output_tokens, total_tokens, text = _gemini_success_fields(response)
            attempt_records.append(
                AttemptRecord(
                    scenario=scenario.name,
                    provider=config.google.name,
                    agent_index=int(context.base_job_id.rsplit("-", 1)[-1]),
                    base_job_id=context.base_job_id,
                    limiter_job_id=context.limiter_job_id,
                    attempt_number=context.attempt_number,
                    duration_seconds=duration_seconds,
                    status_code=200,
                    ok=True,
                    retry_after_seconds=None,
                    success_wait_hint_seconds=None,
                    response_headers=headers,
                    interesting_headers=_interesting_headers(headers),
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    total_tokens=total_tokens,
                    text_preview=_text_preview(text),
                    error_type=None,
                    error_code=None,
                    error_message=None,
                    raw_body_file=str(raw_path),
                )
            )
            return {
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
                "provider_elapsed_seconds": duration_seconds,
            }
        except Exception as exc:
            duration_seconds = time.perf_counter() - operation_started_at
            payload = _exception_payload(exc)
            _write_text(raw_path, _serialize_payload(payload))
            headers = _headers_dict(getattr(getattr(exc, "response", None), "headers", None))
            error_type, error_code, error_message = _error_fields(payload)
            attempt_records.append(
                AttemptRecord(
                    scenario=scenario.name,
                    provider=config.google.name,
                    agent_index=int(context.base_job_id.rsplit("-", 1)[-1]),
                    base_job_id=context.base_job_id,
                    limiter_job_id=context.limiter_job_id,
                    attempt_number=context.attempt_number,
                    duration_seconds=duration_seconds,
                    status_code=_exception_status_code(exc),
                    ok=False,
                    retry_after_seconds=retry_executor_module._extract_rate_limit_retry_after_seconds(
                        exc
                    ),
                    success_wait_hint_seconds=None,
                    response_headers=headers,
                    interesting_headers=_interesting_headers(headers),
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

    operations = {
        config.openai.name: openai_operation,
        config.google.name: google_operation,
    }

    async def run_agent(
        provider: ProviderConfig, agent_index: int, start_event: asyncio.Event
    ) -> AgentResult:
        base_job_id = f"{provider.name}-agent-{agent_index:04d}"
        request = RateLimitedRequest(
            provider_name=provider.provider_name,
            model=provider.model,
            limits=scenario.limits,
            estimated_tokens=provider.estimated_tokens,
            operation_name=provider.operation_name,
            busy_threshold_seconds=config.busy_threshold_seconds,
            job_id=base_job_id,
        )
        await start_event.wait()
        submitted_at = time.perf_counter()
        try:
            result = await executor.execute(
                clients[provider.name],
                operations[provider.name],
                request=request,
                classify_exception=_classify_exception,
                result_feedback=_result_feedback,
            )
            attempts = max(
                (
                    record.attempt_number
                    for record in attempt_records
                    if record.base_job_id == base_job_id
                ),
                default=0,
            )
            return AgentResult(
                scenario=scenario.name,
                provider=provider.name,
                agent_index=agent_index,
                base_job_id=base_job_id,
                ok=True,
                attempts=attempts,
                wall_clock_seconds=time.perf_counter() - submitted_at,
                final_total_tokens=result.get("total_tokens"),
                final_wait_hint_seconds=result.get("success_wait_hint_seconds"),
                error_type=None,
                error_message=None,
            )
        except asyncio.CancelledError:
            attempts = max(
                (
                    record.attempt_number
                    for record in attempt_records
                    if record.base_job_id == base_job_id
                ),
                default=0,
            )
            return AgentResult(
                scenario=scenario.name,
                provider=provider.name,
                agent_index=agent_index,
                base_job_id=base_job_id,
                ok=False,
                attempts=attempts,
                wall_clock_seconds=time.perf_counter() - submitted_at,
                final_total_tokens=None,
                final_wait_hint_seconds=None,
                error_type="ScenarioTimeout",
                error_message=(
                    f"Cancelled after {scenario.wall_clock_seconds:.1f}s scenario deadline."
                ),
            )
        except Exception as exc:
            attempts = max(
                (
                    record.attempt_number
                    for record in attempt_records
                    if record.base_job_id == base_job_id
                ),
                default=0,
            )
            return AgentResult(
                scenario=scenario.name,
                provider=provider.name,
                agent_index=agent_index,
                base_job_id=base_job_id,
                ok=False,
                attempts=attempts,
                wall_clock_seconds=time.perf_counter() - submitted_at,
                final_total_tokens=None,
                final_wait_hint_seconds=None,
                error_type=type(exc).__name__,
                error_message=str(exc),
            )

    start_event = asyncio.Event()
    tasks: list[asyncio.Task[AgentResult]] = []
    for provider in (config.openai, config.google):
        for agent_index in range(1, provider.request_count + 1):
            tasks.append(asyncio.create_task(run_agent(provider, agent_index, start_event)))

    try:
        await asyncio.sleep(0)
        start_event.set()
        done, pending = await asyncio.wait(tasks, timeout=scenario.wall_clock_seconds)
        timed_out = bool(pending)
        for task in pending:
            task.cancel()
        if pending:
            done_after_cancel, _ = await asyncio.wait(pending, timeout=30.0)
            done |= done_after_cancel

        for task in done:
            try:
                agent_results.append(task.result())
            except asyncio.CancelledError:
                continue

        elapsed_seconds = time.perf_counter() - started_at
        final_snapshots: dict[str, dict[str, Any] | None] = {}
        for provider in (config.openai, config.google):
            try:
                final_snapshots[provider.name] = asdict(
                    await limiter.snapshot(model=provider.model)
                )
            except Exception:
                final_snapshots[provider.name] = None

        summary = {
            "scenario": scenario.name,
            "namespace": namespace,
            "limits": asdict(scenario.limits),
            "wall_clock_seconds": elapsed_seconds,
            "scenario_timeout_seconds": scenario.wall_clock_seconds,
            "timed_out": timed_out,
            "providers": {},
            "final_snapshots": final_snapshots,
        }

        for provider in (config.openai, config.google):
            provider_attempts = [
                record for record in attempt_records if record.provider == provider.name
            ]
            provider_results = [
                result for result in agent_results if result.provider == provider.name
            ]
            jobs_without_attempts = sum(1 for result in provider_results if result.attempts == 0)
            total_tokens = [
                float(result.final_total_tokens)
                for result in provider_results
                if result.final_total_tokens is not None
            ]
            wall_clock_values = [result.wall_clock_seconds for result in provider_results]
            summary["providers"][provider.name] = {
                "request_count": provider.request_count,
                "completed_jobs": len(provider_results),
                "success_count": sum(1 for result in provider_results if result.ok),
                "failed_count": sum(1 for result in provider_results if not result.ok),
                "jobs_without_attempts": jobs_without_attempts,
                "total_attempts": len(provider_attempts),
                "rate_limited_attempts": sum(
                    1 for record in provider_attempts if record.status_code == 429
                ),
                "retry_hint_count": sum(
                    1 for record in provider_attempts if record.retry_after_seconds is not None
                ),
                "average_attempts_per_job": (
                    float(statistics.fmean([float(result.attempts) for result in provider_results]))
                    if provider_results
                    else 0.0
                ),
                "max_attempts_per_job": max(
                    (result.attempts for result in provider_results), default=0
                ),
                "average_wall_clock_seconds": _average(wall_clock_values),
                "average_total_tokens": _average(total_tokens),
                "status_code_counts": dict(
                    Counter(
                        str(record.status_code)
                        for record in provider_attempts
                        if record.status_code is not None
                    )
                ),
                "error_type_counts": dict(
                    Counter(
                        record.error_type
                        for record in provider_attempts
                        if record.error_type is not None
                    )
                ),
                "job_error_type_counts": dict(
                    Counter(
                        result.error_type
                        for result in provider_results
                        if result.error_type is not None
                    )
                ),
            }

        _write_json(run_dir / "attempts.json", [asdict(record) for record in attempt_records])
        _write_json(run_dir / "agent_results.json", [asdict(result) for result in agent_results])
        _write_json(run_dir / "summary.json", summary)
        return summary
    finally:
        stop_event.set()
        try:
            await asyncio.wait_for(
                sampler_task, timeout=max(10.0, config.sample_interval_seconds * 2)
            )
        except Exception:
            sampler_task.cancel()
        await _best_effort_close(openai_client)
        await _best_effort_aclose(google_owner.aio)
        try:
            await limiter.aclose()
        finally:
            await _delete_namespace(redis_client, namespace)


@pytest.mark.timeout(720)
async def test_live_openai_google_retry_variants_fixed_then_adaptive() -> None:
    openai_module = pytest.importorskip("openai")
    pytest.importorskip("redis.asyncio")
    genai_module = pytest.importorskip("google.genai")
    genai_types = importlib.import_module("google.genai.types")

    dotenv = _read_dotenv(ROOT / ".env")
    config = _build_run_config(dotenv)
    config.artifact_root.mkdir(parents=True, exist_ok=True)

    redis_asyncio = importlib.import_module("redis.asyncio")
    redis_client = redis_asyncio.from_url(config.redis_url, decode_responses=True)
    try:
        try:
            await redis_client.ping()
        except Exception as exc:
            pytest.skip(f"Redis not available at {config.redis_url}: {exc}")

        scenarios = _build_scenarios(config)
        overall_started_at = time.perf_counter()
        run_summary = {
            "started_at": datetime.now(timezone.utc).isoformat(),
            "artifact_root": str(config.artifact_root),
            "total_requests": config.total_requests,
            "per_provider_request_counts": {
                config.openai.name: config.openai.request_count,
                config.google.name: config.google.request_count,
            },
            "prompt": config.openai.prompt,
            "max_output_tokens": config.openai.max_output_tokens,
            "request_timeout_seconds": config.request_timeout_seconds,
            "sample_interval_seconds": config.sample_interval_seconds,
            "inter_scenario_delay_seconds": config.inter_scenario_delay_seconds,
            "total_wall_clock_seconds": config.total_wall_clock_seconds,
            "per_scenario_wall_clock_seconds": config.per_scenario_wall_clock_seconds,
            "scenarios": [],
        }
        _write_json(config.artifact_root / "run_config.json", run_summary)

        for scenario_index, scenario in enumerate(scenarios):
            elapsed_before_scenario = time.perf_counter() - overall_started_at
            remaining_global_seconds = config.total_wall_clock_seconds - elapsed_before_scenario
            if remaining_global_seconds <= 5.0:
                pytest.fail("Global live-test wall clock expired before all scenarios could run")

            scenario_wall_clock_seconds = min(scenario.wall_clock_seconds, remaining_global_seconds)
            bounded_scenario = ScenarioConfig(
                name=scenario.name,
                limits=scenario.limits,
                settings=scenario.settings,
                wall_clock_seconds=scenario_wall_clock_seconds,
            )
            scenario_run_dir = config.artifact_root / bounded_scenario.name
            scenario_run_dir.mkdir(parents=True, exist_ok=True)
            summary = await _run_scenario(
                config=config,
                scenario=bounded_scenario,
                redis_client=redis_client,
                openai_module=openai_module,
                genai_module=genai_module,
                genai_types=genai_types,
                run_dir=scenario_run_dir,
            )
            run_summary["scenarios"].append(summary)
            _write_json(config.artifact_root / "run_config.json", run_summary)

            if scenario_index < len(scenarios) - 1:
                await asyncio.sleep(config.inter_scenario_delay_seconds)

        run_summary["finished_at"] = datetime.now(timezone.utc).isoformat()
        run_summary["elapsed_seconds"] = time.perf_counter() - overall_started_at
        _write_json(config.artifact_root / "overall_summary.json", run_summary)

        assert len(run_summary["scenarios"]) == 2
        for scenario_summary in run_summary["scenarios"]:
            assert scenario_summary["providers"][config.openai.name]["total_attempts"] > 0
            assert scenario_summary["providers"][config.google.name]["total_attempts"] > 0
            assert (
                config.artifact_root / scenario_summary["scenario"] / "status_latest.json"
            ).exists()
            assert (
                config.artifact_root / scenario_summary["scenario"] / "status_samples.jsonl"
            ).exists()
            assert (config.artifact_root / scenario_summary["scenario"] / "summary.json").exists()
    finally:
        await redis_client.aclose()
