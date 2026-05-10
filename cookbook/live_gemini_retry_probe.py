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
)
import essential_rate_limiter_retry.executor as retry_executor_module  # noqa: E402

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com"
DEFAULT_OUTPUT_ROOT = ROOT / "cookbook" / "artifacts" / "live_gemini_retry"
DEFAULT_AGENT_COUNT = 20
DEFAULT_PROMPT = "hi"
DEFAULT_MAX_OUTPUT_TOKENS = 16
DEFAULT_REQUEST_TIMEOUT_SECONDS = 90.0
DEFAULT_BUSY_THRESHOLD_SECONDS = 3600.0
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_INITIAL_RPM = 60.0
DEFAULT_MAX_CONNECTIONS = 64
DEFAULT_MAX_ACTIVE_JOBS = 64
DEFAULT_MAX_FRONT_REQUEUES = 1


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
    initial_rpm: float
    max_connections: int
    max_active_jobs: int
    max_front_requeues: int
    artifact_root: Path


@dataclass(frozen=True, slots=True)
class ScenarioSpec:
    name: str
    limits: ModelLimits
    settings: RedisLimiterSettings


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
    response_headers: dict[str, str]
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    text_preview: str | None
    error_type: str | None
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
    error_type: str | None
    error_message: str | None


@dataclass(frozen=True, slots=True)
class ScenarioSummary:
    scenario: str
    model: str
    request_count: int
    success_count: int
    failed_count: int
    total_attempts: int
    rate_limited_attempts: int
    retry_hint_count: int
    max_attempts_per_job: int
    average_attempts_per_job: float
    average_wall_clock_seconds: float | None
    p95_wall_clock_seconds: float | None
    attempt_status_code_counts: dict[str, int]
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


def _safe_json(response: httpx.Response) -> Any:
    try:
        return response.json()
    except Exception:
        return {"raw_text": response.text}


def _serialize_body(payload: Any) -> str:
    if isinstance(payload, (dict, list)):
        return json.dumps(payload, indent=2)
    return str(payload)


def _gemini_success_fields(payload: Any) -> tuple[int | None, int | None, int | None, str | None]:
    if not isinstance(payload, dict):
        return None, None, None, None

    text_fragments: list[str] = []
    candidates = payload.get("candidates")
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

    usage = payload.get("usageMetadata")
    input_tokens = None
    output_tokens = None
    total_tokens = None
    if isinstance(usage, dict):
        input_tokens = usage.get("promptTokenCount") if isinstance(usage.get("promptTokenCount"), int) else None
        output_tokens = usage.get("candidatesTokenCount") if isinstance(usage.get("candidatesTokenCount"), int) else None
        total_tokens = usage.get("totalTokenCount") if isinstance(usage.get("totalTokenCount"), int) else None
        if total_tokens is None and input_tokens is not None and output_tokens is not None:
            total_tokens = input_tokens + output_tokens

    text = "".join(text_fragments).strip() or None
    return input_tokens, output_tokens, total_tokens, text


def _text_preview(text: str | None, limit: int = 160) -> str | None:
    if text is None:
        return None
    normalized = " ".join(text.split())
    if not normalized:
        return None
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 3] + "..."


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


def _scenario_specs(config: ProbeConfig) -> list[ScenarioSpec]:
    return [
        ScenarioSpec(
            name="adaptive",
            limits=ModelLimits(),
            settings=RedisLimiterSettings(
                namespace="placeholder-adaptive",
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
            ),
        ),
        ScenarioSpec(
            name="high_rpm",
            limits=ModelLimits(rpm=1_000.0, tpm=1_000_000.0),
            settings=RedisLimiterSettings(
                namespace="placeholder-high-rpm",
                busy_threshold_seconds=config.busy_threshold_seconds,
                adaptive_policy=AdaptivePolicySettings(
                    cooldown_after_rate_limit_seconds=1.0,
                ),
                rate_limit_backoff=RateLimitBackoffSettings(
                    enabled=True,
                    base_seconds=0.1,
                    max_seconds=1.0,
                    multiplier=2.0,
                    decay_step_seconds=30.0,
                ),
            ),
        ),
    ]


async def _run_scenario(
    *,
    config: ProbeConfig,
    scenario: ScenarioSpec,
    redis_client: Any,
) -> ScenarioSummary:
    namespace = f"erl-live-gemini-retry-{scenario.name}-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{os.getpid()}"
    settings = RedisLimiterSettings(
        namespace=namespace,
        busy_threshold_seconds=scenario.settings.busy_threshold_seconds,
        queued_lease_seconds=scenario.settings.queued_lease_seconds,
        running_lease_seconds=scenario.settings.running_lease_seconds,
        heartbeat_interval_seconds=scenario.settings.heartbeat_interval_seconds,
        min_poll_seconds=scenario.settings.min_poll_seconds,
        max_poll_seconds=scenario.settings.max_poll_seconds,
        reaper_batch_size=scenario.settings.reaper_batch_size,
        adaptive_policy=scenario.settings.adaptive_policy,
        rate_limit_backoff=scenario.settings.rate_limit_backoff,
    )
    limiter = DistributedRateLimiter.redis_from_url(config.redis_url, settings=settings)
    try:
        execute_semaphore = asyncio.Semaphore(config.max_active_jobs)
        executor = RateLimitedRetryExecutor(
            limiter,
            retry_policy=RetryPolicy(
                max_attempts=DEFAULT_MAX_ATTEMPTS,
                max_elapsed_seconds=config.busy_threshold_seconds,
                initial_backoff_seconds=0.0,
                jitter_ratio=0.0,
                rate_limit_retry_to_front=True,
                rate_limit_retry_to_front_max_requeues=config.max_front_requeues,
                rate_limit_local_delay_seconds=0.0,
            ),
            attempt_execution_gate=execute_semaphore,
        )
        run_dir = config.artifact_root / scenario.name
        raw_dir = run_dir / "raw_attempts"
        raw_dir.mkdir(parents=True, exist_ok=True)

        attempt_records: list[AttemptRecord] = []

        async def operation(client: httpx.AsyncClient, context: Any) -> dict[str, Any]:
            started_at = time.perf_counter()
            response = await client.post(
                f"/v1beta/models/{config.model}:generateContent",
                params={"key": config.api_key},
                headers={"Content-Type": "application/json"},
                json={
                    "contents": [
                        {
                            "role": "user",
                            "parts": [{"text": config.prompt}],
                        }
                    ],
                    "generationConfig": {
                        "maxOutputTokens": config.max_output_tokens,
                        "temperature": 0,
                    },
                },
            )
            payload = _safe_json(response)
            raw_path = raw_dir / f"{context.limiter_job_id}.json"
            _write_text(raw_path, _serialize_body(payload))
            headers = _lowercase_headers(response.headers)
            duration_seconds = time.perf_counter() - started_at

            if response.status_code >= 400:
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
                            response_headers=headers,
                            input_tokens=None,
                            output_tokens=None,
                            total_tokens=None,
                            text_preview=None,
                            error_type=type(exc).__name__,
                            error_message=str(exc),
                            raw_body_file=str(raw_path),
                        )
                    )
                    raise

            input_tokens, output_tokens, total_tokens, text = _gemini_success_fields(payload)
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
                    response_headers=headers,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    total_tokens=total_tokens,
                    text_preview=_text_preview(text),
                    error_type=None,
                    error_message=None,
                    raw_body_file=str(raw_path),
                )
            )
            return {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
                "text_preview": _text_preview(text),
                "provider_elapsed_seconds": duration_seconds,
            }

        def result_feedback(result: dict[str, Any], context: Any, elapsed_seconds: float) -> CompletionFeedback:
            del context
            provider_elapsed_seconds = result.get("provider_elapsed_seconds")
            effective_elapsed_seconds = (
                elapsed_seconds
                if not isinstance(provider_elapsed_seconds, (int, float))
                else max(0.0, float(provider_elapsed_seconds))
            )
            return CompletionFeedback(
                output_tokens=result.get("output_tokens"),
                total_tokens=result.get("total_tokens"),
                elapsed_seconds=effective_elapsed_seconds,
            )

        async def run_agent(agent_index: int, start_event: asyncio.Event, client: httpx.AsyncClient) -> AgentResult:
            base_job_id = f"agent-{agent_index:02d}"
            request = RateLimitedRequest(
                provider_name="google",
                model=config.model,
                limits=scenario.limits,
                estimated_tokens=config.estimated_tokens,
                operation_name="generate_content",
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
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                )

        limits = httpx.Limits(
            max_connections=config.max_connections,
            max_keepalive_connections=config.max_connections,
        )
        timeout = httpx.Timeout(config.request_timeout_seconds)
        async with httpx.AsyncClient(base_url=GEMINI_BASE_URL, timeout=timeout, limits=limits, http2=True) as client:
            start_event = asyncio.Event()
            tasks = [
                asyncio.create_task(run_agent(agent_index, start_event, client))
                for agent_index in range(1, config.agent_count + 1)
            ]
            await asyncio.sleep(0)
            start_event.set()
            results = await asyncio.gather(*tasks)

        status_code_counts = Counter(
            str(record.status_code)
            for record in attempt_records
            if record.status_code is not None
        )
        wall_clock_values = [result.wall_clock_seconds for result in results]
        summary = ScenarioSummary(
            scenario=scenario.name,
            model=config.model,
            request_count=config.agent_count,
            success_count=sum(1 for result in results if result.ok),
            failed_count=sum(1 for result in results if not result.ok),
            total_attempts=len(attempt_records),
            rate_limited_attempts=sum(1 for record in attempt_records if record.status_code == 429),
            retry_hint_count=sum(1 for record in attempt_records if record.retry_after_seconds is not None),
            max_attempts_per_job=max((result.attempts for result in results), default=0),
            average_attempts_per_job=float(statistics.fmean([float(result.attempts) for result in results])),
            average_wall_clock_seconds=_average(wall_clock_values),
            p95_wall_clock_seconds=_percentile(wall_clock_values, 0.95),
            attempt_status_code_counts=dict(status_code_counts),
            artifact_dir=str(run_dir),
        )

        _write_json(run_dir / "attempts.json", [asdict(record) for record in attempt_records])
        _write_json(run_dir / "agent_results.json", [asdict(result) for result in results])
        _write_json(run_dir / "summary.json", asdict(summary))
        _write_text(
            run_dir / "summary.md",
            "\n".join(
                [
                    f"# Gemini Retry Probe: {scenario.name}",
                    "",
                    f"- Model: {config.model}",
                    f"- Requests: {config.agent_count}",
                    f"- Success: {summary.success_count}",
                    f"- Failed: {summary.failed_count}",
                    f"- Total attempts: {summary.total_attempts}",
                    f"- 429 attempts: {summary.rate_limited_attempts}",
                    f"- Retry-hint attempts: {summary.retry_hint_count}",
                    f"- Max attempts/job: {summary.max_attempts_per_job}",
                    f"- Status codes: {json.dumps(summary.attempt_status_code_counts, sort_keys=True)}",
                ]
            ),
        )

        print(json.dumps(asdict(summary), indent=2))
        return summary
    finally:
        await _cleanup_limiter_namespace(limiter=limiter, redis_client=redis_client, namespace=namespace)


def _build_config(args: argparse.Namespace) -> ProbeConfig:
    dotenv = _read_dotenv(ROOT / ".env")
    if args.agent_count <= 0:
        raise ValueError("--agent-count must be > 0")
    if args.max_output_tokens <= 0:
        raise ValueError("--max-output-tokens must be > 0")
    if args.request_timeout_seconds <= 0:
        raise ValueError("--request-timeout-seconds must be > 0")
    if args.busy_threshold_seconds <= 0:
        raise ValueError("--busy-threshold-seconds must be > 0")
    if args.initial_rpm <= 0:
        raise ValueError("--initial-rpm must be > 0")
    if args.max_connections <= 0:
        raise ValueError("--max-connections must be > 0")
    if args.max_active_jobs <= 0:
        raise ValueError("--max-active-jobs must be > 0")
    if args.max_front_requeues < 0:
        raise ValueError("--max-front-requeues must be >= 0")
    api_key = _env_text(dotenv, "GOOGLE_API_KEY")
    if api_key is None:
        raise ValueError("GOOGLE_API_KEY was not found in the environment or .env")
    raw_model = _env_text(dotenv, "GOOGLE_MODEL", "GOOGLE_DEFAULT_MODEL", default="gemini-2.5-flash-lite")
    if raw_model is None:
        raise ValueError("GOOGLE_MODEL or GOOGLE_DEFAULT_MODEL must be configured")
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
        initial_rpm=args.initial_rpm,
        max_connections=max(1, min(args.max_connections, args.agent_count)),
        max_active_jobs=max(1, min(args.max_active_jobs, args.agent_count)),
        max_front_requeues=max(0, args.max_front_requeues),
        artifact_root=artifact_root,
    )


def _build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run live Gemini retry probes through the rate limiter and retry executor.",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        choices=["adaptive", "high_rpm"],
        default=["adaptive", "high_rpm"],
    )
    parser.add_argument("--agent-count", type=int, default=DEFAULT_AGENT_COUNT)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-output-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS)
    parser.add_argument("--request-timeout-seconds", type=float, default=DEFAULT_REQUEST_TIMEOUT_SECONDS)
    parser.add_argument("--busy-threshold-seconds", type=float, default=DEFAULT_BUSY_THRESHOLD_SECONDS)
    parser.add_argument("--initial-rpm", type=float, default=DEFAULT_INITIAL_RPM)
    parser.add_argument("--max-connections", type=int, default=DEFAULT_MAX_CONNECTIONS)
    parser.add_argument("--max-active-jobs", type=int, default=DEFAULT_MAX_ACTIVE_JOBS)
    parser.add_argument("--max-front-requeues", type=int, default=DEFAULT_MAX_FRONT_REQUEUES)
    parser.add_argument("--redis-url", default=None)
    parser.add_argument("--output-dir", default=None)
    return parser


async def _main_async(args: argparse.Namespace) -> int:
    config = _build_config(args)
    config.artifact_root.mkdir(parents=True, exist_ok=True)
    redis_client = redis_asyncio.from_url(config.redis_url, decode_responses=True)
    try:
        await redis_client.ping()
        summaries: list[ScenarioSummary] = []
        selected_scenarios = set(args.scenarios)
        for scenario in _scenario_specs(config):
            if scenario.name not in selected_scenarios:
                continue
            summaries.append(await _run_scenario(config=config, scenario=scenario, redis_client=redis_client))
        _write_json(config.artifact_root / "combined_summary.json", [asdict(summary) for summary in summaries])
        _write_text(
            config.artifact_root / "combined_summary.md",
            "\n".join(
                [
                    "# Live Gemini Retry Probe Summary",
                    "",
                    f"Artifacts root: {config.artifact_root}",
                    "",
                ]
                + [
                    line
                    for summary in summaries
                    for line in (
                        f"## {summary.scenario}",
                        "",
                        f"- Success: {summary.success_count}",
                        f"- Failed: {summary.failed_count}",
                        f"- Total attempts: {summary.total_attempts}",
                        f"- 429 attempts: {summary.rate_limited_attempts}",
                        f"- Retry-hint attempts: {summary.retry_hint_count}",
                        f"- Max attempts/job: {summary.max_attempts_per_job}",
                        f"- Status codes: {json.dumps(summary.attempt_status_code_counts, sort_keys=True)}",
                        "",
                    )
                ]
            ),
        )
        return 0 if all(summary.failed_count == 0 for summary in summaries) else 1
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
        print(f"live_gemini_retry_probe failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())