from __future__ import annotations

import argparse
import asyncio
import inspect
import logging
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

try:
    import openai  # type: ignore[import-not-found]
except ImportError:
    openai = None

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from essential_rate_limiter import (  # noqa: E402
    DistributedRateLimiter,
    ModelLimits,
    RateLimitedRequest,
    RateLimitedRetryExecutor,
    RetryLogPolicy,
    RetryObservability,
    RetryProgressEvent,
    RetryStreamChunk,
    RedisLimiterSettings,
    RetryPolicy,
)


@dataclass(frozen=True, slots=True)
class ProbeConfig:
    api_key: str
    model: str
    redis_url: str
    prompt: str
    max_output_tokens: int
    estimated_tokens: int
    rpm: float
    tpm: float
    max_attempts: int
    request_timeout_seconds: float
    busy_threshold_seconds: float
    initial_backoff_seconds: float
    rate_limit_local_delay_seconds: float
    max_front_requeues: int
    namespace: str
    inject_first_transport_error: bool


class _RetryEventFormatter(logging.Formatter):
    _RESERVED = {
        "name",
        "msg",
        "args",
        "levelname",
        "levelno",
        "pathname",
        "filename",
        "module",
        "exc_info",
        "exc_text",
        "stack_info",
        "lineno",
        "funcName",
        "created",
        "msecs",
        "relativeCreated",
        "thread",
        "threadName",
        "processName",
        "process",
        "message",
        "asctime",
    }

    def format(self, record: logging.LogRecord) -> str:
        event = getattr(record, "event", record.getMessage())
        fields = []
        for key, value in record.__dict__.items():
            if key in self._RESERVED or key.startswith("_"):
                continue
            if key == "event":
                continue
            fields.append(f"{key}={value}")
        details = " ".join(sorted(fields))
        if details:
            return f"[retry] {event} {details}"
        return f"[retry] {event}"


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


def _env_int(dotenv: dict[str, str], *names: str, default: int) -> int:
    value = _env_text(dotenv, *names)
    return default if value is None else int(value)


def _env_float(dotenv: dict[str, str], *names: str, default: float) -> float:
    value = _env_text(dotenv, *names)
    return default if value is None else float(value)


def _strip_provider_prefix(model_name: str) -> str:
    prefix, separator, remainder = model_name.partition(":")
    if separator and prefix:
        return remainder
    return model_name


def _estimate_prompt_tokens(prompt: str) -> int:
    return max(1, math.ceil(len(prompt) / 4))


def _build_config() -> ProbeConfig:
    dotenv = _read_dotenv(ROOT / ".env")
    api_key = _env_text(dotenv, "OPENAI_API_KEY")
    if api_key is None:
        raise RuntimeError("OPENAI_API_KEY was not found in .env or environment")

    model = _env_text(dotenv, "OPENAI_MODEL", "OPENAI_DEFAULT_MODEL", default="gpt-5-mini")
    assert model is not None
    prompt = _env_text(
        dotenv,
        "LIVE_OPENAI_STREAM_PROMPT",
        default="Write a short poem about debugging distributed systems.",
    )
    assert prompt is not None

    max_output_tokens = _env_int(
        dotenv,
        "LIVE_OPENAI_STREAM_MAX_OUTPUT_TOKENS",
        "MAX_OUTPUT_TOKENS",
        default=300,
    )
    estimated_tokens = _env_int(
        dotenv,
        "LIVE_OPENAI_STREAM_ESTIMATED_TOKENS",
        default=_estimate_prompt_tokens(prompt) + max_output_tokens + 64,
    )
    redis_url = _env_text(dotenv, "TEST_REDIS_URL", "REDIS_URL", default="redis://localhost:6379/15")
    assert redis_url is not None

    return ProbeConfig(
        api_key=api_key,
        model=model,
        redis_url=redis_url,
        prompt=prompt,
        max_output_tokens=max_output_tokens,
        estimated_tokens=estimated_tokens,
        rpm=_env_float(dotenv, "LIVE_OPENAI_STREAM_RPM", default=120.0),
        tpm=_env_float(dotenv, "LIVE_OPENAI_STREAM_TPM", default=200_000.0),
        max_attempts=_env_int(dotenv, "LIVE_OPENAI_STREAM_MAX_ATTEMPTS", default=3),
        request_timeout_seconds=_env_float(
            dotenv,
            "LIVE_OPENAI_STREAM_REQUEST_TIMEOUT_SECONDS",
            default=120.0,
        ),
        busy_threshold_seconds=_env_float(
            dotenv,
            "LIVE_OPENAI_STREAM_BUSY_THRESHOLD_SECONDS",
            default=120.0,
        ),
        initial_backoff_seconds=_env_float(
            dotenv,
            "LIVE_OPENAI_STREAM_INITIAL_BACKOFF_SECONDS",
            default=1.0,
        ),
        rate_limit_local_delay_seconds=_env_float(
            dotenv,
            "LIVE_OPENAI_STREAM_RATE_LIMIT_LOCAL_DELAY_SECONDS",
            default=0.25,
        ),
        max_front_requeues=_env_int(dotenv, "LIVE_OPENAI_STREAM_MAX_FRONT_REQUEUES", default=1),
        namespace=_env_text(
            dotenv,
            "LIVE_OPENAI_STREAM_NAMESPACE",
            default=f"cookbook:openai-stream-retry:{int(time.time())}",
        )
        or f"cookbook:openai-stream-retry:{int(time.time())}",
        inject_first_transport_error=(
            _env_text(dotenv, "LIVE_OPENAI_STREAM_INJECT_FIRST_TRANSPORT_ERROR", default="0") == "1"
        ),
    )


def _configure_retry_logger(*, enabled: bool) -> None:
    if not enabled:
        return

    logger = logging.getLogger("essential_rate_limiter.retry")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    handler = logging.StreamHandler(sys.stderr)
    handler.setLevel(logging.INFO)
    handler.setFormatter(_RetryEventFormatter())

    logger.handlers.clear()
    logger.addHandler(handler)


def _extract_text_delta(event: Any) -> str | None:
    event_type = getattr(event, "type", None)
    if not isinstance(event_type, str) and isinstance(event, dict):
        raw_type = event.get("type")
        event_type = raw_type if isinstance(raw_type, str) else None

    if event_type == "response.output_text.delta":
        delta = getattr(event, "delta", None)
        if isinstance(delta, str):
            return delta
        if isinstance(event, dict) and isinstance(event.get("delta"), str):
            return event["delta"]

    delta_attr = getattr(event, "delta", None)
    if isinstance(delta_attr, str):
        return delta_attr
    if isinstance(event, dict):
        delta = event.get("delta")
        if isinstance(delta, str):
            return delta

    return None


def _format_progress_event(event: RetryProgressEvent) -> str:
    parts = [f"[progress] {event.stage.value}"]
    if event.attempt_number is not None and event.max_attempts is not None:
        parts.append(f"attempt={event.attempt_number}/{event.max_attempts}")
    if event.reason is not None:
        parts.append(f"reason={event.reason}")
    if event.queue_position is not None:
        parts.append(f"queue={event.queue_position}")
    if event.retry_delay_seconds is not None:
        parts.append(f"delay={event.retry_delay_seconds:.2f}s")
    if event.eta_seconds is not None:
        parts.append(f"eta={event.eta_seconds:.2f}s")
    if event.wait_seconds is not None:
        parts.append(f"wait={event.wait_seconds:.2f}s")
    if event.message is not None:
        parts.append(f"message={event.message}")
    return " ".join(parts)



async def _best_effort_close(resource: Any, *, name: str) -> None:
    for attr in ("aclose", "close"):
        closer = getattr(resource, attr, None)
        if closer is None:
            continue
        try:
            maybe = closer()
            if inspect.isawaitable(maybe):
                await maybe
            return
        except Exception as exc:
            print(f"warning: failed to close {name}: {exc}", file=sys.stderr)
            return


async def run_probe(
    config: ProbeConfig,
    *,
    inject_first_transport_error: bool,
    verbose_retry_logs: bool,
) -> None:
    if openai is None:
        raise RuntimeError("openai is not installed. Run: pip install '.[cookbook]'")

    model = _strip_provider_prefix(config.model)
    request = RateLimitedRequest(
        provider_name="openai",
        model=model,
        limits=ModelLimits(rpm=config.rpm, tpm=config.tpm),
        estimated_tokens=config.estimated_tokens,
        operation_name="responses.stream",
        busy_threshold_seconds=config.busy_threshold_seconds,
    )

    limiter = DistributedRateLimiter.redis_from_url(
        config.redis_url,
        settings=RedisLimiterSettings(
            namespace=config.namespace,
            busy_threshold_seconds=config.busy_threshold_seconds,
        ),
    )
    timeout = httpx.Timeout(config.request_timeout_seconds)
    client = openai.AsyncOpenAI(
        api_key=config.api_key,
        max_retries=0,
        timeout=timeout,
        http_client=httpx.AsyncClient(timeout=timeout, http2=False),
    )

    executor = RateLimitedRetryExecutor(
        limiter,
        observability=RetryObservability(
            log_policy=(
                RetryLogPolicy.verbose() if verbose_retry_logs else RetryLogPolicy.production()
            )
        ),
        retry_policy=RetryPolicy(
            max_attempts=config.max_attempts,
            max_elapsed_seconds=config.busy_threshold_seconds,
            initial_backoff_seconds=config.initial_backoff_seconds,
            jitter_ratio=0.0,
            rate_limit_retry_to_front=True,
            rate_limit_retry_to_front_max_requeues=config.max_front_requeues,
            rate_limit_local_delay_seconds=config.rate_limit_local_delay_seconds,
        ),
    )

    attempt_injected = False

    async def operation(stream_client: Any, context: Any) -> Any:
        nonlocal attempt_injected
        print(
            f"\n[attempt] #{context.attempt_number}/{context.max_attempts} "
            f"limiter_job_id={context.limiter_job_id}",
            file=sys.stderr,
        )

        if inject_first_transport_error and not attempt_injected and context.attempt_number == 1:
            attempt_injected = True
            raise ConnectionError("Injected transport error before streaming starts")

        stream_result = stream_client.responses.create(
            model=model,
            input=config.prompt,
            max_output_tokens=config.max_output_tokens,
            stream=True,
        )
        stream = await stream_result if inspect.isawaitable(stream_result) else stream_result

        async def _iter() -> Any:
            try:
                async for event in stream:
                    delta = _extract_text_delta(event)
                    if delta:
                        yield delta
            finally:
                await _best_effort_close(stream, name="openai stream")

        return _iter()

    started_at = time.perf_counter()
    try:
        stream = await executor.execute_stream_events(client, operation, request=request)
        print("\n[stream] output starts below:\n")
        chunk_count = 0
        char_count = 0
        async for item in stream:
            if isinstance(item, RetryProgressEvent):
                print(_format_progress_event(item), file=sys.stderr)
                continue
            chunk = item.chunk if isinstance(item, RetryStreamChunk) else item
            chunk_count += 1
            char_count += len(chunk)
            print(chunk, end="", flush=True)
        elapsed_seconds = time.perf_counter() - started_at
        print("\n\n[summary] stream completed")
        print(f"[summary] chunks={chunk_count} chars={char_count} elapsed_seconds={elapsed_seconds:.2f}")
    finally:
        await _best_effort_close(client, name="openai client")
        await _best_effort_close(limiter, name="rate limiter")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run one live OpenAI streaming request inside RateLimitedRetryExecutor and print "
            "stream chunks plus retry-loop events in real time."
        )
    )
    parser.add_argument(
        "--inject-first-transport-error",
        action="store_true",
        help=(
            "Force a transient error before the first chunk on attempt 1 so retry-loop events are visible "
            "even when the provider does not naturally rate-limit."
        ),
    )
    parser.add_argument(
        "--verbose-retry-logs",
        action="store_true",
        help="Also emit verbose retry logger records; default mode relies on progress events instead.",
    )
    return parser.parse_args()


async def _main() -> int:
    args = parse_args()
    _configure_retry_logger(enabled=args.verbose_retry_logs)
    config = _build_config()

    print("[config] model=", config.model)
    print("[config] redis_url=", config.redis_url)
    print("[config] namespace=", config.namespace)
    print("[config] max_attempts=", config.max_attempts)
    print("[config] prompt_chars=", len(config.prompt))

    await run_probe(
        config,
        inject_first_transport_error=(args.inject_first_transport_error or config.inject_first_transport_error),
        verbose_retry_logs=args.verbose_retry_logs,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_main()))
