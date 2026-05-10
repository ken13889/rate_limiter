from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import statistics
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = ROOT / "cookbook" / "artifacts" / "live_header_burst"
OPENAI_BASE_URL = "https://api.openai.com/v1"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com"
DEFAULT_REQUEST_COUNT = 100
DEFAULT_PROMPT = "hi"
DEFAULT_MAX_OUTPUT_TOKENS = 32
DEFAULT_TIMEOUT_SECONDS = 90.0
INTERESTING_HEADER_TOKENS = (
    "retry",
    "rate",
    "limit",
    "remaining",
    "reset",
    "quota",
    "used",
)
INTERESTING_BODY_TOKENS = (
    "retry",
    "rate",
    "limit",
    "quota",
    "remaining",
    "reset",
)


@dataclass(frozen=True, slots=True)
class ProviderConfig:
    provider: str
    api_key: str
    model: str
    request_count: int
    prompt: str
    max_output_tokens: int
    timeout_seconds: float
    artifact_dir: Path


@dataclass(frozen=True, slots=True)
class RequestResult:
    request_index: int
    ok: bool
    duration_seconds: float
    status_code: int | None
    response_headers: dict[str, str]
    interesting_headers: dict[str, str]
    retry_after_seconds: float | None
    body_hints: list[dict[str, str]]
    body_retry_after_seconds: float | None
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
class ProviderSummary:
    provider: str
    model: str
    request_count: int
    success_count: int
    failed_count: int
    rate_limited_count: int
    average_duration_seconds: float | None
    p95_duration_seconds: float | None
    status_code_counts: dict[str, int]
    error_code_counts: dict[str, int]
    interesting_header_name_counts: dict[str, int]
    retry_after_header_count: int
    body_retry_hint_count: int
    sample_rate_limited_results: list[dict[str, Any]]
    sample_error_results: list[dict[str, Any]]
    artifact_dir: str
    results_json: str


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


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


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


def _lowercase_headers(headers: httpx.Headers) -> dict[str, str]:
    return {key.lower(): value for key, value in headers.items()}


def _interesting_headers(headers: dict[str, str]) -> dict[str, str]:
    return {
        key: value
        for key, value in headers.items()
        if any(token in key for token in INTERESTING_HEADER_TOKENS)
    }


def _parse_seconds(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    if not isinstance(value, str):
        return None

    stripped = value.strip()
    if not stripped:
        return None
    try:
        return float(stripped)
    except ValueError:
        pass

    duration_match = re.fullmatch(r"(?P<number>\d+(?:\.\d+)?)(?P<unit>ms|s|sec|secs|second|seconds)?", stripped, re.IGNORECASE)
    if duration_match is not None:
        number = float(duration_match.group("number"))
        unit = (duration_match.group("unit") or "s").lower()
        if unit == "ms":
            return number / 1000.0
        return number

    try:
        retry_at = parsedate_to_datetime(stripped)
    except (TypeError, ValueError, IndexError):
        return None
    now = datetime.now(UTC)
    if retry_at.tzinfo is None:
        retry_at = retry_at.replace(tzinfo=UTC)
    return max(0.0, (retry_at - now).total_seconds())


def _header_retry_after_seconds(headers: dict[str, str]) -> float | None:
    for name in ("retry-after", "x-ratelimit-reset", "ratelimit-reset"):
        if name in headers:
            seconds = _parse_seconds(headers[name])
            if seconds is not None:
                return seconds
    return None


def _safe_json(response: httpx.Response) -> Any:
    try:
        return response.json()
    except Exception:
        return {"raw_text": response.text}


def _text_preview(text: str | None, limit: int = 200) -> str | None:
    if text is None:
        return None
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return None
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3] + "..."


def _extract_body_hints(payload: Any) -> list[dict[str, str]]:
    hints: list[dict[str, str]] = []

    def visit(value: Any, path: str) -> None:
        if len(hints) >= 20:
            return
        if isinstance(value, dict):
            for key, item in value.items():
                next_path = f"{path}.{key}" if path else str(key)
                key_lower = str(key).lower()
                if isinstance(item, (str, int, float, bool)):
                    text = str(item)
                    text_lower = text.lower()
                    if any(token in key_lower for token in INTERESTING_BODY_TOKENS) or (
                        isinstance(item, str)
                        and any(token in text_lower for token in INTERESTING_BODY_TOKENS)
                    ):
                        hints.append({"path": next_path, "value": text})
                else:
                    visit(item, next_path)
            return
        if isinstance(value, list):
            for index, item in enumerate(value):
                visit(item, f"{path}[{index}]")

    visit(payload, "")
    return hints


def _body_retry_after_seconds(body_hints: list[dict[str, str]]) -> float | None:
    for hint in body_hints:
        path = hint["path"].lower()
        value = hint["value"]
        if "retry" in path or "reset" in path:
            seconds = _parse_seconds(value)
            if seconds is not None:
                return seconds
        match = re.search(
            r"(?:retry|try again)\D+(\d+(?:\.\d+)?)\s*(ms|s|sec|secs|second|seconds)?",
            value,
            re.IGNORECASE,
        )
        if match is not None:
            number = float(match.group(1))
            unit = (match.group(2) or "s").lower()
            if unit == "ms":
                return number / 1000.0
            return number
    return None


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


def _gemini_success_fields(payload: Any) -> tuple[str | None, str | None, str | None, int | None, int | None, int | None, str | None]:
    if not isinstance(payload, dict):
        return None, None, None, None, None, None, None

    response_id = None
    response_model = payload.get("modelVersion") if isinstance(payload.get("modelVersion"), str) else None
    finish_reason = None
    text_fragments: list[str] = []
    candidates = payload.get("candidates")
    if isinstance(candidates, list) and candidates:
        first_candidate = candidates[0]
        if isinstance(first_candidate, dict):
            raw_finish = first_candidate.get("finishReason")
            if isinstance(raw_finish, str):
                finish_reason = raw_finish
            content = first_candidate.get("content")
            if isinstance(content, dict):
                parts = content.get("parts")
                if isinstance(parts, list):
                    for part in parts:
                        if not isinstance(part, dict):
                            continue
                        text_part = part.get("text")
                        if isinstance(text_part, str):
                            text_fragments.append(text_part)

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

    text = "".join(text_fragments) or None
    return response_id, response_model, finish_reason, input_tokens, output_tokens, total_tokens, text


def _error_fields(payload: Any) -> tuple[str | None, str | None, str | None]:
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict):
            error_type = error.get("type") if isinstance(error.get("type"), str) else None
            raw_code = error.get("code")
            error_code = str(raw_code) if raw_code is not None else None
            error_message = error.get("message") if isinstance(error.get("message"), str) else None
            if error_message is None and isinstance(error.get("status"), str):
                error_message = error.get("status")
            if error_code is None and isinstance(error.get("status"), str):
                error_code = error.get("status")
            return error_type, error_code, error_message
        message = payload.get("message")
        if isinstance(message, str):
            return None, None, message
        raw_text = payload.get("raw_text")
        if isinstance(raw_text, str):
            return None, None, raw_text
    return None, None, None


def _serialize_body(payload: Any) -> str:
    if isinstance(payload, (dict, list)):
        return json.dumps(payload, indent=2)
    return str(payload)


async def _execute_request(
    client: httpx.AsyncClient,
    *,
    config: ProviderConfig,
    request_index: int,
    start_event: asyncio.Event,
    raw_dir: Path,
) -> RequestResult:
    await start_event.wait()
    started_at = time.perf_counter()

    response: httpx.Response | None = None
    payload: Any = None
    status_code: int | None = None
    headers: dict[str, str] = {}
    interesting_headers: dict[str, str] = {}
    retry_after_seconds: float | None = None
    body_hints: list[dict[str, str]] = []
    body_retry_after_seconds: float | None = None
    response_id: str | None = None
    response_model: str | None = None
    finish_reason: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    text_preview: str | None = None
    error_type: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    raw_body_file: str | None = None

    try:
        if config.provider == "openai":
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
        else:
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

        status_code = response.status_code
        headers = _lowercase_headers(response.headers)
        interesting_headers = _interesting_headers(headers)
        retry_after_seconds = _header_retry_after_seconds(headers)
        payload = _safe_json(response)
        body_hints = _extract_body_hints(payload)
        body_retry_after_seconds = _body_retry_after_seconds(body_hints)

        if config.provider == "openai":
            (
                response_id,
                response_model,
                finish_reason,
                input_tokens,
                output_tokens,
                total_tokens,
                text,
            ) = _openai_success_fields(payload)
        else:
            (
                response_id,
                response_model,
                finish_reason,
                input_tokens,
                output_tokens,
                total_tokens,
                text,
            ) = _gemini_success_fields(payload)
        text_preview = _text_preview(text)

        if status_code >= 400:
            error_type, error_code, error_message = _error_fields(payload)
            if error_type is None:
                error_type = f"HTTPStatusError:{status_code}"

        raw_path = raw_dir / f"{config.provider}-burst-{request_index:03d}.json"
        _write_text(raw_path, _serialize_body(payload))
        raw_body_file = str(raw_path)
    except Exception as exc:
        error_type = type(exc).__name__
        error_message = str(exc) or error_type
        payload = {"exception": error_message}
        raw_path = raw_dir / f"{config.provider}-burst-{request_index:03d}.json"
        _write_text(raw_path, _serialize_body(payload))
        raw_body_file = str(raw_path)

    duration_seconds = time.perf_counter() - started_at
    ok = status_code is not None and status_code < 400 and error_type is None

    return RequestResult(
        request_index=request_index,
        ok=ok,
        duration_seconds=duration_seconds,
        status_code=status_code,
        response_headers=headers,
        interesting_headers=interesting_headers,
        retry_after_seconds=retry_after_seconds,
        body_hints=body_hints,
        body_retry_after_seconds=body_retry_after_seconds,
        response_id=response_id,
        response_model=response_model,
        finish_reason=finish_reason,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        text_preview=text_preview,
        error_type=error_type,
        error_code=error_code,
        error_message=error_message,
        raw_body_file=raw_body_file,
    )


def _result_sample(result: RequestResult) -> dict[str, Any]:
    return {
        "request_index": result.request_index,
        "status_code": result.status_code,
        "retry_after_seconds": result.retry_after_seconds,
        "body_retry_after_seconds": result.body_retry_after_seconds,
        "interesting_headers": result.interesting_headers,
        "body_hints": result.body_hints[:8],
        "error_type": result.error_type,
        "error_code": result.error_code,
        "error_message": result.error_message,
        "raw_body_file": result.raw_body_file,
    }


def _summarize_provider(config: ProviderConfig, results: list[RequestResult]) -> ProviderSummary:
    durations = [result.duration_seconds for result in results]
    status_code_counts = Counter(
        str(result.status_code)
        for result in results
        if result.status_code is not None
    )
    error_code_counts = Counter(
        result.error_code
        for result in results
        if result.error_code is not None
    )
    header_name_counts = Counter(
        header_name
        for result in results
        for header_name in result.interesting_headers
    )
    rate_limited = [
        result
        for result in results
        if result.status_code == 429
        or result.retry_after_seconds is not None
        or result.body_retry_after_seconds is not None
        or any("quota" in hint["path"].lower() for hint in result.body_hints)
    ]
    error_results = [result for result in results if not result.ok][:5]

    summary = ProviderSummary(
        provider=config.provider,
        model=config.model,
        request_count=config.request_count,
        success_count=sum(1 for result in results if result.ok),
        failed_count=sum(1 for result in results if not result.ok),
        rate_limited_count=len(rate_limited),
        average_duration_seconds=_average(durations),
        p95_duration_seconds=_percentile(durations, 0.95),
        status_code_counts=dict(status_code_counts),
        error_code_counts={str(key): value for key, value in error_code_counts.items()},
        interesting_header_name_counts=dict(header_name_counts),
        retry_after_header_count=sum(1 for result in results if result.retry_after_seconds is not None),
        body_retry_hint_count=sum(1 for result in results if result.body_retry_after_seconds is not None),
        sample_rate_limited_results=[_result_sample(result) for result in rate_limited[:5]],
        sample_error_results=[_result_sample(result) for result in error_results],
        artifact_dir=str(config.artifact_dir),
        results_json=str(config.artifact_dir / "results.json"),
    )
    return summary


def _summary_markdown(run_root: Path, summaries: list[ProviderSummary]) -> str:
    lines = [
        "# Live Header Burst Probe Summary",
        "",
        f"Artifacts root: {run_root}",
        "",
    ]
    for summary in summaries:
        lines.extend(
            [
                f"## {summary.provider.title()}",
                "",
                f"- Model: {summary.model}",
                f"- Requests: {summary.request_count}",
                f"- Success: {summary.success_count}",
                f"- Failed: {summary.failed_count}",
                f"- Rate-limit signals: {summary.rate_limited_count}",
                f"- Retry-After headers: {summary.retry_after_header_count}",
                f"- Body retry hints: {summary.body_retry_hint_count}",
                f"- Status codes: {json.dumps(summary.status_code_counts, sort_keys=True)}",
                f"- Error codes: {json.dumps(summary.error_code_counts, sort_keys=True)}",
                f"- Interesting headers seen: {json.dumps(summary.interesting_header_name_counts, sort_keys=True)}",
                f"- Results file: {summary.results_json}",
                "",
            ]
        )
        if summary.sample_rate_limited_results:
            lines.append("### Rate-limit samples")
            lines.append("")
            for sample in summary.sample_rate_limited_results:
                lines.append(f"- Request {sample['request_index']}: {json.dumps(sample, sort_keys=True)}")
            lines.append("")
        if summary.sample_error_results:
            lines.append("### Error samples")
            lines.append("")
            for sample in summary.sample_error_results:
                lines.append(f"- Request {sample['request_index']}: {json.dumps(sample, sort_keys=True)}")
            lines.append("")
    return "\n".join(lines)


async def _run_provider(config: ProviderConfig) -> ProviderSummary:
    config.artifact_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = config.artifact_dir / "raw_bodies"
    raw_dir.mkdir(parents=True, exist_ok=True)

    base_url = OPENAI_BASE_URL if config.provider == "openai" else GEMINI_BASE_URL
    limits = httpx.Limits(
        max_connections=config.request_count,
        max_keepalive_connections=config.request_count,
    )
    timeout = httpx.Timeout(config.timeout_seconds)
    async with httpx.AsyncClient(base_url=base_url, limits=limits, timeout=timeout, http2=True) as client:
        start_event = asyncio.Event()
        tasks = [
            asyncio.create_task(
                _execute_request(
                    client,
                    config=config,
                    request_index=index,
                    start_event=start_event,
                    raw_dir=raw_dir,
                )
            )
            for index in range(1, config.request_count + 1)
        ]
        await asyncio.sleep(0)
        started_at = time.perf_counter()
        start_event.set()
        results = await asyncio.gather(*tasks)
        elapsed_seconds = time.perf_counter() - started_at

    _write_json(config.artifact_dir / "results.json", [asdict(result) for result in results])
    summary = _summarize_provider(config, results)
    _write_json(
        config.artifact_dir / "summary.json",
        {
            **asdict(summary),
            "elapsed_seconds": elapsed_seconds,
        },
    )
    print(
        json.dumps(
            {
                "provider": config.provider,
                "model": config.model,
                "success_count": summary.success_count,
                "failed_count": summary.failed_count,
                "rate_limited_count": summary.rate_limited_count,
                "artifact_dir": str(config.artifact_dir),
            },
            indent=2,
        )
    )
    return summary


def _build_provider_configs(args: argparse.Namespace, dotenv: dict[str, str], run_root: Path) -> list[ProviderConfig]:
    configs: list[ProviderConfig] = []
    for provider in args.providers:
        if provider == "openai":
            api_key = _env_text(dotenv, "OPENAI_API_KEY")
            if api_key is None:
                raise ValueError("OPENAI_API_KEY was not found in the environment or .env")
            raw_model = _env_text(dotenv, "OPENAI_MODEL", "OPENAI_DEFAULT_MODEL", default="gpt-5-nano")
            if raw_model is None:
                raise ValueError("OPENAI_MODEL or OPENAI_DEFAULT_MODEL must be configured")
            configs.append(
                ProviderConfig(
                    provider="openai",
                    api_key=api_key,
                    model=_strip_provider_prefix(raw_model),
                    request_count=args.request_count,
                    prompt=args.prompt,
                    max_output_tokens=args.max_output_tokens,
                    timeout_seconds=args.timeout_seconds,
                    artifact_dir=run_root / "openai",
                )
            )
            continue

        api_key = _env_text(dotenv, "GOOGLE_API_KEY")
        if api_key is None:
            raise ValueError("GOOGLE_API_KEY was not found in the environment or .env")
        raw_model = _env_text(dotenv, "GOOGLE_MODEL", "GOOGLE_DEFAULT_MODEL", default="gemini-2.5-flash-lite")
        if raw_model is None:
            raise ValueError("GOOGLE_MODEL or GOOGLE_DEFAULT_MODEL must be configured")
        configs.append(
            ProviderConfig(
                provider="gemini",
                api_key=api_key,
                model=_strip_provider_prefix(raw_model),
                request_count=args.request_count,
                prompt=args.prompt,
                max_output_tokens=args.max_output_tokens,
                timeout_seconds=args.timeout_seconds,
                artifact_dir=run_root / "gemini",
            )
        )
    return configs


def _build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a live burst probe against OpenAI and Google Gemini and record response headers.",
    )
    parser.add_argument(
        "--providers",
        nargs="+",
        choices=["openai", "gemini"],
        default=["openai", "gemini"],
        help="Providers to run sequentially.",
    )
    parser.add_argument("--request-count", type=int, default=DEFAULT_REQUEST_COUNT)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-output-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS)
    parser.add_argument("--timeout-seconds", type=float, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory where artifacts are written. Defaults to cookbook/artifacts/live_header_burst/<timestamp>.",
    )
    return parser


async def _main_async(args: argparse.Namespace) -> int:
    dotenv = _read_dotenv(ROOT / ".env")
    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    run_root = Path(args.output_dir) if args.output_dir else DEFAULT_OUTPUT_ROOT / timestamp
    if not run_root.is_absolute():
        run_root = ROOT / run_root
    run_root.mkdir(parents=True, exist_ok=True)

    configs = _build_provider_configs(args, dotenv, run_root)
    summaries: list[ProviderSummary] = []
    for config in configs:
        summaries.append(await _run_provider(config))

    combined_summary = {
        "run_root": str(run_root),
        "providers": [asdict(summary) for summary in summaries],
    }
    _write_json(run_root / "combined_summary.json", combined_summary)
    _write_text(run_root / "combined_summary.md", _summary_markdown(run_root, summaries))
    print(json.dumps(combined_summary, indent=2))
    return 0


def main() -> int:
    parser = _build_argument_parser()
    args = parser.parse_args()
    try:
        return asyncio.run(_main_async(args))
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"live_header_burst_probe failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())