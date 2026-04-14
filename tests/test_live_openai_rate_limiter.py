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

from essential_rate_limiter import DistributedRateLimiter, ModelLimits

PROMPT = "Write medium length poem about math, anything, no questions, just write, think hard"
DEFAULT_AGENT_COUNT = 50
DEFAULT_MAX_OUTPUT_TOKENS = 10_000
DEFAULT_OPENAI_RPM = 500.0
DEFAULT_OPENAI_TPM = 200_000.0
DEFAULT_REQUEST_OVERHEAD_TOKENS = 128
DEFAULT_PROMPT_ESTIMATE_MULTIPLIER = 1.15
DEFAULT_SAMPLE_INTERVAL_SECONDS = 1.0
RUN_LIVE_OPENAI_LIMITER_TEST = os.getenv("RUN_LIVE_OPENAI_LIMITER_TEST", "").strip() == "1"
ROOT = Path(__file__).resolve().parents[1]

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(
        not RUN_LIVE_OPENAI_LIMITER_TEST,
        reason=(
            "Set RUN_LIVE_OPENAI_LIMITER_TEST=1 to run this billed live OpenAI limiter test."
        ),
    ),
]


@dataclass(frozen=True, slots=True)
class LiveOpenAIConfig:
    api_key: str
    model: str
    redis_url: str
    prompt: str
    agent_count: int
    max_output_tokens: int
    estimated_tokens: int
    rpm: float
    tpm: float
    rpd: int | None
    busy_threshold_seconds: float
    sample_interval_seconds: float
    artifact_root: Path


@dataclass(slots=True)
class ProgressCounters:
    completed: int = 0
    failed: int = 0


@dataclass(frozen=True, slots=True)
class SnapshotSample:
    sample_index: int
    elapsed_seconds: float
    queued_jobs: int
    running_jobs: int
    priority_depth: int
    standard_depth: int
    completed_jobs: int
    failed_jobs: int
    next_request_free_in_seconds: float
    next_token_free_in_seconds: float
    next_day_free_in_seconds: float


@dataclass(frozen=True, slots=True)
class AgentResult:
    agent_index: int
    job_id: str
    ok: bool
    waited_seconds: float | None
    provider_runtime_seconds: float | None
    wall_clock_seconds: float
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    response_id: str | None
    output_file: str | None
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


def _env_float(dotenv: dict[str, str], *names: str, default: float) -> float:
    value = _env_text(dotenv, *names)
    return default if value is None else float(value)


def _env_int(dotenv: dict[str, str], *names: str, default: int) -> int:
    value = _env_text(dotenv, *names)
    return default if value is None else int(value)


def _env_optional_int(dotenv: dict[str, str], *names: str) -> int | None:
    value = _env_text(dotenv, *names)
    if value is None:
        return None
    if value.lower() in {"", "none", "null"}:
        return None
    return int(value)


def _strip_provider_prefix(model_name: str) -> str:
    prefix, separator, rest = model_name.partition(":")
    if separator and prefix:
        return rest
    return model_name


def _estimate_prompt_tokens(prompt: str) -> int:
    return max(1, math.ceil(len(prompt) / 4))


def _estimate_total_tokens(
    *,
    prompt: str,
    max_output_tokens: int,
    request_overhead_tokens: int,
    prompt_estimate_multiplier: float,
) -> int:
    prompt_tokens = _estimate_prompt_tokens(prompt)
    scaled_prompt_tokens = math.ceil(prompt_tokens * prompt_estimate_multiplier)
    return scaled_prompt_tokens + max_output_tokens + request_overhead_tokens


def _default_busy_threshold_seconds(
    *,
    agent_count: int,
    estimated_tokens: int,
    rpm: float,
    tpm: float,
    rpd: int | None,
) -> float:
    request_seconds = (agent_count * 60.0) / rpm if rpm > 0 else 0.0
    token_seconds = (agent_count * estimated_tokens * 60.0) / tpm if tpm > 0 else 0.0
    day_seconds = (agent_count * 86_400.0) / rpd if rpd is not None and rpd > 0 else 0.0
    return max(3_600.0, request_seconds, token_seconds, day_seconds) * 1.25


def _artifact_root(dotenv: dict[str, str], tmp_path: Path) -> Path:
    configured = _env_text(dotenv, "LIVE_OPENAI_ARTIFACT_DIR")
    if configured is None:
        return tmp_path / "live_openai_rate_limiter"
    path = Path(configured)
    if path.is_absolute():
        return path
    return ROOT / path


def _build_config(dotenv: dict[str, str], tmp_path: Path) -> LiveOpenAIConfig:
    api_key = _env_text(dotenv, "OPENAI_API_KEY")
    if api_key is None:
        pytest.fail("OPENAI_API_KEY was not found in the environment or .env")

    model_env = _env_text(dotenv, "OPENAI_MODEL", "OPENAI_DEFAULT_MODEL", default="gpt-5-mini")
    redis_url = _env_text(
        dotenv,
        "TEST_REDIS_URL",
        "REDIS_URL",
        default="redis://localhost:6379/15",
    )
    agent_count = _env_int(dotenv, "LIVE_OPENAI_AGENT_COUNT", default=DEFAULT_AGENT_COUNT)
    max_output_tokens = _env_int(
        dotenv,
        "LIVE_OPENAI_MAX_OUTPUT_TOKENS",
        "MAX_OUTPUT_TOKENS",
        default=DEFAULT_MAX_OUTPUT_TOKENS,
    )
    prompt = _env_text(dotenv, "LIVE_OPENAI_PROMPT", default=PROMPT)
    request_overhead_tokens = _env_int(
        dotenv,
        "LIVE_OPENAI_REQUEST_OVERHEAD_TOKENS",
        default=DEFAULT_REQUEST_OVERHEAD_TOKENS,
    )
    prompt_estimate_multiplier = _env_float(
        dotenv,
        "LIVE_OPENAI_PROMPT_ESTIMATE_MULTIPLIER",
        default=DEFAULT_PROMPT_ESTIMATE_MULTIPLIER,
    )
    estimated_tokens = _env_int(
        dotenv,
        "LIVE_OPENAI_ESTIMATED_TOKENS",
        default=_estimate_total_tokens(
            prompt=prompt,
            max_output_tokens=max_output_tokens,
            request_overhead_tokens=request_overhead_tokens,
            prompt_estimate_multiplier=prompt_estimate_multiplier,
        ),
    )
    rpm = _env_float(dotenv, "LIVE_OPENAI_RPM", "OPENAI_RPM", default=DEFAULT_OPENAI_RPM)
    tpm = _env_float(dotenv, "LIVE_OPENAI_TPM", "OPENAI_TPM", default=DEFAULT_OPENAI_TPM)
    rpd = _env_optional_int(dotenv, "LIVE_OPENAI_RPD", "OPENAI_RPD")
    busy_threshold_seconds = _env_float(
        dotenv,
        "LIVE_OPENAI_BUSY_THRESHOLD_SECONDS",
        default=_default_busy_threshold_seconds(
            agent_count=agent_count,
            estimated_tokens=estimated_tokens,
            rpm=rpm,
            tpm=tpm,
            rpd=rpd,
        ),
    )
    sample_interval_seconds = _env_float(
        dotenv,
        "LIVE_OPENAI_SAMPLE_INTERVAL_SECONDS",
        default=DEFAULT_SAMPLE_INTERVAL_SECONDS,
    )

    return LiveOpenAIConfig(
        api_key=api_key,
        model=_strip_provider_prefix(model_env),
        redis_url=redis_url,
        prompt=prompt,
        agent_count=agent_count,
        max_output_tokens=max_output_tokens,
        estimated_tokens=estimated_tokens,
        rpm=rpm,
        tpm=tpm,
        rpd=rpd,
        busy_threshold_seconds=busy_threshold_seconds,
        sample_interval_seconds=sample_interval_seconds,
        artifact_root=_artifact_root(dotenv, tmp_path),
    )


def _extract_usage(response: Any) -> tuple[int | None, int | None, int | None]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return None, None, None

    input_tokens = getattr(usage, "input_tokens", None)
    output_tokens = getattr(usage, "output_tokens", None)
    total_tokens = getattr(usage, "total_tokens", None)

    resolved_input = input_tokens if isinstance(input_tokens, int) else None
    resolved_output = output_tokens if isinstance(output_tokens, int) else None
    if isinstance(total_tokens, int):
        resolved_total = total_tokens
    elif resolved_input is not None and resolved_output is not None:
        resolved_total = resolved_input + resolved_output
    else:
        resolved_total = None

    return resolved_input, resolved_output, resolved_total


def _response_text(response: Any) -> str:
    output_text = getattr(response, "output_text", None)
    if isinstance(output_text, str) and output_text:
        return output_text

    fragments: list[str] = []
    output = getattr(response, "output", None)
    if isinstance(output, list):
        for item in output:
            content = getattr(item, "content", None)
            if not isinstance(content, list):
                continue
            for part in content:
                part_type = getattr(part, "type", None)
                if part_type not in {"output_text", "text"}:
                    continue
                text = getattr(part, "text", None)
                if isinstance(text, str):
                    fragments.append(text)
    return "".join(fragments)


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


async def _sample_snapshots(
    limiter: DistributedRateLimiter,
    *,
    model: str,
    counters: ProgressCounters,
    samples: list[SnapshotSample],
    started_at: float,
    stop_event: asyncio.Event,
    sample_interval_seconds: float,
) -> None:
    sample_index = 0
    while True:
        snapshot = await limiter.snapshot(model=model)
        sample_index += 1
        samples.append(
            SnapshotSample(
                sample_index=sample_index,
                elapsed_seconds=time.perf_counter() - started_at,
                queued_jobs=snapshot.priority_depth + snapshot.standard_depth,
                running_jobs=snapshot.running_count,
                priority_depth=snapshot.priority_depth,
                standard_depth=snapshot.standard_depth,
                completed_jobs=counters.completed,
                failed_jobs=counters.failed,
                next_request_free_in_seconds=snapshot.next_request_free_in_seconds,
                next_token_free_in_seconds=snapshot.next_token_free_in_seconds,
                next_day_free_in_seconds=snapshot.next_day_free_in_seconds,
            )
        )
        if stop_event.is_set() and snapshot.running_count == 0:
            if snapshot.priority_depth + snapshot.standard_depth == 0:
                return
        await asyncio.sleep(sample_interval_seconds)


async def _run_agent(
    *,
    agent_index: int,
    client: Any,
    limiter: DistributedRateLimiter,
    config: LiveOpenAIConfig,
    model_limits: ModelLimits,
    responses_dir: Path,
    counters: ProgressCounters,
) -> AgentResult:
    job_id = f"openai-live-agent-{agent_index:03d}"
    submitted_at = time.perf_counter()
    admitted_at: float | None = None
    provider_finished_at: float | None = None
    lease = None
    response: Any | None = None
    captured_error: Exception | None = None
    release_error: Exception | None = None

    try:
        lease = await limiter.acquire(
            model=config.model,
            limits=model_limits,
            estimated_tokens=config.estimated_tokens,
            busy_threshold_seconds=config.busy_threshold_seconds,
            job_id=job_id,
        )
        admitted_at = time.perf_counter()
        response = await client.responses.create(
            model=config.model,
            input=config.prompt,
            max_output_tokens=config.max_output_tokens,
        )
        provider_finished_at = time.perf_counter()
    except Exception as exc:
        if admitted_at is not None:
            provider_finished_at = time.perf_counter()
        captured_error = exc
    finally:
        if lease is not None:
            try:
                await lease.release()
            except Exception as exc:
                release_error = exc

    finished_at = time.perf_counter()
    waited_seconds = None if lease is None else lease.waited_seconds
    provider_runtime_seconds = None
    if admitted_at is not None and provider_finished_at is not None:
        provider_runtime_seconds = provider_finished_at - admitted_at

    if response is not None and captured_error is None and release_error is None:
        input_tokens, output_tokens, total_tokens = _extract_usage(response)
        output_file = responses_dir / f"{job_id}.md"
        output_file.write_text(_response_text(response), encoding="utf-8")
        counters.completed += 1
        return AgentResult(
            agent_index=agent_index,
            job_id=job_id,
            ok=True,
            waited_seconds=waited_seconds,
            provider_runtime_seconds=provider_runtime_seconds,
            wall_clock_seconds=finished_at - submitted_at,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            response_id=getattr(response, "id", None),
            output_file=str(output_file),
            error_type=None,
            error_message=None,
        )

    counters.failed += 1
    failure = release_error if captured_error is None else captured_error
    failure_type = None if failure is None else type(failure).__name__
    failure_message = None if failure is None else str(failure) or failure_type
    if captured_error is not None and release_error is not None:
        failure_message = (
            f"{failure_message}; release_error={type(release_error).__name__}: {release_error}"
        )

    return AgentResult(
        agent_index=agent_index,
        job_id=job_id,
        ok=False,
        waited_seconds=waited_seconds,
        provider_runtime_seconds=provider_runtime_seconds,
        wall_clock_seconds=finished_at - submitted_at,
        input_tokens=None,
        output_tokens=None,
        total_tokens=None,
        response_id=None,
        output_file=None,
        error_type=failure_type,
        error_message=failure_message,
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


def _maybe_write_plot(path: Path, samples: list[SnapshotSample]) -> bool:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return False

    elapsed = [sample.elapsed_seconds for sample in samples]
    queued = [sample.queued_jobs for sample in samples]
    running = [sample.running_jobs for sample in samples]

    figure, axis = plt.subplots(figsize=(10, 6))
    axis.step(elapsed, queued, where="post", linewidth=2.0, label="queued jobs", color="#bb5500")
    axis.step(
        elapsed,
        running,
        where="post",
        linewidth=2.0,
        label="running jobs",
        color="#005f99",
    )
    axis.set_title("Essential rate limiter live queue vs running jobs")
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
    config: LiveOpenAIConfig,
    namespace: str,
    elapsed_seconds: float,
    samples: list[SnapshotSample],
    results: list[AgentResult],
    summary_path: Path,
    snapshot_csv_path: Path,
    results_json_path: Path,
    responses_dir: Path,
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
        float(result.total_tokens)
        for result in successful
        if result.total_tokens is not None
    ]
    peak_queued = max((sample.queued_jobs for sample in samples), default=0)
    peak_running = max((sample.running_jobs for sample in samples), default=0)

    return {
        "model": config.model,
        "namespace": namespace,
        "redis_url": config.redis_url,
        "prompt": config.prompt,
        "agent_count": config.agent_count,
        "max_output_tokens": config.max_output_tokens,
        "estimated_tokens": config.estimated_tokens,
        "rpm": config.rpm,
        "tpm": config.tpm,
        "rpd": config.rpd,
        "busy_threshold_seconds": config.busy_threshold_seconds,
        "sample_interval_seconds": config.sample_interval_seconds,
        "elapsed_seconds": elapsed_seconds,
        "successful_agents": len(successful),
        "failed_agents": len(failed),
        "average_waited_seconds": _average(waited),
        "average_provider_runtime_seconds": _average(runtimes),
        "average_total_tokens": _average(total_tokens),
        "peak_queued_jobs": peak_queued,
        "peak_running_jobs": peak_running,
        "sample_count": len(samples),
        "artifacts": {
            "summary_json": str(summary_path),
            "snapshot_csv": str(snapshot_csv_path),
            "results_json": str(results_json_path),
            "responses_dir": str(responses_dir),
            "queue_plot_png": None if plot_path is None else str(plot_path),
        },
    }


async def test_live_openai_50_agent_poem_burst_generates_queue_metrics(
    redis_client: object,
    tmp_path: Path,
) -> None:
    openai_module = pytest.importorskip("openai")
    dotenv = _read_dotenv(ROOT / ".env")
    config = _build_config(dotenv, tmp_path)
    namespace = f"erl-live-openai-{uuid.uuid4().hex}"
    run_dir = config.artifact_root / namespace
    responses_dir = run_dir / "responses"
    responses_dir.mkdir(parents=True, exist_ok=True)

    snapshot_csv_path = run_dir / "snapshot_samples.csv"
    results_json_path = run_dir / "agent_results.json"
    summary_path = run_dir / "summary.json"
    plot_path = run_dir / "queue_running_jobs.png"

    worker_limiter = DistributedRateLimiter.redis_from_url(config.redis_url, namespace=namespace)
    observer_limiter = DistributedRateLimiter.redis_from_url(config.redis_url, namespace=namespace)
    client = openai_module.AsyncOpenAI(api_key=config.api_key, max_retries=0)

    model_limits = ModelLimits(rpm=config.rpm, tpm=config.tpm, rpd=config.rpd)
    counters = ProgressCounters()
    samples: list[SnapshotSample] = []
    started_at = time.perf_counter()
    stop_event = asyncio.Event()
    sampler_task = asyncio.create_task(
        _sample_snapshots(
            observer_limiter,
            model=config.model,
            counters=counters,
            samples=samples,
            started_at=started_at,
            stop_event=stop_event,
            sample_interval_seconds=config.sample_interval_seconds,
        )
    )

    try:
        results = await asyncio.gather(
            *(
                _run_agent(
                    agent_index=index,
                    client=client,
                    limiter=worker_limiter,
                    config=config,
                    model_limits=model_limits,
                    responses_dir=responses_dir,
                    counters=counters,
                )
                for index in range(1, config.agent_count + 1)
            )
        )
        stop_event.set()
        await asyncio.wait_for(sampler_task, timeout=max(10.0, config.sample_interval_seconds * 5))
    finally:
        stop_event.set()
        if not sampler_task.done():
            sampler_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await sampler_task
        await client.close()
        await worker_limiter.aclose()
        await observer_limiter.aclose()
        await _delete_namespace(redis_client, namespace)

    elapsed_seconds = time.perf_counter() - started_at
    assert samples, "Expected at least one snapshot sample"

    _write_snapshot_csv(snapshot_csv_path, samples)
    _write_results_json(results_json_path, results)
    plot_written = _maybe_write_plot(plot_path, samples)
    summary = _build_summary(
        config=config,
        namespace=namespace,
        elapsed_seconds=elapsed_seconds,
        samples=samples,
        results=results,
        summary_path=summary_path,
        snapshot_csv_path=snapshot_csv_path,
        results_json_path=results_json_path,
        responses_dir=responses_dir,
        plot_path=plot_path if plot_written else None,
    )
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

    failed = [result for result in results if not result.ok]
    if failed:
        pytest.fail(
            f"{len(failed)} of {config.agent_count} live OpenAI agents failed. "
            f"See {summary_path} for details."
        )

    assert summary_path.exists()
    assert snapshot_csv_path.exists()
    assert results_json_path.exists()