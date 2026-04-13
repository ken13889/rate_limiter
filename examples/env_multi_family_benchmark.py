# ruff: noqa: E402
from __future__ import annotations

import asyncio
import logging
import os
import time
from dataclasses import dataclass

from _example_utils import (
    clamp_total_requests,
    ensure_src_on_path,
    load_dotenv_if_present,
)

ensure_src_on_path()

from model_rate_semaphore import RateSemaphore, StatisticsSnapshot

load_dotenv_if_present()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
LOGGER = logging.getLogger("env_multi_family_benchmark")


@dataclass(slots=True)
class CallResult:
    index: int
    model_family: str
    waited_seconds: float
    runtime_seconds: float
    state: str
    actual_tokens: int
    rate_limited: bool


def _parse_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    return float(raw)


def _parse_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    return int(raw)


def _collect_models() -> list[str]:
    explicit_models = [
        item.strip()
        for item in os.getenv("BENCHMARK_MODELS", "").split(",")
        if item.strip()
    ]
    if explicit_models:
        return explicit_models

    models = [
        os.getenv("OPENAI_DEFAULT_MODEL", "").strip(),
        os.getenv("GOOGLE_DEFAULT_MODEL", "").strip(),
    ]
    resolved = [model for model in models if model]
    if resolved:
        return resolved
    return ["openai:gpt-5-mini", "google:gemini-2.5-flash-lite"]


def _limits_for_model(model_name: str) -> dict[str, float]:
    provider = model_name.partition(":")[0]
    if provider == "openai":
        rpm = _parse_float("OPENAI_RPM", 120.0)
        tpm = _parse_float("OPENAI_TPM", 120_000.0)
    elif provider == "google":
        rpm = _parse_float("GOOGLE_RPM", 120.0)
        tpm = _parse_float("GOOGLE_TPM", 120_000.0)
    else:
        rpm = _parse_float("DEFAULT_RPM", 120.0)
        tpm = _parse_float("DEFAULT_TPM", 120_000.0)

    return {
        "RPM": rpm,
        "TPM": tpm,
        "utilization_fraction": _parse_float("UTILIZATION_FRACTION", 0.95),
        "adaptive_limit_range_fraction": _parse_float(
            "ADAPTIVE_LIMIT_RANGE_FRACTION",
            0.2,
        ),
        "adaptive_adjustment_step_fraction": _parse_float(
            "ADAPTIVE_ADJUSTMENT_STEP_FRACTION",
            0.05,
        ),
        "burst_seconds": _parse_float("BURST_SECONDS", 0.0),
    }


def _estimated_tokens_for(index: int) -> int:
    return 500 + ((index * 173) % 1_800)


def _runtime_for(index: int) -> float:
    return 0.20 + (((index * 37) % 90) / 100)


def _actual_tokens_for(index: int, estimated_tokens: int) -> int:
    multiplier = 0.72 + (((index * 11) % 35) / 100)
    return max(1, int(estimated_tokens * multiplier))


def _requested_total_calls() -> int:
    requested = _parse_int("TOTAL_REQUESTS", 40)
    bounded = clamp_total_requests(requested)
    if bounded != requested:
        LOGGER.info(
            "capping benchmark requests at %s even though TOTAL_REQUESTS=%s",
            bounded,
            requested,
        )
    return bounded


def _print_summary(*, elapsed_seconds: float, stats: StatisticsSnapshot) -> None:
    throughput = stats.finished_running_jobs / elapsed_seconds if elapsed_seconds > 0 else 0.0
    LOGGER.info(
        (
            "benchmark summary total_elapsed=%.3fs throughput=%.2f jobs/s "
            "submitted=%s started=%s completed=%s failed=%s rate_limited=%s "
            "avg_wait=%.3fs avg_runtime=%.3fs"
        ),
        elapsed_seconds,
        throughput,
        stats.submitted_jobs,
        stats.started_jobs,
        stats.completed_jobs,
        stats.failed_jobs,
        stats.rate_limited_jobs,
        stats.average_wait_seconds,
        stats.average_running_seconds,
    )
    for family in stats.families:
        LOGGER.info(
            (
                "family summary family=%s submitted=%s completed=%s failed=%s "
                "rate_limited=%s avg_wait=%.3fs avg_runtime=%.3fs queued=%s running=%s"
            ),
            family.model_family,
            family.submitted_jobs,
            family.completed_jobs,
            family.failed_jobs,
            family.rate_limited_jobs,
            family.average_wait_seconds,
            family.average_running_seconds,
            family.queued_jobs,
            family.running_jobs,
        )


async def run_one(index: int, model_name: str, limiter: RateSemaphore) -> CallResult:
    estimated_tokens = _estimated_tokens_for(index)
    runtime_seconds = _runtime_for(index)
    actual_tokens = _actual_tokens_for(index, estimated_tokens)
    rate_limited = index % 17 == 0
    failure_message: str | None = None
    if rate_limited:
        failure_message = "simulated 429"
    elif index % 23 == 0:
        failure_message = "simulated provider error"

    LOGGER.info(
        "submitting call index=%s model=%s estimated_tokens=%s runtime_target=%.3fs",
        index,
        model_name,
        estimated_tokens,
        runtime_seconds,
    )
    permit = await limiter.wait(
        model_family=model_name,
        model_limits=_limits_for_model(model_name),
        estimated_tokens=estimated_tokens,
        job_id=f"benchmark-{index}",
    )
    LOGGER.info(
        "admitted call index=%s model=%s job_id=%s waited=%.3fs",
        index,
        model_name,
        permit.job_id,
        permit.waited_seconds,
    )

    await asyncio.sleep(runtime_seconds)
    status = await limiter.release(
        permit.job_id,
        actual_tokens=actual_tokens,
        rate_limited=rate_limited,
        failure_message=failure_message,
    )
    LOGGER.info(
        (
            "completed call index=%s model=%s state=%s waited=%.3fs runtime=%.3fs "
            "actual_tokens=%s rate_limited=%s"
        ),
        index,
        model_name,
        status.state,
        permit.waited_seconds,
        runtime_seconds,
        actual_tokens,
        rate_limited,
    )
    return CallResult(
        index=index,
        model_family=model_name,
        waited_seconds=permit.waited_seconds,
        runtime_seconds=runtime_seconds,
        state=str(status.state),
        actual_tokens=actual_tokens,
        rate_limited=rate_limited,
    )


async def main() -> None:
    models = _collect_models()
    total_requests = _requested_total_calls()
    redis_url = os.getenv("REDIS_URL")
    limiter = RateSemaphore.redis_from_url(redis_url) if redis_url else RateSemaphore.memory()

    LOGGER.info(
        "starting env benchmark backend=%s total_requests=%s models=%s",
        "redis" if redis_url else "memory",
        total_requests,
        ", ".join(models),
    )
    started_at = time.perf_counter()
    try:
        tasks = [
            asyncio.create_task(run_one(index, models[index % len(models)], limiter))
            for index in range(1, total_requests + 1)
        ]
        await asyncio.gather(*tasks)
        stats = await limiter.get_statistics()
    finally:
        await limiter.aclose()

    elapsed_seconds = time.perf_counter() - started_at
    _print_summary(elapsed_seconds=elapsed_seconds, stats=stats)


if __name__ == "__main__":
    asyncio.run(main())