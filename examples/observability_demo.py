# ruff: noqa: E402
from __future__ import annotations

import asyncio
import logging
import os
import random
import uuid

from _example_utils import ensure_src_on_path

ensure_src_on_path()

from model_rate_semaphore import (
    PrometheusStatisticsExporter,
    RateSemaphore,
    configure_otel_tracing,
    configure_structured_logging,
    start_operation_span,
)

FAMILIES = ("gpt-5-nano", "gpt-4.1-mini")
LIMITS = {
    "RPM": 240,
    "TPM": 240_000,
    "utilization_fraction": 0.95,
    "adaptive_limit_range_fraction": 0.2,
    "adaptive_adjustment_step_fraction": 0.05,
}

LOGGER = logging.getLogger("model_rate_semaphore.demo")
RNG = random.Random(42)


def _resolve_demo_run_id() -> str:
    configured_run_id = os.getenv("DEMO_RUN_ID", "").strip()
    if configured_run_id:
        return configured_run_id
    return uuid.uuid4().hex[:10]


def _build_demo_job_id(*, run_id: str, job_number: int) -> str:
    return f"demo-{run_id}-{job_number}"


async def run_job(
    limiter: RateSemaphore,
    *,
    family: str,
    run_id: str,
    job_number: int,
) -> None:
    estimated_tokens = RNG.randint(400, 1200)
    requested_job_id = _build_demo_job_id(run_id=run_id, job_number=job_number)
    with start_operation_span(
        "model_rate_semaphore_demo.job",
        attributes={
            "model_rate_semaphore_demo.job_number": job_number,
            "model_rate_semaphore_demo.model_family": family,
            "model_rate_semaphore_demo.estimated_tokens": estimated_tokens,
        },
    ):
        permit = await limiter.wait(
            model_family=family,
            model_limits=LIMITS,
            estimated_tokens=estimated_tokens,
            job_id=requested_job_id,
        )

        runtime_seconds = RNG.uniform(0.25, 1.5)
        await asyncio.sleep(runtime_seconds)

        actual_tokens = max(1, int(estimated_tokens * RNG.uniform(0.7, 1.15)))
        rate_limited = job_number % 11 == 0
        failure_message: str | None = None
        if rate_limited:
            failure_message = "simulated 429"
        elif job_number % 13 == 0:
            failure_message = "simulated provider error"

        status = await limiter.release(
            permit.job_id,
            actual_tokens=actual_tokens,
            rate_limited=rate_limited,
            failure_message=failure_message,
        )
        LOGGER.debug(
            "demo job completed",
            extra={
                "event": "demo.job",
                "demo_run_id": run_id,
                "job_id": permit.job_id,
                "model_family": family,
                "waited_seconds": round(permit.waited_seconds, 4),
                "runtime_seconds": round(runtime_seconds, 4),
                "state": status.state,
                "actual_tokens": actual_tokens,
                "rate_limited": rate_limited,
            },
        )


async def generate_load(limiter: RateSemaphore, *, run_id: str) -> None:
    background_tasks: set[asyncio.Task[None]] = set()
    job_number = 0
    try:
        while True:
            job_number += 1
            family = FAMILIES[job_number % len(FAMILIES)]
            task = asyncio.create_task(
                run_job(limiter, family=family, run_id=run_id, job_number=job_number)
            )
            background_tasks.add(task)
            task.add_done_callback(background_tasks.discard)
            await asyncio.sleep(0.25)
    finally:
        for task in background_tasks:
            task.cancel()
        await asyncio.gather(*background_tasks, return_exceptions=True)


async def main() -> None:
    service_name = os.getenv("OTEL_SERVICE_NAME", "model-rate-semaphore-demo")
    run_id = _resolve_demo_run_id()
    log_file_path = os.getenv(
        "LOG_FILE_PATH",
        "/var/log/model-rate-semaphore/demo.log",
    )
    configure_structured_logging(
        service_name=service_name,
        log_file_path=log_file_path,
        job_event_log_mode=os.getenv("JOB_EVENT_LOG_MODE", "summary"),
        job_event_summary_interval_seconds=float(
            os.getenv("JOB_EVENT_SUMMARY_INTERVAL_SECONDS", "1.0")
        ),
    )
    otlp_endpoint = os.getenv("OTLP_GRPC_ENDPOINT")
    if otlp_endpoint:
        configure_otel_tracing(service_name=service_name, endpoint=otlp_endpoint)

    limiter = RateSemaphore.redis_from_url(
        os.getenv("REDIS_URL", "redis://localhost:6379/0"),
        namespace=os.getenv("MRS_NAMESPACE", "mrs-observability"),
    )
    LOGGER.info(
        "starting observability demo",
        extra={
            "event": "demo.start",
            "demo_run_id": run_id,
        },
    )
    exporter = PrometheusStatisticsExporter()
    exporter.start_http_server(int(os.getenv("METRICS_PORT", "8000")))
    refresh_interval = float(os.getenv("PROMETHEUS_REFRESH_SECONDS", "2.0"))

    refresh_task = asyncio.create_task(
        exporter.run(limiter, interval_seconds=refresh_interval)
    )
    try:
        await generate_load(limiter, run_id=run_id)
    finally:
        refresh_task.cancel()
        await asyncio.gather(refresh_task, return_exceptions=True)
        await limiter.aclose()


if __name__ == "__main__":
    asyncio.run(main())
