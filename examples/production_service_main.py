# ruff: noqa: E402
from __future__ import annotations

import asyncio
import logging
import math
import os
import random
import threading
import time
import uuid
from dataclasses import dataclass

from _example_utils import ensure_src_on_path

ensure_src_on_path()

from model_rate_semaphore import (
    PrometheusStatisticsExporter,
    RateSemaphore,
    configure_otel_tracing,
    configure_structured_logging,
    flush_structured_log_summaries,
    start_operation_span,
)

SERVICE_NAME = os.getenv("OTEL_SERVICE_NAME", "model-rate-semaphore-production")
REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")
MRS_NAMESPACE = os.getenv("MRS_NAMESPACE", "mrs-production")
OTLP_GRPC_ENDPOINT = os.getenv("OTLP_GRPC_ENDPOINT", "http://alloy:4317")
LOG_FILE_PATH = os.getenv("LOG_FILE_PATH")
METRICS_PORT = int(os.getenv("METRICS_PORT", "8001"))
PROMETHEUS_REFRESH_SECONDS = float(os.getenv("PROMETHEUS_REFRESH_SECONDS", "2.0"))
JOB_EVENT_LOG_MODE = os.getenv("JOB_EVENT_LOG_MODE", "summary")
JOB_EVENT_SUMMARY_INTERVAL_SECONDS = float(
    os.getenv("JOB_EVENT_SUMMARY_INTERVAL_SECONDS", "1.0")
)
SERVICE_WORKERS = max(1, int(os.getenv("SERVICE_WORKERS", "8")))
SERVICE_QUEUE_MAX_SIZE = max(
    SERVICE_WORKERS,
    int(os.getenv("SERVICE_QUEUE_MAX_SIZE", "256")),
)
JOB_SUBMIT_INTERVAL_SECONDS = max(
    0.01,
    float(os.getenv("JOB_SUBMIT_INTERVAL_SECONDS", "0.2")),
)
SERVICE_STATS_LOG_INTERVAL_SECONDS = max(
    1.0,
    float(os.getenv("SERVICE_STATS_LOG_INTERVAL_SECONDS", "15.0")),
)
SIMULATED_RATE_LIMIT_EVERY = max(0, int(os.getenv("SIMULATED_RATE_LIMIT_EVERY", "17")))
SIMULATED_FAILURE_EVERY = max(0, int(os.getenv("SIMULATED_FAILURE_EVERY", "29")))
SERVICE_RUN_ID = os.getenv("SERVICE_RUN_ID", uuid.uuid4().hex[:10])

OPENAI_MODEL_FAMILY = os.getenv("OPENAI_MODEL_FAMILY", "openai:gpt-5-mini")
OPENAI_RPM = float(os.getenv("OPENAI_RPM", "500"))
OPENAI_TPM = float(os.getenv("OPENAI_TPM", "200000"))
OPENAI_UTILIZATION_FRACTION = float(os.getenv("OPENAI_UTILIZATION_FRACTION", "0.9"))
OPENAI_MAX_CONCURRENCY_FRACTION = max(
    0.0,
    float(os.getenv("OPENAI_MAX_CONCURRENCY_FRACTION", "0.1")),
)

GEMINI_MODEL_FAMILY = os.getenv("GEMINI_MODEL_FAMILY", "google:gemini-2.5-flash")
GEMINI_RPM = float(os.getenv("GOOGLE_RPM", os.getenv("GEMINI_RPM", "500")))
GEMINI_TPM = float(os.getenv("GOOGLE_TPM", os.getenv("GEMINI_TPM", "200000")))
GEMINI_UTILIZATION_FRACTION = float(os.getenv("GEMINI_UTILIZATION_FRACTION", "0.9"))
GEMINI_MAX_CONCURRENCY_FRACTION = max(
    0.0,
    float(os.getenv("GEMINI_MAX_CONCURRENCY_FRACTION", "0.1")),
)

LOGGER = logging.getLogger("model_rate_semaphore.production")
RNG = random.Random(42)


@dataclass(frozen=True, slots=True)
class FamilyConfig:
    model_family: str
    rpm: float
    tpm: float
    utilization_fraction: float
    max_concurrency_fraction: float = 0.1
    adaptive_limit_range_fraction: float = 0.2
    adaptive_adjustment_step_fraction: float = 0.05

    def model_limits(self) -> dict[str, float | int]:
        limits: dict[str, float | int] = {
            "RPM": self.rpm,
            "TPM": self.tpm,
            "utilization_fraction": self.utilization_fraction,
            "adaptive_limit_range_fraction": self.adaptive_limit_range_fraction,
            "adaptive_adjustment_step_fraction": self.adaptive_adjustment_step_fraction,
        }
        if self.max_concurrency_fraction > 0.0:
            limits["max_concurrency"] = max(
                1,
                math.ceil(self.rpm * self.max_concurrency_fraction),
            )
        return limits


@dataclass(frozen=True, slots=True)
class InferenceJob:
    sequence_number: int
    job_id: str
    model_family: str
    estimated_tokens: int


class ProviderRateLimitError(RuntimeError):
    def __init__(self, retry_after_seconds: float) -> None:
        self.retry_after_seconds = retry_after_seconds
        super().__init__(f"provider rate limited; retry after {retry_after_seconds:.2f}s")


FAMILY_CONFIGS: dict[str, FamilyConfig] = {
    OPENAI_MODEL_FAMILY: FamilyConfig(
        model_family=OPENAI_MODEL_FAMILY,
        rpm=OPENAI_RPM,
        tpm=OPENAI_TPM,
        utilization_fraction=OPENAI_UTILIZATION_FRACTION,
        max_concurrency_fraction=OPENAI_MAX_CONCURRENCY_FRACTION,
    ),
    GEMINI_MODEL_FAMILY: FamilyConfig(
        model_family=GEMINI_MODEL_FAMILY,
        rpm=GEMINI_RPM,
        tpm=GEMINI_TPM,
        utilization_fraction=GEMINI_UTILIZATION_FRACTION,
        max_concurrency_fraction=GEMINI_MAX_CONCURRENCY_FRACTION,
    ),
}
FAMILY_NAMES = tuple(FAMILY_CONFIGS)


class GlobalLimiterRuntime:
    """Process-local singleton around the Redis-backed semaphore and telemetry tasks."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._limiter: RateSemaphore | None = None
        self._exporter: PrometheusStatisticsExporter | None = None
        self._exporter_task: asyncio.Task[None] | None = None
        self._metrics_server_started = False

    async def start(self) -> RateSemaphore:
        with self._lock:
            if self._limiter is None:
                self._limiter = RateSemaphore.redis_from_url(
                    REDIS_URL,
                    namespace=MRS_NAMESPACE,
                )
            limiter = self._limiter

            if self._exporter is None:
                self._exporter = PrometheusStatisticsExporter()
            exporter = self._exporter

            if not self._metrics_server_started:
                exporter.start_http_server(METRICS_PORT)
                self._metrics_server_started = True

            if self._exporter_task is None or self._exporter_task.done():
                self._exporter_task = asyncio.create_task(
                    exporter.run(limiter, interval_seconds=PROMETHEUS_REFRESH_SECONDS),
                    name="model-rate-semaphore-prometheus-exporter",
                )

            return limiter

    async def get(self) -> RateSemaphore:
        with self._lock:
            limiter = self._limiter
            exporter_task = self._exporter_task
        if limiter is not None and exporter_task is not None and not exporter_task.done():
            return limiter
        return await self.start()

    async def shutdown(self) -> None:
        with self._lock:
            exporter_task = self._exporter_task
            limiter = self._limiter
            self._exporter_task = None
            self._limiter = None

        if exporter_task is not None:
            exporter_task.cancel()
            await asyncio.gather(exporter_task, return_exceptions=True)
        if limiter is not None:
            await limiter.aclose()


GLOBAL_LIMITER = GlobalLimiterRuntime()


def _configure_observability() -> None:
    configure_structured_logging(
        service_name=SERVICE_NAME,
        log_file_path=LOG_FILE_PATH,
        job_event_log_mode=JOB_EVENT_LOG_MODE,
        job_event_summary_interval_seconds=JOB_EVENT_SUMMARY_INTERVAL_SECONDS,
    )
    if OTLP_GRPC_ENDPOINT:
        configure_otel_tracing(
            service_name=SERVICE_NAME,
            endpoint=OTLP_GRPC_ENDPOINT,
            sampling_ratio=float(os.getenv("OTEL_SAMPLING_RATIO", "0.05")),
        )


async def _invoke_provider(job: InferenceJob) -> int:
    with start_operation_span(
        "model_rate_semaphore.production.provider_call",
        attributes={
            "service.run_id": SERVICE_RUN_ID,
            "job.id": job.job_id,
            "model_rate_semaphore.model_family": job.model_family,
            "model_rate_semaphore.estimated_tokens": job.estimated_tokens,
        },
    ):
        await asyncio.sleep(RNG.uniform(0.35, 1.4))

        if SIMULATED_RATE_LIMIT_EVERY > 0 and job.sequence_number % SIMULATED_RATE_LIMIT_EVERY == 0:
            raise ProviderRateLimitError(retry_after_seconds=RNG.uniform(1.0, 4.0))
        if SIMULATED_FAILURE_EVERY > 0 and job.sequence_number % SIMULATED_FAILURE_EVERY == 0:
            raise RuntimeError("simulated upstream provider failure")

        return max(1, int(job.estimated_tokens * RNG.uniform(0.75, 1.15)))


async def process_job(job: InferenceJob, *, worker_name: str) -> None:
    limiter = await GLOBAL_LIMITER.get()
    family_config = FAMILY_CONFIGS[job.model_family]

    with start_operation_span(
        "model_rate_semaphore.production.process_job",
        attributes={
            "service.run_id": SERVICE_RUN_ID,
            "worker.name": worker_name,
            "job.id": job.job_id,
            "model_rate_semaphore.model_family": job.model_family,
            "model_rate_semaphore.estimated_tokens": job.estimated_tokens,
        },
    ):
        async with limiter.acquire(
            model_family=job.model_family,
            model_limits=family_config.model_limits(),
            estimated_tokens=job.estimated_tokens,
            job_id=job.job_id,
        ) as lease:
            started_at = time.perf_counter()
            try:
                actual_tokens = await _invoke_provider(job)
            except ProviderRateLimitError as exc:
                runtime_seconds = time.perf_counter() - started_at
                status = await lease.fail(
                    str(exc),
                    actual_tokens=job.estimated_tokens,
                    rate_limited=True,
                    retry_after_seconds=exc.retry_after_seconds,
                )
                LOGGER.warning(
                    "provider request rate limited",
                    extra={
                        "event": "service.job.rate_limited",
                        "service_name": SERVICE_NAME,
                        "service_run_id": SERVICE_RUN_ID,
                        "worker_name": worker_name,
                        "job_id": job.job_id,
                        "model_family": job.model_family,
                        "waited_seconds": round(lease.waited_seconds, 4),
                        "runtime_seconds": round(runtime_seconds, 4),
                        "retry_after_seconds": exc.retry_after_seconds,
                        "state": status.state,
                    },
                )
                return
            except Exception as exc:
                runtime_seconds = time.perf_counter() - started_at
                status = await lease.fail(
                    str(exc),
                    actual_tokens=job.estimated_tokens,
                    rate_limited=False,
                )
                LOGGER.exception(
                    "provider request failed",
                    extra={
                        "event": "service.job.failed",
                        "service_name": SERVICE_NAME,
                        "service_run_id": SERVICE_RUN_ID,
                        "worker_name": worker_name,
                        "job_id": job.job_id,
                        "model_family": job.model_family,
                        "waited_seconds": round(lease.waited_seconds, 4),
                        "runtime_seconds": round(runtime_seconds, 4),
                        "state": status.state,
                    },
                )
                return

            runtime_seconds = time.perf_counter() - started_at
            status = await lease.complete(actual_tokens=actual_tokens)
            LOGGER.info(
                "provider request completed",
                extra={
                    "event": "service.job.completed",
                    "service_name": SERVICE_NAME,
                    "service_run_id": SERVICE_RUN_ID,
                    "worker_name": worker_name,
                    "job_id": job.job_id,
                    "model_family": job.model_family,
                    "waited_seconds": round(lease.waited_seconds, 4),
                    "runtime_seconds": round(runtime_seconds, 4),
                    "actual_tokens": actual_tokens,
                    "running_jobs_in_family": status.running_jobs_in_family,
                    "adaptive_multiplier": round(status.adaptive_multiplier, 4),
                    "state": status.state,
                },
            )


async def producer(queue: asyncio.Queue[InferenceJob]) -> None:
    sequence_number = 0
    while True:
        sequence_number += 1
        model_family = FAMILY_NAMES[(sequence_number - 1) % len(FAMILY_NAMES)]
        estimated_tokens = RNG.randint(600, 1800)
        job = InferenceJob(
            sequence_number=sequence_number,
            job_id=f"svc-{SERVICE_RUN_ID}-{sequence_number}",
            model_family=model_family,
            estimated_tokens=estimated_tokens,
        )
        await queue.put(job)
        await asyncio.sleep(JOB_SUBMIT_INTERVAL_SECONDS)


async def worker(worker_index: int, queue: asyncio.Queue[InferenceJob]) -> None:
    worker_name = f"worker-{worker_index}"
    while True:
        job = await queue.get()
        try:
            await process_job(job, worker_name=worker_name)
        finally:
            queue.task_done()


async def log_service_statistics() -> None:
    limiter = await GLOBAL_LIMITER.get()
    while True:
        await asyncio.sleep(SERVICE_STATS_LOG_INTERVAL_SECONDS)
        stats = await limiter.get_statistics()
        LOGGER.info(
            "service statistics",
            extra={
                "event": "service.stats",
                "service_name": SERVICE_NAME,
                "service_run_id": SERVICE_RUN_ID,
                "queued_jobs": stats.queued_jobs,
                "running_jobs": stats.running_jobs,
                "submitted_jobs": stats.submitted_jobs,
                "completed_jobs": stats.completed_jobs,
                "failed_jobs": stats.failed_jobs,
                "rate_limited_jobs": stats.rate_limited_jobs,
                "average_wait_seconds": round(stats.average_wait_seconds, 4),
                "average_running_seconds": round(stats.average_running_seconds, 4),
            },
        )


async def main() -> None:
    _configure_observability()
    await GLOBAL_LIMITER.start()

    queue: asyncio.Queue[InferenceJob] = asyncio.Queue(maxsize=SERVICE_QUEUE_MAX_SIZE)
    producer_task = asyncio.create_task(producer(queue), name="production-service-producer")
    stats_task = asyncio.create_task(
        log_service_statistics(),
        name="production-service-stats",
    )
    worker_tasks = [
        asyncio.create_task(worker(index, queue), name=f"production-service-worker-{index}")
        for index in range(1, SERVICE_WORKERS + 1)
    ]

    LOGGER.info(
        "starting production service example",
        extra={
            "event": "service.start",
            "service_name": SERVICE_NAME,
            "service_run_id": SERVICE_RUN_ID,
            "redis_url": REDIS_URL,
            "namespace": MRS_NAMESPACE,
            "metrics_port": METRICS_PORT,
            "worker_count": SERVICE_WORKERS,
            "queue_max_size": SERVICE_QUEUE_MAX_SIZE,
            "families": ",".join(FAMILY_NAMES),
            "file_logging_enabled": LOG_FILE_PATH is not None,
        },
    )

    try:
        await asyncio.gather(producer_task, stats_task, *worker_tasks)
    finally:
        producer_task.cancel()
        stats_task.cancel()
        for task in worker_tasks:
            task.cancel()
        await asyncio.gather(producer_task, stats_task, *worker_tasks, return_exceptions=True)
        flush_structured_log_summaries()
        await GLOBAL_LIMITER.shutdown()


if __name__ == "__main__":
    asyncio.run(main())