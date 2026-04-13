from __future__ import annotations

import asyncio
import atexit
import json
import logging
import os
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from logging.handlers import RotatingFileHandler
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from .types import FamilyStatistics, JobState, StatisticsSnapshot

if TYPE_CHECKING:
    from prometheus_client import CollectorRegistry, Gauge

    from .limiter import RateSemaphore
else:
    CollectorRegistry = Any
    Gauge = Any


_TRACING_ENABLED = False
type JobEventLogMode = Literal["summary", "per_job", "anomalies_only"]
_JOB_EVENT_LOG_MODE: JobEventLogMode = "summary"
_JOB_EVENT_SUMMARY_INTERVAL_NS = 1_000_000_000


@lru_cache(maxsize=1)
def _load_trace_module() -> Any | None:
    try:
        from opentelemetry import trace as otel_trace
    except ModuleNotFoundError:  # pragma: no cover - optional dependency path
        return None
    return otel_trace


def is_tracing_enabled() -> bool:
    return _TRACING_ENABLED and _load_trace_module() is not None


def _normalize_log_level(level: int | str) -> int:
    if isinstance(level, int):
        return level
    normalized = logging.getLevelNamesMapping().get(level.upper())
    if normalized is None:
        raise ValueError(f"unsupported log level: {level!r}")
    return normalized


def _normalize_job_event_log_mode(mode: str) -> JobEventLogMode:
    normalized = mode.strip().lower()
    if normalized not in {"summary", "per_job", "anomalies_only"}:
        raise ValueError(
            "job_event_log_mode must be one of: 'summary', 'per_job', 'anomalies_only'"
        )
    return normalized  # type: ignore[return-value]


@dataclass(slots=True)
class _JobEventSummaryWindow:
    window_started_ns: int
    admitted_jobs: int = 0
    completed_jobs: int = 0
    failed_jobs: int = 0
    rate_limited_jobs: int = 0
    total_wait_seconds: float = 0.0
    max_wait_seconds: float = 0.0
    total_actual_tokens: int = 0
    actual_token_samples: int = 0

    def has_events(self) -> bool:
        return (
            self.admitted_jobs > 0
            or self.completed_jobs > 0
            or self.failed_jobs > 0
            or self.rate_limited_jobs > 0
        )


class _PassiveJobEventLogger:
    def __init__(
        self,
        *,
        time_ns: Callable[[], int] | None = None,
    ) -> None:
        self._time_ns = time_ns or time.monotonic_ns
        self._lock = threading.Lock()
        self._windows: dict[str, _JobEventSummaryWindow] = {}

    def configure(
        self,
        *,
        mode: JobEventLogMode,
        summary_interval_seconds: float,
    ) -> None:
        global _JOB_EVENT_LOG_MODE, _JOB_EVENT_SUMMARY_INTERVAL_NS

        if summary_interval_seconds <= 0:
            raise ValueError("job_event_summary_interval_seconds must be > 0")

        with self._lock:
            _JOB_EVENT_LOG_MODE = mode
            _JOB_EVENT_SUMMARY_INTERVAL_NS = int(summary_interval_seconds * 1_000_000_000)
            self._windows.clear()

    def emit_admission(
        self,
        logger: logging.Logger,
        *,
        backend: str,
        model_family: str,
        estimated_tokens: int,
        timeout_seconds: float | None,
        requested_job_id: str | None,
        job_id: str,
        waited_seconds: float,
        model_name: str | None = None,
    ) -> None:
        mode = _JOB_EVENT_LOG_MODE
        if mode == "per_job":
            if logger.isEnabledFor(logging.INFO):
                logger.info(
                    "rate semaphore job admitted",
                    extra={
                        "event": "semaphore.admitted",
                        "backend": backend,
                        "model_family": model_family,
                        "model_name": model_name,
                        "estimated_tokens": estimated_tokens,
                        "timeout_seconds": timeout_seconds,
                        "requested_job_id": requested_job_id,
                        "job_id": job_id,
                        "waited_seconds": waited_seconds,
                    },
                )
            return

        if mode == "anomalies_only" or not logger.isEnabledFor(logging.INFO):
            return

        self._record_window_event(
            logger,
            backend=backend,
            waited_seconds=waited_seconds,
        )

    def emit_release(
        self,
        logger: logging.Logger,
        *,
        backend: str,
        job_id: str,
        actual_tokens: int | None,
        rate_limited: bool,
        failure_message: str | None,
        retry_after_seconds: float | None,
        model_family: str,
        state: JobState,
        waited_seconds: float,
        running_jobs_in_family: int,
        adaptive_multiplier: float,
        model_name: str | None = None,
    ) -> None:
        is_anomaly = state is JobState.FAILED or rate_limited or failure_message is not None
        mode = _JOB_EVENT_LOG_MODE

        if mode == "per_job" or is_anomaly:
            log_level = logging.WARNING if is_anomaly else logging.INFO
            if logger.isEnabledFor(log_level):
                logger.log(
                    log_level,
                    "rate semaphore job released",
                    extra={
                        "event": "semaphore.released",
                        "backend": backend,
                        "job_id": job_id,
                        "actual_tokens": actual_tokens,
                        "rate_limited": rate_limited,
                        "failure_message": failure_message,
                        "retry_after_seconds": retry_after_seconds,
                        "model_family": model_family,
                        "model_name": model_name,
                        "state": state,
                        "waited_seconds": waited_seconds,
                        "running_jobs_in_family": running_jobs_in_family,
                        "adaptive_multiplier": adaptive_multiplier,
                    },
                )
            if mode != "summary":
                return

        if mode == "anomalies_only" or not logger.isEnabledFor(logging.INFO):
            return

        self._record_window_event(
            logger,
            backend=backend,
            state=state,
            rate_limited=rate_limited,
            actual_tokens=actual_tokens,
        )

    def flush(self, logger: logging.Logger) -> None:
        if not logger.isEnabledFor(logging.INFO):
            return
        payloads = self._drain_payloads()
        for payload in payloads:
            logger.info("rate semaphore summary", extra=payload)

    def _record_window_event(
        self,
        logger: logging.Logger,
        *,
        backend: str,
        waited_seconds: float | None = None,
        state: JobState | None = None,
        rate_limited: bool = False,
        actual_tokens: int | None = None,
    ) -> None:
        payload = self._append_event(
            backend=backend,
            waited_seconds=waited_seconds,
            state=state,
            rate_limited=rate_limited,
            actual_tokens=actual_tokens,
        )
        if payload is not None:
            logger.info("rate semaphore summary", extra=payload)

    def _append_event(
        self,
        *,
        backend: str,
        waited_seconds: float | None,
        state: JobState | None,
        rate_limited: bool,
        actual_tokens: int | None,
    ) -> dict[str, Any] | None:
        now_ns = self._time_ns()
        with self._lock:
            payload = self._rotate_expired_window_locked(backend=backend, now_ns=now_ns)
            window = self._windows.get(backend)
            if window is None:
                window = _JobEventSummaryWindow(window_started_ns=now_ns)
                self._windows[backend] = window

            if waited_seconds is not None:
                window.admitted_jobs += 1
                window.total_wait_seconds += waited_seconds
                window.max_wait_seconds = max(window.max_wait_seconds, waited_seconds)

            if state is JobState.COMPLETED:
                window.completed_jobs += 1
            elif state is JobState.FAILED:
                window.failed_jobs += 1

            if rate_limited:
                window.rate_limited_jobs += 1
            if actual_tokens is not None:
                window.total_actual_tokens += actual_tokens
                window.actual_token_samples += 1

            return payload

    def _rotate_expired_window_locked(self, *, backend: str, now_ns: int) -> dict[str, Any] | None:
        window = self._windows.get(backend)
        if window is None or not window.has_events():
            return None
        if now_ns - window.window_started_ns < _JOB_EVENT_SUMMARY_INTERVAL_NS:
            return None

        payload = self._window_payload(backend=backend, window=window, end_ns=now_ns)
        self._windows[backend] = _JobEventSummaryWindow(window_started_ns=now_ns)
        return payload

    def _drain_payloads(self) -> list[dict[str, Any]]:
        now_ns = self._time_ns()
        with self._lock:
            payloads = [
                self._window_payload(backend=backend, window=window, end_ns=now_ns)
                for backend, window in self._windows.items()
                if window.has_events()
            ]
            self._windows.clear()
            return payloads

    def _window_payload(
        self,
        *,
        backend: str,
        window: _JobEventSummaryWindow,
        end_ns: int,
    ) -> dict[str, Any]:
        window_seconds = max(0.001, (end_ns - window.window_started_ns) / 1_000_000_000)
        average_wait_seconds = 0.0
        if window.admitted_jobs > 0:
            average_wait_seconds = window.total_wait_seconds / window.admitted_jobs
        average_actual_tokens = 0.0
        if window.actual_token_samples > 0:
            average_actual_tokens = window.total_actual_tokens / window.actual_token_samples
        released_jobs = window.completed_jobs + window.failed_jobs
        return {
            "event": "semaphore.summary",
            "backend": backend,
            "window_seconds": round(window_seconds, 4),
            "admitted_jobs": window.admitted_jobs,
            "released_jobs": released_jobs,
            "completed_jobs": window.completed_jobs,
            "failed_jobs": window.failed_jobs,
            "rate_limited_jobs": window.rate_limited_jobs,
            "average_wait_seconds": round(average_wait_seconds, 4),
            "max_wait_seconds": round(window.max_wait_seconds, 4),
            "total_actual_tokens": window.total_actual_tokens,
            "average_actual_tokens": round(average_actual_tokens, 2),
        }


_JOB_EVENT_SUMMARIZER = _PassiveJobEventLogger()


def emit_semaphore_admission_log(
    logger: logging.Logger,
    *,
    backend: str,
    model_family: str,
    estimated_tokens: int,
    timeout_seconds: float | None,
    requested_job_id: str | None,
    job_id: str,
    waited_seconds: float,
    model_name: str | None = None,
) -> None:
    _JOB_EVENT_SUMMARIZER.emit_admission(
        logger,
        backend=backend,
        model_family=model_family,
        model_name=model_name,
        estimated_tokens=estimated_tokens,
        timeout_seconds=timeout_seconds,
        requested_job_id=requested_job_id,
        job_id=job_id,
        waited_seconds=waited_seconds,
    )


def emit_semaphore_release_log(
    logger: logging.Logger,
    *,
    backend: str,
    job_id: str,
    actual_tokens: int | None,
    rate_limited: bool,
    failure_message: str | None,
    retry_after_seconds: float | None,
    model_family: str,
    state: JobState,
    waited_seconds: float,
    running_jobs_in_family: int,
    adaptive_multiplier: float,
    model_name: str | None = None,
) -> None:
    _JOB_EVENT_SUMMARIZER.emit_release(
        logger,
        backend=backend,
        job_id=job_id,
        actual_tokens=actual_tokens,
        rate_limited=rate_limited,
        failure_message=failure_message,
        retry_after_seconds=retry_after_seconds,
        model_family=model_family,
        model_name=model_name,
        state=state,
        waited_seconds=waited_seconds,
        running_jobs_in_family=running_jobs_in_family,
        adaptive_multiplier=adaptive_multiplier,
    )


def flush_structured_log_summaries() -> None:
    _JOB_EVENT_SUMMARIZER.flush(logging.getLogger("model_rate_semaphore"))


atexit.register(flush_structured_log_summaries)


class _TraceContextFilter(logging.Filter):
    def __init__(self, service_name: str) -> None:
        super().__init__()
        self._service_name = service_name

    def filter(self, record: logging.LogRecord) -> bool:
        record.service_name = self._service_name
        record.trace_id = None
        record.span_id = None
        if not is_tracing_enabled():
            return True

        trace_module = _load_trace_module()
        if trace_module is None:
            return True

        span = trace_module.get_current_span()
        context = span.get_span_context()
        if context.is_valid:
            record.trace_id = f"{context.trace_id:032x}"
            record.span_id = f"{context.span_id:016x}"
        return True


class _JsonFormatter(logging.Formatter):
    _SKIP_FIELDS: ClassVar[frozenset[str]] = frozenset({
        "args",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "thread",
        "threadName",
    })

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key in self._SKIP_FIELDS or key.startswith("_"):
                continue
            if value is None:
                continue
            if isinstance(value, str | int | float | bool):
                payload[key] = value
            else:
                payload[key] = str(value)
        if record.exc_info is not None:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_structured_logging(
    *,
    service_name: str,
    level: int | str = "INFO",
    log_file_path: str | None = None,
    max_bytes: int = 10_000_000,
    backup_count: int = 5,
    job_event_log_mode: str = "summary",
    job_event_summary_interval_seconds: float = 1.0,
) -> logging.Logger:
    normalized_job_event_log_mode = _normalize_job_event_log_mode(job_event_log_mode)
    logger = logging.getLogger("model_rate_semaphore")
    logger.setLevel(_normalize_log_level(level))
    logger.propagate = False
    logger.handlers.clear()
    _JOB_EVENT_SUMMARIZER.configure(
        mode=normalized_job_event_log_mode,
        summary_interval_seconds=job_event_summary_interval_seconds,
    )

    formatter = _JsonFormatter()
    trace_filter = _TraceContextFilter(service_name)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    stream_handler.addFilter(trace_filter)
    logger.addHandler(stream_handler)

    if log_file_path is not None:
        directory = os.path.dirname(log_file_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_file_path,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        file_handler.addFilter(trace_filter)
        logger.addHandler(file_handler)

    return logger


def configure_otel_tracing(
    *,
    service_name: str,
    endpoint: str,
    insecure: bool = True,
    service_namespace: str = "model_rate_semaphore",
    service_instance_id: str | None = None,
    sampling_ratio: float = 1.0,
    max_queue_size: int = 2048,
    schedule_delay_millis: int = 5000,
    max_export_batch_size: int = 512,
) -> None:
    global _TRACING_ENABLED

    if sampling_ratio < 0 or sampling_ratio > 1:
        raise ValueError("sampling_ratio must be >= 0 and <= 1")
    if max_queue_size <= 0:
        raise ValueError("max_queue_size must be > 0")
    if schedule_delay_millis <= 0:
        raise ValueError("schedule_delay_millis must be > 0")
    if max_export_batch_size <= 0:
        raise ValueError("max_export_batch_size must be > 0")
    if max_export_batch_size > max_queue_size:
        raise ValueError("max_export_batch_size must be <= max_queue_size")

    try:
        from opentelemetry import trace as otel_trace
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased
    except ModuleNotFoundError as exc:  # pragma: no cover - optional dependency path
        raise RuntimeError(
            "OTLP tracing requires the optional dependency: "
            'pip install "model-rate-semaphore[observability]"'
        ) from exc

    resource_attributes: dict[str, str] = {
        "service.name": service_name,
        "service.namespace": service_namespace,
    }
    if service_instance_id is not None:
        resource_attributes["service.instance.id"] = service_instance_id

    provider = TracerProvider(
        resource=Resource.create(resource_attributes),
        sampler=ParentBased(TraceIdRatioBased(sampling_ratio)),
    )
    provider.add_span_processor(
        BatchSpanProcessor(
            OTLPSpanExporter(endpoint=endpoint, insecure=insecure),
            max_queue_size=max_queue_size,
            schedule_delay_millis=schedule_delay_millis,
            max_export_batch_size=max_export_batch_size,
        )
    )
    otel_trace.set_tracer_provider(provider)
    _TRACING_ENABLED = True


@contextmanager
def start_operation_span(
    name: str,
    *,
    attributes: dict[str, Any] | None = None,
) -> Any:
    if not is_tracing_enabled():
        yield None
        return

    trace_module = _load_trace_module()
    if trace_module is None:
        yield None
        return

    tracer = trace_module.get_tracer("model_rate_semaphore")
    span_attributes = {
        key: value
        for key, value in (attributes or {}).items()
        if value is not None
    }
    with tracer.start_as_current_span(name, attributes=span_attributes) as span:
        try:
            yield span
        except Exception as exc:
            span.record_exception(exc)
            try:
                from opentelemetry.trace import Status, StatusCode
            except ModuleNotFoundError:  # pragma: no cover - optional dependency path
                pass
            else:
                span.set_status(Status(StatusCode.ERROR, str(exc)))
            raise


class PrometheusStatisticsExporter:
    """
    Pushes rate-semaphore statistics snapshots into Prometheus gauges.

    The exporter is backend-agnostic. It refreshes from ``RateSemaphore`` so the
    same metrics shape works for both the in-memory and Redis coordinators.
    """

    def __init__(
        self,
        *,
        prefix: str = "model_rate_semaphore",
        registry: CollectorRegistry | None = None,
    ) -> None:
        try:
            from prometheus_client import Gauge, start_http_server
            from prometheus_client.registry import REGISTRY
        except ModuleNotFoundError as exc:  # pragma: no cover - optional dependency path
            raise RuntimeError(
                "Prometheus export requires the optional dependency: "
                'pip install "model-rate-semaphore[observability]"'
            ) from exc

        self._registry = REGISTRY if registry is None else registry
        self._start_http_server = start_http_server
        labels = ("family",)
        self._queued_jobs: Gauge = Gauge(
            f"{prefix}_jobs_queued",
            "Current queued jobs.",
            labels,
            registry=self._registry,
        )
        self._running_jobs: Gauge = Gauge(
            f"{prefix}_jobs_running",
            "Current running jobs.",
            labels,
            registry=self._registry,
        )
        self._submitted_jobs: Gauge = Gauge(
            f"{prefix}_jobs_submitted",
            "Cumulative submitted jobs.",
            labels,
            registry=self._registry,
        )
        self._started_jobs: Gauge = Gauge(
            f"{prefix}_jobs_started",
            "Cumulative admitted jobs.",
            labels,
            registry=self._registry,
        )
        self._finished_running_jobs: Gauge = Gauge(
            f"{prefix}_jobs_finished_running",
            "Cumulative jobs that entered running and were later released.",
            labels,
            registry=self._registry,
        )
        self._completed_jobs: Gauge = Gauge(
            f"{prefix}_jobs_completed",
            "Cumulative successfully completed jobs.",
            labels,
            registry=self._registry,
        )
        self._failed_jobs: Gauge = Gauge(
            f"{prefix}_jobs_failed",
            "Cumulative failed jobs.",
            labels,
            registry=self._registry,
        )
        self._rate_limited_jobs: Gauge = Gauge(
            f"{prefix}_jobs_rate_limited",
            "Cumulative jobs that reported provider rate limiting.",
            labels,
            registry=self._registry,
        )
        self._total_wait_seconds: Gauge = Gauge(
            f"{prefix}_wait_seconds_total",
            "Total queue wait time in seconds for admitted jobs.",
            labels,
            registry=self._registry,
        )
        self._average_wait_seconds: Gauge = Gauge(
            f"{prefix}_wait_seconds_average",
            "Average queue wait time in seconds for admitted jobs.",
            labels,
            registry=self._registry,
        )
        self._total_running_seconds: Gauge = Gauge(
            f"{prefix}_running_seconds_total",
            "Total time spent in running state in seconds.",
            labels,
            registry=self._registry,
        )
        self._average_running_seconds: Gauge = Gauge(
            f"{prefix}_running_seconds_average",
            "Average time spent in running state in seconds.",
            labels,
            registry=self._registry,
        )
        self._known_families: set[str] = set()

    def start_http_server(self, port: int, *, addr: str = "0.0.0.0") -> None:
        self._start_http_server(port, addr=addr, registry=self._registry)

    async def refresh(self, semaphore: RateSemaphore) -> StatisticsSnapshot:
        snapshot = await semaphore.get_statistics()
        current_families = {"__all__", *(family.model_family for family in snapshot.families)}
        for removed_family in self._known_families - current_families:
            self._remove_family(removed_family)
        self._apply_family("__all__", snapshot)
        for family_stats in snapshot.families:
            self._apply_family(family_stats.model_family, family_stats)
        self._known_families = current_families
        return snapshot

    async def run(self, semaphore: RateSemaphore, *, interval_seconds: float = 5.0) -> None:
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be > 0")
        while True:
            await self.refresh(semaphore)
            await asyncio.sleep(interval_seconds)

    def _apply_family(
        self,
        family: str,
        snapshot: StatisticsSnapshot | FamilyStatistics,
    ) -> None:
        self._queued_jobs.labels(family=family).set(snapshot.queued_jobs)
        self._running_jobs.labels(family=family).set(snapshot.running_jobs)
        self._submitted_jobs.labels(family=family).set(snapshot.submitted_jobs)
        self._started_jobs.labels(family=family).set(snapshot.started_jobs)
        self._finished_running_jobs.labels(family=family).set(snapshot.finished_running_jobs)
        self._completed_jobs.labels(family=family).set(snapshot.completed_jobs)
        self._failed_jobs.labels(family=family).set(snapshot.failed_jobs)
        self._rate_limited_jobs.labels(family=family).set(snapshot.rate_limited_jobs)
        self._total_wait_seconds.labels(family=family).set(snapshot.total_wait_seconds)
        self._average_wait_seconds.labels(family=family).set(snapshot.average_wait_seconds)
        self._total_running_seconds.labels(family=family).set(snapshot.total_running_seconds)
        self._average_running_seconds.labels(family=family).set(
            snapshot.average_running_seconds
        )

    def _remove_family(self, family: str) -> None:
        self._queued_jobs.remove(family)
        self._running_jobs.remove(family)
        self._submitted_jobs.remove(family)
        self._started_jobs.remove(family)
        self._finished_running_jobs.remove(family)
        self._completed_jobs.remove(family)
        self._failed_jobs.remove(family)
        self._rate_limited_jobs.remove(family)
        self._total_wait_seconds.remove(family)
        self._average_wait_seconds.remove(family)
        self._total_running_seconds.remove(family)
        self._average_running_seconds.remove(family)