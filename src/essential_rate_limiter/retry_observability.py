from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from typing import Any, ClassVar, Protocol

from .types import RetryProgressEvent


class RetryMetrics(Protocol):
    def job_started(self, *, provider: str, model: str, operation: str) -> None: ...

    def job_finished(
        self,
        *,
        provider: str,
        model: str,
        operation: str,
        outcome: str,
        duration_seconds: float,
    ) -> None: ...

    def attempt_started(self, *, provider: str, model: str, operation: str) -> None: ...

    def attempt_finished(
        self,
        *,
        provider: str,
        model: str,
        operation: str,
        outcome: str,
        duration_seconds: float,
        wait_seconds: float | None,
    ) -> None: ...

    def retry_scheduled(
        self,
        *,
        provider: str,
        model: str,
        operation: str,
        reason: str,
        delay_seconds: float,
    ) -> None: ...


class RetryProgressCallback(Protocol):
    def __call__(self, event: RetryProgressEvent) -> Any: ...


class NoOpRetryMetrics:
    def job_started(self, *, provider: str, model: str, operation: str) -> None:
        del provider, model, operation

    def job_finished(
        self,
        *,
        provider: str,
        model: str,
        operation: str,
        outcome: str,
        duration_seconds: float,
    ) -> None:
        del provider, model, operation, outcome, duration_seconds

    def attempt_started(self, *, provider: str, model: str, operation: str) -> None:
        del provider, model, operation

    def attempt_finished(
        self,
        *,
        provider: str,
        model: str,
        operation: str,
        outcome: str,
        duration_seconds: float,
        wait_seconds: float | None,
    ) -> None:
        del provider, model, operation, outcome, duration_seconds, wait_seconds

    def retry_scheduled(
        self,
        *,
        provider: str,
        model: str,
        operation: str,
        reason: str,
        delay_seconds: float,
    ) -> None:
        del provider, model, operation, reason, delay_seconds


@dataclass(frozen=True, slots=True)
class RetryLogPolicy:
    log_job_succeeded: bool = False
    log_retry_scheduled: bool = False
    log_queue_deferrals: bool = False
    log_retryable_attempt_failures: bool = False
    log_non_retryable_attempt_failures: bool = False
    log_job_failures: bool = True
    log_finalization_failures: bool = True
    log_stream_cleanup_failures: bool = True

    @classmethod
    def production(cls) -> RetryLogPolicy:
        return cls()

    @classmethod
    def verbose(cls) -> RetryLogPolicy:
        return cls(
            log_job_succeeded=True,
            log_retry_scheduled=True,
            log_queue_deferrals=True,
            log_retryable_attempt_failures=True,
            log_non_retryable_attempt_failures=True,
            log_job_failures=True,
            log_finalization_failures=True,
            log_stream_cleanup_failures=True,
        )

    def should_log(self, *, level: int, event: str, fields: Mapping[str, Any]) -> bool:
        if event == "job_succeeded":
            return self.log_job_succeeded
        if event == "retry_scheduled":
            return self.log_retry_scheduled
        if event == "queue_deferral_rescheduled":
            return self.log_queue_deferrals
        if event == "attempt_failed":
            if fields.get("retryable") is True:
                return self.log_retryable_attempt_failures
            return self.log_non_retryable_attempt_failures
        if event == "job_failed":
            return self.log_job_failures
        if event == "attempt_finalization_failed":
            return self.log_finalization_failures
        if event == "stream_cleanup_failed":
            return self.log_stream_cleanup_failures
        return level >= logging.ERROR


@dataclass(frozen=True, slots=True)
class RetryObservability:
    logger: logging.Logger | None = None
    metrics: RetryMetrics | None = None
    span_recorder: SpanRecorder | None = None
    log_policy: RetryLogPolicy | None = None
    progress_callback: RetryProgressCallback | None = None


class PrometheusRetryMetrics:
    """Prometheus recorder for Grafana dashboards.

    This class requires ``prometheus_client`` at runtime.
    """

    def __init__(self, *, prefix: str = "rate_limiter_retry", registry: Any = None) -> None:
        try:
            from prometheus_client import Counter, Gauge, Histogram
        except Exception as exc:  # pragma: no cover - depends on optional dependency
            raise RuntimeError(
                "prometheus_client is required to use PrometheusRetryMetrics"
            ) from exc

        labels = ("provider", "model", "operation")
        outcome_labels = (*labels, "outcome")
        reason_labels = (*labels, "reason")
        counter_kwargs = {} if registry is None else {"registry": registry}

        self._jobs_started = Counter(
            f"{prefix}_jobs_started_total",
            "Jobs started by the retry wrapper.",
            labels,
            **counter_kwargs,
        )
        self._jobs_finished = Counter(
            f"{prefix}_jobs_finished_total",
            "Jobs finished by outcome.",
            outcome_labels,
            **counter_kwargs,
        )
        self._job_duration = Histogram(
            f"{prefix}_job_duration_seconds",
            "End-to-end job duration.",
            outcome_labels,
            **counter_kwargs,
        )
        self._attempts_started = Counter(
            f"{prefix}_attempts_started_total",
            "Attempts started by the retry wrapper.",
            labels,
            **counter_kwargs,
        )
        self._attempts_finished = Counter(
            f"{prefix}_attempts_finished_total",
            "Attempts finished by outcome.",
            outcome_labels,
            **counter_kwargs,
        )
        self._attempt_duration = Histogram(
            f"{prefix}_attempt_duration_seconds",
            "Single-attempt duration.",
            outcome_labels,
            **counter_kwargs,
        )
        self._wait_duration = Histogram(
            f"{prefix}_limiter_wait_seconds",
            "Limiter queue wait per attempt.",
            labels,
            **counter_kwargs,
        )
        self._retries = Counter(
            f"{prefix}_retries_scheduled_total",
            "Retries scheduled by reason.",
            reason_labels,
            **counter_kwargs,
        )
        self._retry_delay = Histogram(
            f"{prefix}_retry_delay_seconds",
            "Retry backoff delay.",
            reason_labels,
            **counter_kwargs,
        )
        self._inflight_jobs = Gauge(
            f"{prefix}_inflight_jobs",
            "Currently running jobs inside the wrapper.",
            labels,
            **counter_kwargs,
        )

    def job_started(self, *, provider: str, model: str, operation: str) -> None:
        self._jobs_started.labels(provider, model, operation).inc()
        self._inflight_jobs.labels(provider, model, operation).inc()

    def job_finished(
        self,
        *,
        provider: str,
        model: str,
        operation: str,
        outcome: str,
        duration_seconds: float,
    ) -> None:
        self._jobs_finished.labels(provider, model, operation, outcome).inc()
        self._job_duration.labels(provider, model, operation, outcome).observe(duration_seconds)
        self._inflight_jobs.labels(provider, model, operation).dec()

    def attempt_started(self, *, provider: str, model: str, operation: str) -> None:
        self._attempts_started.labels(provider, model, operation).inc()

    def attempt_finished(
        self,
        *,
        provider: str,
        model: str,
        operation: str,
        outcome: str,
        duration_seconds: float,
        wait_seconds: float | None,
    ) -> None:
        self._attempts_finished.labels(provider, model, operation, outcome).inc()
        self._attempt_duration.labels(provider, model, operation, outcome).observe(duration_seconds)
        if wait_seconds is not None:
            self._wait_duration.labels(provider, model, operation).observe(wait_seconds)

    def retry_scheduled(
        self,
        *,
        provider: str,
        model: str,
        operation: str,
        reason: str,
        delay_seconds: float,
    ) -> None:
        self._retries.labels(provider, model, operation, reason).inc()
        self._retry_delay.labels(provider, model, operation, reason).observe(delay_seconds)


class LokiJsonFormatter(logging.Formatter):
    """JSON formatter suitable for Loki or Alloy log shipping."""

    RESERVED: ClassVar[set[str]] = {
        "args",
        "asctime",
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
    }

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key in self.RESERVED or key.startswith("_"):
                continue
            payload[key] = value
        if record.exc_info is not None:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


class SpanRecorder(Protocol):
    def span(self, name: str, *, attributes: Mapping[str, Any]) -> AbstractContextManager[None]: ...


class NoOpSpanRecorder:
    @contextmanager
    def span(self, name: str, *, attributes: Mapping[str, Any]) -> Iterator[None]:
        del name, attributes
        yield


class TempoSpanRecorder:
    """OpenTelemetry span adapter for Grafana Tempo."""

    def __init__(self, *, tracer_name: str = "essential_rate_limiter.retry") -> None:
        try:
            from opentelemetry import trace
        except Exception as exc:  # pragma: no cover - depends on optional dependency
            raise RuntimeError("opentelemetry-api is required to use TempoSpanRecorder") from exc
        self._tracer = trace.get_tracer(tracer_name)

    @contextmanager
    def span(self, name: str, *, attributes: Mapping[str, Any]) -> Iterator[None]:
        with self._tracer.start_as_current_span(name) as span:
            for key, value in attributes.items():
                span.set_attribute(key, value)
            yield


def maybe_tempo_span_recorder(
    *,
    enabled: bool,
    tracer_name: str = "essential_rate_limiter.retry",
) -> SpanRecorder:
    if not enabled:
        return NoOpSpanRecorder()
    try:
        return TempoSpanRecorder(tracer_name=tracer_name)
    except RuntimeError:
        return NoOpSpanRecorder()
