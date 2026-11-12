from __future__ import annotations

import asyncio
import errno
import inspect
import logging
import math
import random
import re
import socket
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Generic, Protocol, TypeVar, cast

from .config import ModelLimits
from .errors import (
    AcquireTimeoutError,
    ConfigurationMismatchError,
    CoordinationStateLostError,
    ModelBusyError,
    RateLimiterError,
)
from .retry_errors import RetryExhaustedError, StreamInterruptedError, UserVisibleError
from .retry_observability import (
    NoOpRetryMetrics,
    NoOpSpanRecorder,
    RetryLogPolicy,
    RetryMetrics,
    RetryObservability,
    RetryProgressCallback,
    SpanRecorder,
)
from .types import (
    CompletionFeedback,
    CompletionStatus,
    ErrorClassification,
    RetryProgressEvent,
    RetryProgressStage,
    RetryStreamChunk,
)

ResultT = TypeVar("ResultT")
ChunkT = TypeVar("ChunkT")
ClientT = TypeVar("ClientT")


class AttemptExecutionGateLike(Protocol):
    async def __aenter__(self) -> Any: ...

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> Any: ...


class _NoOpAttemptExecutionGate:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        return None


_NOOP_ATTEMPT_EXECUTION_GATE = _NoOpAttemptExecutionGate()


class LeaseLike(Protocol):
    waited_seconds: float

    async def complete(self, feedback: CompletionFeedback | None = None) -> bool: ...


class RateLimiterLike(Protocol):
    async def acquire(
        self,
        *,
        model: str,
        limits: ModelLimits,
        estimated_tokens: int,
        priority: bool = False,
        retry_to_front: bool = False,
        busy_threshold_seconds: float | None = None,
        timeout: float | None = None,
        job_id: str | None = None,
    ) -> LeaseLike: ...


@dataclass(slots=True)
class RetryPolicy:
    max_attempts: int = 3
    max_elapsed_seconds: float | None = None
    initial_backoff_seconds: float = 10.0
    max_backoff_seconds: float = 60.0
    backoff_multiplier: float = 2.0
    jitter_ratio: float = 0.1
    rate_limit_retry_to_front: bool = False
    rate_limit_retry_to_front_max_requeues: int = 1
    rate_limit_local_delay_seconds: float = 0.0

    def __post_init__(self) -> None:
        if self.max_attempts <= 0:
            raise ValueError("max_attempts must be > 0")
        for name, value in (
            ("max_elapsed_seconds", self.max_elapsed_seconds),
            ("initial_backoff_seconds", self.initial_backoff_seconds),
            ("max_backoff_seconds", self.max_backoff_seconds),
            ("backoff_multiplier", self.backoff_multiplier),
            ("jitter_ratio", self.jitter_ratio),
            ("rate_limit_local_delay_seconds", self.rate_limit_local_delay_seconds),
        ):
            if value is None:
                continue
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            if value < 0:
                raise ValueError(f"{name} must be >= 0")
        if self.backoff_multiplier < 1.0:
            raise ValueError("backoff_multiplier must be >= 1")
        if not isinstance(self.rate_limit_retry_to_front, bool):
            raise TypeError("rate_limit_retry_to_front must be a bool")
        if isinstance(self.rate_limit_retry_to_front_max_requeues, bool) or not isinstance(
            self.rate_limit_retry_to_front_max_requeues,
            int,
        ):
            raise TypeError("rate_limit_retry_to_front_max_requeues must be an int")
        if self.rate_limit_retry_to_front_max_requeues < 0:
            raise ValueError("rate_limit_retry_to_front_max_requeues must be >= 0")

    def _jittered_delay_seconds(self, *, base_delay: float, rng: random.Random) -> float:
        if base_delay == 0 or self.jitter_ratio == 0:
            return base_delay
        jitter = base_delay * self.jitter_ratio
        lower_bound = max(0.0, base_delay - jitter)
        upper_bound = base_delay + jitter
        return rng.uniform(lower_bound, upper_bound)

    def delay_seconds(self, *, attempt_number: int, rng: random.Random) -> float:
        if attempt_number <= 1:
            return 0.0
        base_delay = self.initial_backoff_seconds * (
            self.backoff_multiplier ** (attempt_number - 2)
        )
        capped_delay = min(self.max_backoff_seconds, base_delay)
        return self._jittered_delay_seconds(base_delay=capped_delay, rng=rng)

    def delay_seconds_for_reason(
        self,
        *,
        reason: str,
        attempt_number: int,
        rng: random.Random,
    ) -> float:
        if reason == "rate_limited":
            if self.rate_limit_local_delay_seconds <= 0:
                return self.delay_seconds(attempt_number=attempt_number, rng=rng)
            return self._jittered_delay_seconds(
                base_delay=self.rate_limit_local_delay_seconds,
                rng=rng,
            )
        return self.delay_seconds(attempt_number=attempt_number, rng=rng)


@dataclass(slots=True)
class RateLimitedRequest:
    model: str
    limits: ModelLimits
    estimated_tokens: int
    provider_name: str
    operation_name: str = "request"
    priority: bool = False
    busy_threshold_seconds: float | None = None
    acquire_timeout_seconds: float | None = None
    job_id: str | None = None
    metadata: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.model.strip():
            raise ValueError("model must be a non-empty string")
        if not self.provider_name.strip():
            raise ValueError("provider_name must be a non-empty string")
        if not self.operation_name.strip():
            raise ValueError("operation_name must be a non-empty string")
        if self.estimated_tokens <= 0:
            raise ValueError("estimated_tokens must be > 0")
        if self.busy_threshold_seconds is not None:
            if not math.isfinite(self.busy_threshold_seconds):
                raise ValueError("busy_threshold_seconds must be finite")
            if self.busy_threshold_seconds <= 0:
                raise ValueError("busy_threshold_seconds must be > 0")
        if self.acquire_timeout_seconds is not None:
            if not math.isfinite(self.acquire_timeout_seconds):
                raise ValueError("acquire_timeout_seconds must be finite")
            if self.acquire_timeout_seconds <= 0:
                raise ValueError("acquire_timeout_seconds must be > 0")


@dataclass(frozen=True, slots=True)
class AttemptContext:
    request: RateLimitedRequest
    base_job_id: str
    limiter_job_id: str
    attempt_number: int
    max_attempts: int


@dataclass(frozen=True, slots=True)
class RetryDecision:
    retryable: bool
    user_code: str
    user_message: str
    completion_status: CompletionStatus = CompletionStatus.ERROR
    error_classification: ErrorClassification | None = None
    retry_to_front: bool = False
    log_message: str | None = None


@dataclass(frozen=True, slots=True)
class SuccessfulAttempt(Generic[ResultT]):
    result: ResultT
    elapsed_seconds: float
    wait_seconds: float | None


@dataclass(frozen=True, slots=True)
class _EffectiveRequestTiming:
    acquire_timeout_seconds: float | None
    retry_max_elapsed_seconds: float | None


ExceptionClassifier = Callable[[BaseException, AttemptContext], RetryDecision]
ResultFeedbackFactory = Callable[[ResultT, AttemptContext, float], CompletionFeedback | None]
ExceptionFeedbackFactory = Callable[
    [BaseException, AttemptContext, float, RetryDecision], CompletionFeedback | None
]
AsyncOperation = Callable[[ClientT, AttemptContext], ResultT | Awaitable[ResultT]]
AsyncStreamOperation = Callable[
    [ClientT, AttemptContext], AsyncIterator[ChunkT] | Awaitable[AsyncIterator[ChunkT]]
]
StreamResultFeedbackFactory = Callable[
    [ChunkT | None, AttemptContext, float], CompletionFeedback | None
]


_RETRY_DELAY_VALUE_RE = re.compile(
    r"^\s*(?P<number>\d+(?:\.\d+)?)\s*(?P<unit>ms|s|sec|secs|second|seconds)?\s*$",
    re.IGNORECASE,
)
_RETRY_DELAY_TEXT_RE = re.compile(
    (
        "(?:retry|try again|reset)\\D+(?P<number>\\d+(?:\\.\\d+)?)\\s*(?P<"
        "unit>ms|s|sec|secs|second|seconds)?"
    ),
    re.IGNORECASE,
)
_RETRY_DELAY_KEYS = {"retrydelay", "retry_after", "retryafter", "retry-after"}
_PERMANENT_QUOTA_ERROR_CODES = {
    "billing_hard_limit_reached",
    "insufficient_quota",
}
_RESET_HEADER_NAMES = {
    "x-ratelimit-reset",
    "ratelimit-reset",
    "x-ratelimit-reset-requests",
    "x-ratelimit-reset-tokens",
}
_TRANSIENT_OS_ERROR_ERRNOS = frozenset(
    value
    for value in (
        getattr(errno, "ECONNABORTED", None),
        getattr(errno, "ECONNREFUSED", None),
        getattr(errno, "ECONNRESET", None),
        getattr(errno, "EHOSTDOWN", None),
        getattr(errno, "EHOSTUNREACH", None),
        getattr(errno, "ENETDOWN", None),
        getattr(errno, "ENETRESET", None),
        getattr(errno, "ENETUNREACH", None),
        getattr(errno, "ETIMEDOUT", None),
        getattr(socket, "EAI_AGAIN", None),
    )
    if value is not None
)


def _max_retry_after(*values: float | None) -> float | None:
    candidates = [value for value in values if value is not None and value >= 0.0]
    if not candidates:
        return None
    return max(candidates)


def _parse_retry_after_seconds(
    value: Any,
    *,
    assume_milliseconds: bool = False,
) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        seconds = float(value)
        if assume_milliseconds:
            seconds /= 1000.0
        return max(0.0, seconds)
    if not isinstance(value, str):
        return None

    stripped = value.strip()
    if not stripped:
        return None

    if assume_milliseconds:
        try:
            return max(0.0, float(stripped) / 1000.0)
        except ValueError:
            pass

    try:
        return max(0.0, float(stripped))
    except ValueError:
        pass

    duration_match = _RETRY_DELAY_VALUE_RE.fullmatch(stripped)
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
    if retry_at.tzinfo is None:
        retry_at = retry_at.replace(tzinfo=timezone.utc)
    return max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())


def _parse_reset_after_seconds(value: Any) -> float | None:
    seconds = _parse_retry_after_seconds(value)
    if seconds is None:
        return None

    numeric_value: float | None = None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        numeric_value = float(value)
    elif isinstance(value, str):
        stripped = value.strip()
        if stripped:
            try:
                numeric_value = float(stripped)
            except ValueError:
                numeric_value = None

    if numeric_value is None:
        return seconds

    now_epoch_seconds = datetime.now(timezone.utc).timestamp()
    if numeric_value >= 1_000_000_000_000:
        return max(0.0, (numeric_value / 1000.0) - now_epoch_seconds)
    if numeric_value >= 1_000_000_000:
        return max(0.0, numeric_value - now_epoch_seconds)
    return seconds


def _extract_retry_after_from_text(text: str | None) -> float | None:
    if not isinstance(text, str) or not text.strip():
        return None
    match = _RETRY_DELAY_TEXT_RE.search(text)
    if match is None:
        return None
    raw_value = match.group("number")
    raw_unit = match.group("unit") or "s"
    return _parse_retry_after_seconds(f"{raw_value}{raw_unit}")


def _extract_retry_after_from_headers(headers: Any) -> float | None:
    if headers is None or not hasattr(headers, "items"):
        return None

    candidates: list[float] = []
    for raw_name, raw_value in headers.items():
        header_name = str(raw_name).lower()
        if header_name == "retry-after-ms":
            seconds = _parse_retry_after_seconds(raw_value, assume_milliseconds=True)
        elif header_name == "retry-after":
            seconds = _parse_retry_after_seconds(raw_value)
        elif header_name in _RESET_HEADER_NAMES:
            seconds = _parse_reset_after_seconds(raw_value)
        elif "retry-after" in header_name or (
            "reset" in header_name and ("ratelimit" in header_name or "rate-limit" in header_name)
        ):
            if "reset" in header_name:
                seconds = _parse_reset_after_seconds(raw_value)
            else:
                seconds = _parse_retry_after_seconds(raw_value)
        else:
            seconds = None
        if seconds is not None:
            candidates.append(seconds)

    if not candidates:
        return None
    return max(candidates)


def _normalized_headers(headers: Any) -> dict[str, Any] | None:
    if headers is None or not hasattr(headers, "items"):
        return None
    return {str(raw_name).lower(): raw_value for raw_name, raw_value in headers.items()}


def _safe_response_json(response: Any) -> Any:
    if response is None or not hasattr(response, "json"):
        return None
    try:
        json_method = response.json
        if inspect.iscoroutinefunction(json_method):
            return None
        payload = json_method()
        if inspect.isawaitable(payload):
            close = getattr(payload, "close", None)
            if callable(close):
                close()
            return None
        return payload
    except Exception:
        return None


def _normalized_error_identifier(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip().lower().replace("-", "_").replace(" ", "_")
    if not normalized:
        return None
    return normalized


def _payload_error_identifiers(payload: Any) -> list[str]:
    identifiers: list[str] = []

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            for nested_key, nested_value in value.items():
                normalized_key = str(nested_key).lower().replace("-", "_")
                if normalized_key in {"code", "type"}:
                    identifier = _normalized_error_identifier(nested_value)
                    if identifier is not None:
                        identifiers.append(identifier)
                visit(nested_value)
            return
        if isinstance(value, list):
            for item in value:
                visit(item)

    visit(payload)
    return identifiers


def _error_identifiers(exc: BaseException) -> list[str]:
    response = getattr(exc, "response", None)
    identifiers: list[str] = []

    for candidate in (getattr(exc, "code", None), getattr(exc, "type", None)):
        identifier = _normalized_error_identifier(candidate)
        if identifier is not None:
            identifiers.append(identifier)

    for payload in (
        _safe_response_json(response),
        getattr(exc, "body", None),
        getattr(exc, "response_body", None),
        getattr(exc, "error", None),
    ):
        identifiers.extend(_payload_error_identifiers(payload))

    return identifiers


def _is_quota_exhausted_error(exc: BaseException) -> bool:
    return any(identifier in _PERMANENT_QUOTA_ERROR_CODES for identifier in _error_identifiers(exc))


def _extract_retry_after_from_payload(payload: Any) -> float | None:
    candidates: list[float] = []

    def visit(value: Any, key_name: str | None = None) -> None:
        normalized_key = (
            "" if key_name is None else key_name.lower().replace("_", "").replace("-", "")
        )
        if isinstance(value, dict):
            for nested_key, nested_value in value.items():
                visit(nested_value, str(nested_key))
            return
        if isinstance(value, list):
            for item in value:
                visit(item, key_name)
            return
        if isinstance(value, str):
            seconds = None
            if (
                normalized_key in _RETRY_DELAY_KEYS
                or "retry" in normalized_key
                or "reset" in normalized_key
            ):
                seconds = _parse_retry_after_seconds(value)
            if seconds is None:
                seconds = _extract_retry_after_from_text(value)
            if seconds is not None:
                candidates.append(seconds)
            return
        if isinstance(value, (int, float)) and normalized_key in _RETRY_DELAY_KEYS:
            seconds = _parse_retry_after_seconds(value)
            if seconds is not None:
                candidates.append(seconds)

    visit(payload)
    if not candidates:
        return None
    return max(candidates)


def _extract_rate_limit_retry_after_seconds(exc: BaseException) -> float | None:
    response = getattr(exc, "response", None)
    response_headers = None if response is None else getattr(response, "headers", None)
    response_payload = _safe_response_json(response)
    response_text = None if response is None else getattr(response, "text", None)
    explicit_headers = getattr(exc, "headers", None)
    explicit_body = getattr(exc, "body", None)
    explicit_response_body = getattr(exc, "response_body", None)

    return _max_retry_after(
        _extract_retry_after_from_headers(response_headers),
        _extract_retry_after_from_headers(explicit_headers),
        _extract_retry_after_from_payload(response_payload),
        _extract_retry_after_from_payload(explicit_body),
        _extract_retry_after_from_payload(explicit_response_body),
        _extract_retry_after_from_text(response_text if isinstance(response_text, str) else None),
        _extract_retry_after_from_text(str(exc)),
    )


def default_exception_feedback(
    exc: BaseException,
    context: AttemptContext,
    elapsed_seconds: float,
    decision: RetryDecision,
) -> CompletionFeedback:
    del context
    return _feedback_for_decision(
        exc,
        elapsed_seconds=elapsed_seconds,
        decision=decision,
    )


def _feedback_for_decision(
    exc: BaseException,
    *,
    elapsed_seconds: float,
    decision: RetryDecision,
) -> CompletionFeedback:
    retry_after_seconds = None
    if decision.completion_status == CompletionStatus.RATE_LIMITED:
        retry_after_seconds = _extract_rate_limit_retry_after_seconds(exc)
    return CompletionFeedback(
        status=decision.completion_status,
        elapsed_seconds=max(0.0, elapsed_seconds),
        rate_limit_retry_after_seconds=retry_after_seconds,
        error_classification=decision.error_classification,
    )


def default_result_feedback(
    result: ResultT,
    context: AttemptContext,
    elapsed_seconds: float,
) -> CompletionFeedback:
    del context, result
    return CompletionFeedback(
        elapsed_seconds=max(0.0, elapsed_seconds),
    )


def default_exception_classifier(exc: BaseException, context: AttemptContext) -> RetryDecision:
    del context
    return _classify_exception(exc)


def _feedback_for_exception(
    exc: BaseException,
    *,
    elapsed_seconds: float = 0.0,
) -> CompletionFeedback:
    return _feedback_for_decision(
        exc,
        elapsed_seconds=elapsed_seconds,
        decision=_classify_exception(exc),
    )


def _classify_exception(exc: BaseException) -> RetryDecision:
    if isinstance(exc, asyncio.CancelledError):
        raise exc
    if isinstance(exc, ModelBusyError):
        return RetryDecision(
            retryable=True,
            user_code="model_busy",
            user_message="The model is busy right now. Please try again shortly.",
            error_classification=ErrorClassification.INTERNAL,
            retry_to_front=True,
        )
    if isinstance(exc, AcquireTimeoutError):
        return RetryDecision(
            retryable=True,
            user_code="start_timeout",
            user_message="The request could not start in time. Please try again.",
            error_classification=ErrorClassification.INTERNAL,
            retry_to_front=True,
        )
    if isinstance(exc, (ConfigurationMismatchError, CoordinationStateLostError)):
        return RetryDecision(
            retryable=False,
            user_code="service_unavailable",
            user_message="The request could not be processed right now. Please try again later.",
            error_classification=ErrorClassification.INTERNAL,
        )
    if _is_quota_exhausted_error(exc):
        return RetryDecision(
            retryable=False,
            user_code="quota_exhausted",
            user_message="The provider quota is exhausted and cannot serve this request right now.",
            error_classification=ErrorClassification.PROVIDER_PERMANENT,
        )
    if _is_rate_limit_error(exc):
        return RetryDecision(
            retryable=True,
            user_code="rate_limited",
            user_message=(
                "The provider is rate limiting requests right now. Please try again shortly."
            ),
            completion_status=CompletionStatus.RATE_LIMITED,
            error_classification=ErrorClassification.PROVIDER_OVERLOADED,
            retry_to_front=False,
        )
    if _is_transient_transport_error(exc):
        return RetryDecision(
            retryable=True,
            user_code="temporary_unavailable",
            user_message="The service is temporarily unavailable. Please try again shortly.",
            error_classification=ErrorClassification.PROVIDER_TRANSIENT,
        )
    if _is_transient_server_error(exc):
        return RetryDecision(
            retryable=True,
            user_code="temporary_failure",
            user_message="The request failed temporarily. Please try again shortly.",
            error_classification=ErrorClassification.PROVIDER_TRANSIENT,
        )
    if _is_caller_error(exc):
        return RetryDecision(
            retryable=False,
            user_code="request_invalid",
            user_message="The request is invalid and could not be completed.",
            error_classification=ErrorClassification.CALLER,
        )
    if isinstance(exc, RateLimiterError):
        return RetryDecision(
            retryable=False,
            user_code="request_rejected",
            user_message="The request could not be scheduled right now.",
            error_classification=ErrorClassification.INTERNAL,
        )
    return RetryDecision(
        retryable=False,
        user_code="request_failed",
        user_message="The request could not be completed.",
        error_classification=ErrorClassification.UNKNOWN,
    )


def _http_status_code(exc: BaseException) -> int | None:
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        return status_code
    response = getattr(exc, "response", None)
    response_status = getattr(response, "status_code", None)
    if isinstance(response_status, int):
        return response_status
    return None


def _is_rate_limit_error(exc: BaseException) -> bool:
    status_code = _http_status_code(exc)
    if status_code == 429:
        return True
    name = type(exc).__name__.lower()
    return "ratelimit" in name or "rate_limit" in name


def _is_transient_server_error(exc: BaseException) -> bool:
    status_code = _http_status_code(exc)
    return isinstance(status_code, int) and status_code in {408, 425, 500, 502, 503, 504}


def _is_caller_error(exc: BaseException) -> bool:
    status_code = _http_status_code(exc)
    if (
        isinstance(status_code, int)
        and 400 <= status_code < 500
        and status_code not in {408, 425, 429}
    ):
        return True
    return isinstance(exc, (ValueError, TypeError))


def _is_transient_transport_error(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError, ConnectionError)):
        return True
    if isinstance(exc, OSError) and exc.errno in _TRANSIENT_OS_ERROR_ERRNOS:
        return True
    name = type(exc).__name__
    return name in {
        "APIConnectionError",
        "APITimeoutError",
        "CloseError",
        "ConnectError",
        "RemoteProtocolError",
        "ReadTimeout",
        "ReadError",
        "ConnectTimeout",
        "PoolTimeout",
        "NetworkError",
        "WriteError",
    }


class RateLimitedRetryExecutor:
    def __init__(
        self,
        limiter: RateLimiterLike,
        *,
        observability: RetryObservability | None = None,
        retry_policy: RetryPolicy | None = None,
        logger: logging.Logger | None = None,
        metrics: RetryMetrics | None = None,
        span_recorder: SpanRecorder | None = None,
        log_policy: RetryLogPolicy | None = None,
        progress_callback: RetryProgressCallback | None = None,
        rng: random.Random | None = None,
        attempt_execution_gate: AttemptExecutionGateLike | None = None,
    ) -> None:
        observability_bundle = observability or RetryObservability()
        self._limiter = limiter
        self._retry_policy = retry_policy or RetryPolicy()
        self._logger = (
            logger
            or observability_bundle.logger
            or logging.getLogger("essential_rate_limiter.retry")
        )
        self._metrics = metrics or observability_bundle.metrics or NoOpRetryMetrics()
        self._span_recorder = (
            span_recorder or observability_bundle.span_recorder or NoOpSpanRecorder()
        )
        self._log_policy = (
            log_policy or observability_bundle.log_policy or RetryLogPolicy.production()
        )
        self._progress_callback = progress_callback or observability_bundle.progress_callback
        self._rng = rng or random.Random()
        self._attempt_execution_gate = attempt_execution_gate

    def _execution_gate(self) -> AttemptExecutionGateLike:
        if self._attempt_execution_gate is not None:
            return self._attempt_execution_gate
        return _NOOP_ATTEMPT_EXECUTION_GATE

    def _has_progress_listener(self, progress_callback: RetryProgressCallback | None) -> bool:
        return self._progress_callback is not None or progress_callback is not None

    def _retry_to_front(self, *, reason: str, default_retry_to_front: bool) -> bool:
        if reason == "rate_limited":
            return self._retry_policy.rate_limit_retry_to_front
        return default_retry_to_front

    def _uses_queue_managed_backoff(self, *, reason: str) -> bool:
        return reason in {"model_busy", "rate_limited"}

    def _bounded_retry_to_front(
        self,
        *,
        reason: str,
        requested_retry_to_front: bool,
        rate_limit_front_requeues_used: int,
    ) -> tuple[bool, int]:
        if reason != "rate_limited" or not requested_retry_to_front:
            return requested_retry_to_front, rate_limit_front_requeues_used
        if (
            rate_limit_front_requeues_used
            >= self._retry_policy.rate_limit_retry_to_front_max_requeues
        ):
            return False, rate_limit_front_requeues_used
        return True, rate_limit_front_requeues_used + 1

    def _retry_delay_seconds(self, *, reason: str, attempt_number: int) -> float:
        if self._uses_queue_managed_backoff(reason=reason):
            return 0.0
        return self._retry_policy.delay_seconds_for_reason(
            reason=reason,
            attempt_number=attempt_number,
            rng=self._rng,
        )

    def _busy_threshold_for_retry(
        self,
        *,
        request: RateLimitedRequest,
        retry_reason: str | None,
        retry_to_front: bool,
    ) -> float | None:
        if (
            retry_to_front
            and retry_reason is not None
            and self._uses_queue_managed_backoff(reason=retry_reason)
        ):
            return 0.0
        return request.busy_threshold_seconds

    def _counts_toward_retry_budget(
        self,
        *,
        reason: str,
        lease_acquired: bool,
        busy_threshold_seconds: float | None,
    ) -> bool:
        if lease_acquired or reason != "model_busy":
            return True
        return busy_threshold_seconds is None

    async def _release_lease_after_stream_abandonment(self, lease: LeaseLike) -> None:
        cleanup_release = getattr(lease, "cleanup_release", None)
        if cleanup_release is not None:
            await cast(Callable[[], Awaitable[bool]], cleanup_release)()
            return

        release = getattr(lease, "release", None)
        if release is not None:
            await cast(Callable[[], Awaitable[bool]], release)()
            return

        await self._complete_lease(
            lease,
            feedback=CompletionFeedback(status=CompletionStatus.ERROR),
        )

    def _effective_request_timing(self, request: RateLimitedRequest) -> _EffectiveRequestTiming:
        return _EffectiveRequestTiming(
            acquire_timeout_seconds=request.acquire_timeout_seconds,
            retry_max_elapsed_seconds=self._retry_policy.max_elapsed_seconds,
        )

    def _lease_elapsed_seconds(self, started_at: float, lease: LeaseLike | None) -> float:
        elapsed_seconds = max(0.0, asyncio.get_running_loop().time() - started_at)
        if lease is None:
            return elapsed_seconds
        waited_seconds = getattr(lease, "waited_seconds", None)
        if isinstance(waited_seconds, (int, float)) and waited_seconds > 0.0:
            return max(0.0, elapsed_seconds - waited_seconds)
        return elapsed_seconds

    @staticmethod
    def _coerce_eta_seconds(value: Any) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        eta_seconds = float(value)
        if not math.isfinite(eta_seconds) or eta_seconds < 0.0:
            return None
        return eta_seconds

    @staticmethod
    def _coerce_queue_position(value: Any) -> int | None:
        if value is None or isinstance(value, bool) or not isinstance(value, int):
            return None
        queue_position = int(value)
        if queue_position <= 0:
            return None
        return queue_position

    async def _estimate_queue_status(
        self,
        *,
        request: RateLimitedRequest,
        retry_to_front: bool,
        busy_threshold_seconds: float | None,
    ) -> tuple[float | None, int | None]:
        if not retry_to_front:
            estimate_method = getattr(self._limiter, "estimate", None)
            if callable(estimate_method):
                try:
                    estimate = await cast(Callable[..., Awaitable[Any]], estimate_method)(
                        model=request.model,
                        limits=request.limits,
                        estimated_tokens=request.estimated_tokens,
                        priority=request.priority,
                        busy_threshold_seconds=busy_threshold_seconds,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    estimate = None
                eta_seconds = self._coerce_eta_seconds(getattr(estimate, "eta_seconds", None))
                queue_position = self._coerce_queue_position(
                    getattr(estimate, "queue_position", None)
                )
                if eta_seconds is not None or queue_position is not None:
                    return eta_seconds, queue_position

        stats_method = getattr(self._limiter, "stats", None)
        if not callable(stats_method):
            return None, None

        try:
            estimate_and_snapshot = await cast(Callable[..., Awaitable[Any]], stats_method)(
                model=request.model,
                limits=request.limits,
                estimated_tokens=request.estimated_tokens,
                priority=request.priority,
                retry_to_front=retry_to_front,
                busy_threshold_seconds=busy_threshold_seconds,
            )
        except TypeError:
            if retry_to_front:
                return None, None
            try:
                estimate_and_snapshot = await cast(Callable[..., Awaitable[Any]], stats_method)(
                    model=request.model,
                    limits=request.limits,
                    estimated_tokens=request.estimated_tokens,
                    priority=request.priority,
                    busy_threshold_seconds=busy_threshold_seconds,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                return None, None
        except asyncio.CancelledError:
            raise
        except Exception:
            return None, None

        if not isinstance(estimate_and_snapshot, tuple) or not estimate_and_snapshot:
            return None, None
        estimate = estimate_and_snapshot[0]
        return (
            self._coerce_eta_seconds(getattr(estimate, "eta_seconds", None)),
            self._coerce_queue_position(getattr(estimate, "queue_position", None)),
        )

    async def execute(
        self,
        client: ClientT,
        operation: Callable[[ClientT, AttemptContext], ResultT | Awaitable[ResultT]],
        *,
        request: RateLimitedRequest,
        classify_exception: ExceptionClassifier | None = None,
        result_feedback: ResultFeedbackFactory[ResultT] = default_result_feedback,
        exception_feedback: ExceptionFeedbackFactory = default_exception_feedback,
        progress_callback: RetryProgressCallback | None = None,
    ) -> ResultT:
        base_job_id = request.job_id or uuid.uuid4().hex
        provider = request.provider_name
        model = request.model
        operation_name = request.operation_name
        classifier = classify_exception or default_exception_classifier
        effective_timing = self._effective_request_timing(request)
        started_at = asyncio.get_running_loop().time()
        self._metrics.job_started(provider=provider, model=model, operation=operation_name)
        await self._emit_progress(
            stage=RetryProgressStage.JOB_STARTED,
            provider=provider,
            model=model,
            operation=operation_name,
            base_job_id=base_job_id,
            streaming=False,
            progress_callback=progress_callback,
        )

        with self._span_recorder.span(
            "rate_limiter_retry.job",
            attributes={
                "provider": provider,
                "model": model,
                "operation": operation_name,
                "job_id": base_job_id,
            },
        ):
            try:
                retry_to_front = False
                retry_reason: str | None = None
                rate_limit_front_requeues_used = 0
                attempt_number = 1
                limiter_attempt_number = 1
                while attempt_number <= self._retry_policy.max_attempts:
                    if self._retry_deadline_exceeded(
                        started_at,
                        max_elapsed_seconds=effective_timing.retry_max_elapsed_seconds,
                    ):
                        self._metrics.job_finished(
                            provider=provider,
                            model=model,
                            operation=operation_name,
                            outcome="failed",
                            duration_seconds=asyncio.get_running_loop().time() - started_at,
                        )
                        await self._emit_progress(
                            stage=RetryProgressStage.JOB_FAILED,
                            provider=provider,
                            model=model,
                            operation=operation_name,
                            base_job_id=base_job_id,
                            streaming=False,
                            attempt_number=attempt_number,
                            max_attempts=self._retry_policy.max_attempts,
                            retryable=False,
                            reason="retry_time_budget_exhausted",
                            message=(
                                "The request could not be completed within the retry time limit. "
                                "Please try again later."
                            ),
                            progress_callback=progress_callback,
                        )
                        raise RetryExhaustedError(
                            code="retry_time_budget_exhausted",
                            message=(
                                "The request could not be completed within the retry time limit. "
                                "Please try again later."
                            ),
                            retryable=False,
                        )
                    try:
                        attempt = await self._execute_attempt(
                            client,
                            operation,
                            request=request,
                            base_job_id=base_job_id,
                            attempt_number=attempt_number,
                            limiter_attempt_number=limiter_attempt_number,
                            retry_to_front=retry_to_front,
                            busy_threshold_seconds=self._busy_threshold_for_retry(
                                request=request,
                                retry_reason=retry_reason,
                                retry_to_front=retry_to_front,
                            ),
                            acquire_timeout_seconds=effective_timing.acquire_timeout_seconds,
                            classifier=classifier,
                            result_feedback=result_feedback,
                            exception_feedback=exception_feedback,
                            progress_callback=progress_callback,
                        )
                        self._metrics.job_finished(
                            provider=provider,
                            model=model,
                            operation=operation_name,
                            outcome="success",
                            duration_seconds=asyncio.get_running_loop().time() - started_at,
                        )
                        await self._emit_progress(
                            stage=RetryProgressStage.JOB_SUCCEEDED,
                            provider=provider,
                            model=model,
                            operation=operation_name,
                            base_job_id=base_job_id,
                            streaming=False,
                            attempt_number=attempt_number,
                            max_attempts=self._retry_policy.max_attempts,
                            execution_seconds=attempt.elapsed_seconds,
                            wait_seconds=attempt.wait_seconds,
                            progress_callback=progress_callback,
                        )
                        self._log(
                            logging.INFO,
                            "job_succeeded",
                            provider=provider,
                            model=model,
                            operation=operation_name,
                            base_job_id=base_job_id,
                            attempt_number=attempt_number,
                            wait_seconds=attempt.wait_seconds,
                            execution_seconds=attempt.elapsed_seconds,
                        )
                        return attempt.result
                    except UserVisibleError as exc:
                        counts_toward_retry_budget = getattr(
                            exc,
                            "counts_toward_retry_budget",
                            True,
                        )
                        if not exc.retryable or (
                            counts_toward_retry_budget
                            and attempt_number >= self._retry_policy.max_attempts
                        ):
                            self._metrics.job_finished(
                                provider=provider,
                                model=model,
                                operation=operation_name,
                                outcome="failed",
                                duration_seconds=asyncio.get_running_loop().time() - started_at,
                            )
                            await self._emit_progress(
                                stage=RetryProgressStage.JOB_FAILED,
                                provider=provider,
                                model=model,
                                operation=operation_name,
                                base_job_id=base_job_id,
                                streaming=False,
                                attempt_number=attempt_number,
                                max_attempts=self._retry_policy.max_attempts,
                                retryable=exc.retryable,
                                reason=exc.code,
                                message=str(exc),
                                progress_callback=progress_callback,
                            )
                            self._log(
                                logging.ERROR,
                                "job_failed",
                                provider=provider,
                                model=model,
                                operation=operation_name,
                                base_job_id=base_job_id,
                                attempt_number=attempt_number,
                                user_code=exc.code,
                                safe_message=str(exc),
                            )
                            if exc.retryable and attempt_number >= self._retry_policy.max_attempts:
                                if exc.code == "model_busy":
                                    raise exc
                                raise RetryExhaustedError(
                                    code=exc.code,
                                    message=(
                                        "The request could not be completed after multipl"
                                        "e attempts. Please try again later."
                                    ),
                                    retryable=False,
                                ) from None
                            raise

                        retry_to_front, rate_limit_front_requeues_used = (
                            self._bounded_retry_to_front(
                                reason=exc.code,
                                requested_retry_to_front=exc.retry_to_front,
                                rate_limit_front_requeues_used=rate_limit_front_requeues_used,
                            )
                        )
                        retry_reason = exc.code
                        next_attempt_number = (
                            attempt_number + 1 if counts_toward_retry_budget else attempt_number
                        )
                        retry_delay = self._retry_delay_seconds(
                            reason=exc.code,
                            attempt_number=next_attempt_number,
                        )
                        if self._retry_deadline_exceeded(
                            started_at,
                            max_elapsed_seconds=effective_timing.retry_max_elapsed_seconds,
                            extra_delay_seconds=retry_delay,
                        ):
                            self._metrics.job_finished(
                                provider=provider,
                                model=model,
                                operation=operation_name,
                                outcome="failed",
                                duration_seconds=asyncio.get_running_loop().time() - started_at,
                            )
                            await self._emit_progress(
                                stage=RetryProgressStage.JOB_FAILED,
                                provider=provider,
                                model=model,
                                operation=operation_name,
                                base_job_id=base_job_id,
                                streaming=False,
                                attempt_number=attempt_number,
                                max_attempts=self._retry_policy.max_attempts,
                                retryable=False,
                                reason="retry_time_budget_exhausted",
                                message=(
                                    "The request could not be completed within the retry time lim"
                                    "it."
                                ),
                                progress_callback=progress_callback,
                            )
                            self._log(
                                logging.ERROR,
                                "job_failed",
                                provider=provider,
                                model=model,
                                operation=operation_name,
                                base_job_id=base_job_id,
                                attempt_number=attempt_number,
                                user_code="retry_time_budget_exhausted",
                                safe_message=(
                                    "The request could not be completed within the retry time lim"
                                    "it."
                                ),
                            )
                            raise RetryExhaustedError(
                                code="retry_time_budget_exhausted",
                                message=(
                                    "The request could not be completed within the retry "
                                    "time limit. Please try again later."
                                ),
                                retryable=False,
                            ) from None
                        if counts_toward_retry_budget:
                            self._metrics.retry_scheduled(
                                provider=provider,
                                model=model,
                                operation=operation_name,
                                reason=exc.code,
                                delay_seconds=retry_delay,
                            )
                            await self._emit_progress(
                                stage=RetryProgressStage.RETRY_SCHEDULED,
                                provider=provider,
                                model=model,
                                operation=operation_name,
                                base_job_id=base_job_id,
                                streaming=False,
                                attempt_number=attempt_number,
                                max_attempts=self._retry_policy.max_attempts,
                                reason=exc.code,
                                retry_delay_seconds=retry_delay,
                                retryable=True,
                                progress_callback=progress_callback,
                            )
                            self._log(
                                logging.INFO,
                                "retry_scheduled",
                                provider=provider,
                                model=model,
                                operation=operation_name,
                                base_job_id=base_job_id,
                                attempt_number=attempt_number,
                                retry_delay_seconds=retry_delay,
                                user_code=exc.code,
                            )
                        else:
                            await self._emit_progress(
                                stage=RetryProgressStage.QUEUE_DEFERRAL_RESCHEDULED,
                                provider=provider,
                                model=model,
                                operation=operation_name,
                                base_job_id=base_job_id,
                                streaming=False,
                                attempt_number=attempt_number,
                                max_attempts=self._retry_policy.max_attempts,
                                reason=exc.code,
                                retry_delay_seconds=retry_delay,
                                retryable=exc.retryable,
                                progress_callback=progress_callback,
                            )
                            self._log(
                                logging.INFO,
                                "queue_deferral_rescheduled",
                                provider=provider,
                                model=model,
                                operation=operation_name,
                                base_job_id=base_job_id,
                                attempt_number=attempt_number,
                                retry_delay_seconds=retry_delay,
                                user_code=exc.code,
                            )
                        if retry_delay > 0:
                            await asyncio.sleep(retry_delay)
                        if counts_toward_retry_budget:
                            attempt_number = next_attempt_number
                        limiter_attempt_number += 1
                raise AssertionError("retry loop exhausted unexpectedly")
            except asyncio.CancelledError:
                self._metrics.job_finished(
                    provider=provider,
                    model=model,
                    operation=operation_name,
                    outcome="cancelled",
                    duration_seconds=asyncio.get_running_loop().time() - started_at,
                )
                raise

    async def execute_stream(
        self,
        client: ClientT,
        operation: Callable[
            [ClientT, AttemptContext], AsyncIterator[ChunkT] | Awaitable[AsyncIterator[ChunkT]]
        ],
        *,
        request: RateLimitedRequest,
        classify_exception: ExceptionClassifier | None = None,
        result_feedback: StreamResultFeedbackFactory[ChunkT] | None = default_result_feedback,
        exception_feedback: ExceptionFeedbackFactory = default_exception_feedback,
        progress_callback: RetryProgressCallback | None = None,
    ) -> AsyncIterator[ChunkT]:
        classifier = classify_exception or default_exception_classifier
        base_job_id = request.job_id or uuid.uuid4().hex
        provider = request.provider_name
        model = request.model
        operation_name = request.operation_name
        effective_timing = self._effective_request_timing(request)

        async def _stream() -> AsyncIterator[ChunkT]:
            started_at = asyncio.get_running_loop().time()
            self._metrics.job_started(provider=provider, model=model, operation=operation_name)
            await self._emit_progress(
                stage=RetryProgressStage.JOB_STARTED,
                provider=provider,
                model=model,
                operation=operation_name,
                base_job_id=base_job_id,
                streaming=True,
                progress_callback=progress_callback,
            )
            with self._span_recorder.span(
                "rate_limiter_retry.job",
                attributes={
                    "provider": provider,
                    "model": model,
                    "operation": operation_name,
                    "job_id": base_job_id,
                    "streaming": True,
                },
            ):
                job_finished = False

                def finish_job(outcome: str) -> None:
                    nonlocal job_finished
                    if job_finished:
                        return
                    self._metrics.job_finished(
                        provider=provider,
                        model=model,
                        operation=operation_name,
                        outcome=outcome,
                        duration_seconds=asyncio.get_running_loop().time() - started_at,
                    )
                    job_finished = True

                retry_to_front = False
                retry_reason: str | None = None
                rate_limit_front_requeues_used = 0
                attempt_number = 1
                limiter_attempt_number = 1
                while attempt_number <= self._retry_policy.max_attempts:
                    if self._retry_deadline_exceeded(
                        started_at,
                        max_elapsed_seconds=effective_timing.retry_max_elapsed_seconds,
                    ):
                        finish_job("failed")
                        await self._emit_progress(
                            stage=RetryProgressStage.JOB_FAILED,
                            provider=provider,
                            model=model,
                            operation=operation_name,
                            base_job_id=base_job_id,
                            streaming=True,
                            attempt_number=attempt_number,
                            max_attempts=self._retry_policy.max_attempts,
                            retryable=False,
                            reason="retry_time_budget_exhausted",
                            message=(
                                "The request could not be completed within the retry time limit. "
                                "Please try again later."
                            ),
                            progress_callback=progress_callback,
                        )
                        raise RetryExhaustedError(
                            code="retry_time_budget_exhausted",
                            message=(
                                "The request could not be completed within the retry time limit. "
                                "Please try again later."
                            ),
                            retryable=False,
                        )
                    limiter_job_id = f"{base_job_id}-attempt-{limiter_attempt_number}"
                    context = AttemptContext(
                        request=request,
                        base_job_id=base_job_id,
                        limiter_job_id=limiter_job_id,
                        attempt_number=attempt_number,
                        max_attempts=self._retry_policy.max_attempts,
                    )
                    attempt_started = asyncio.get_running_loop().time()
                    lease: LeaseLike | None = None
                    stream_started = False
                    stream_completed = False
                    last_chunk: ChunkT | None = None
                    lease_finalized = False
                    try:
                        estimated_wait_seconds = None
                        estimated_queue_position = None
                        if self._has_progress_listener(progress_callback):
                            (
                                estimated_wait_seconds,
                                estimated_queue_position,
                            ) = await self._estimate_queue_status(
                                request=request,
                                retry_to_front=retry_to_front,
                                busy_threshold_seconds=self._busy_threshold_for_retry(
                                    request=request,
                                    retry_reason=retry_reason,
                                    retry_to_front=retry_to_front,
                                ),
                            )
                        try:
                            await self._emit_progress(
                                stage=RetryProgressStage.WAITING_FOR_CAPACITY,
                                provider=provider,
                                model=model,
                                operation=operation_name,
                                base_job_id=base_job_id,
                                streaming=True,
                                attempt_number=attempt_number,
                                max_attempts=self._retry_policy.max_attempts,
                                limiter_job_id=limiter_job_id,
                                queue_position=estimated_queue_position,
                                eta_seconds=estimated_wait_seconds,
                                progress_callback=progress_callback,
                            )
                            async with self._execution_gate():
                                lease = await self._limiter.acquire(
                                    model=request.model,
                                    limits=request.limits,
                                    estimated_tokens=request.estimated_tokens,
                                    priority=request.priority,
                                    retry_to_front=retry_to_front,
                                    busy_threshold_seconds=self._busy_threshold_for_retry(
                                        request=request,
                                        retry_reason=retry_reason,
                                        retry_to_front=retry_to_front,
                                    ),
                                    timeout=effective_timing.acquire_timeout_seconds,
                                    job_id=limiter_job_id,
                                )
                                self._metrics.attempt_started(
                                    provider=provider,
                                    model=model,
                                    operation=operation_name,
                                )
                                await self._emit_progress(
                                    stage=RetryProgressStage.ATTEMPT_STARTED,
                                    provider=provider,
                                    model=model,
                                    operation=operation_name,
                                    base_job_id=base_job_id,
                                    streaming=True,
                                    attempt_number=attempt_number,
                                    max_attempts=self._retry_policy.max_attempts,
                                    limiter_job_id=limiter_job_id,
                                    wait_seconds=getattr(lease, "waited_seconds", None),
                                    progress_callback=progress_callback,
                                )
                                stream_result = operation(client, context)
                                stream = (
                                    await stream_result
                                    if inspect.isawaitable(stream_result)
                                    else stream_result
                                )
                                async for chunk in stream:
                                    stream_started = True
                                    last_chunk = chunk
                                    yield chunk
                                stream_completed = True
                        except asyncio.CancelledError:
                            finish_job("cancelled")
                            raise
                        except BaseException as exc:
                            if isinstance(exc, GeneratorExit):
                                raise
                            elapsed_seconds = self._lease_elapsed_seconds(attempt_started, lease)
                            decision = classifier(exc, context)
                            if lease is not None:
                                try:
                                    await self._complete_lease(
                                        lease,
                                        feedback=exception_feedback(
                                            exc, context, elapsed_seconds, decision
                                        ),
                                    )
                                    lease_finalized = True
                                except asyncio.CancelledError:
                                    raise
                                except BaseException as finalize_exc:
                                    self._metrics.attempt_finished(
                                        provider=provider,
                                        model=model,
                                        operation=operation_name,
                                        outcome="failed",
                                        duration_seconds=elapsed_seconds,
                                        wait_seconds=getattr(lease, "waited_seconds", None),
                                    )
                                    finish_job("failed")
                                    self._log(
                                        logging.ERROR,
                                        "attempt_finalization_failed",
                                        provider=provider,
                                        model=model,
                                        operation=operation_name,
                                        base_job_id=base_job_id,
                                        limiter_job_id=limiter_job_id,
                                        attempt_number=attempt_number,
                                        error_type=type(finalize_exc).__name__,
                                        user_code="internal_finalization_failure",
                                        safe_message=self._internal_finalization_message(
                                            streaming=True
                                        ),
                                        streaming=True,
                                    )
                                    await self._emit_progress(
                                        stage=RetryProgressStage.JOB_FAILED,
                                        provider=provider,
                                        model=model,
                                        operation=operation_name,
                                        base_job_id=base_job_id,
                                        streaming=True,
                                        attempt_number=attempt_number,
                                        max_attempts=self._retry_policy.max_attempts,
                                        limiter_job_id=limiter_job_id,
                                        retryable=False,
                                        reason="internal_finalization_failure",
                                        message=self._internal_finalization_message(streaming=True),
                                        progress_callback=progress_callback,
                                    )
                                    raise UserVisibleError(
                                        code="internal_finalization_failure",
                                        message=self._internal_finalization_message(streaming=True),
                                        retryable=False,
                                    ) from None
                            if lease is not None:
                                self._metrics.attempt_finished(
                                    provider=provider,
                                    model=model,
                                    operation=operation_name,
                                    outcome="failed",
                                    duration_seconds=elapsed_seconds,
                                    wait_seconds=getattr(lease, "waited_seconds", None),
                                )

                            self._log(
                                logging.WARNING if decision.retryable else logging.ERROR,
                                "attempt_failed",
                                provider=provider,
                                model=model,
                                operation=operation_name,
                                base_job_id=base_job_id,
                                limiter_job_id=limiter_job_id,
                                attempt_number=attempt_number,
                                error_type=type(exc).__name__,
                                retryable=decision.retryable,
                                user_code=decision.user_code,
                                safe_message=decision.user_message,
                                streaming=True,
                            )

                            if stream_started:
                                finish_job("failed")
                                await self._emit_progress(
                                    stage=RetryProgressStage.JOB_FAILED,
                                    provider=provider,
                                    model=model,
                                    operation=operation_name,
                                    base_job_id=base_job_id,
                                    streaming=True,
                                    attempt_number=attempt_number,
                                    max_attempts=self._retry_policy.max_attempts,
                                    limiter_job_id=limiter_job_id,
                                    retryable=False,
                                    reason="stream_interrupted",
                                    message="The streamed response ended unexpectedly.",
                                    progress_callback=progress_callback,
                                )
                                self._log(
                                    logging.ERROR,
                                    "job_failed",
                                    provider=provider,
                                    model=model,
                                    operation=operation_name,
                                    base_job_id=base_job_id,
                                    attempt_number=attempt_number,
                                    user_code="stream_interrupted",
                                    safe_message="The streamed response ended unexpectedly.",
                                    streaming=True,
                                )
                                raise StreamInterruptedError(
                                    code="stream_interrupted",
                                    message="The streamed response ended unexpectedly.",
                                    retryable=False,
                                ) from None

                            user_error = UserVisibleError(
                                code=decision.user_code,
                                message=decision.user_message,
                                retryable=decision.retryable,
                                retry_to_front=self._retry_to_front(
                                    reason=decision.user_code,
                                    default_retry_to_front=decision.retry_to_front,
                                ),
                            )
                            counts_toward_retry_budget = self._counts_toward_retry_budget(
                                reason=decision.user_code,
                                lease_acquired=lease is not None,
                                busy_threshold_seconds=request.busy_threshold_seconds,
                            )
                            user_error.counts_toward_retry_budget = counts_toward_retry_budget
                            if not decision.retryable or (
                                counts_toward_retry_budget
                                and attempt_number >= self._retry_policy.max_attempts
                            ):
                                finish_job("failed")
                                await self._emit_progress(
                                    stage=RetryProgressStage.JOB_FAILED,
                                    provider=provider,
                                    model=model,
                                    operation=operation_name,
                                    base_job_id=base_job_id,
                                    streaming=True,
                                    attempt_number=attempt_number,
                                    max_attempts=self._retry_policy.max_attempts,
                                    limiter_job_id=limiter_job_id,
                                    retryable=decision.retryable,
                                    reason=decision.user_code,
                                    message=decision.user_message,
                                    progress_callback=progress_callback,
                                )
                                self._log(
                                    logging.ERROR,
                                    "job_failed",
                                    provider=provider,
                                    model=model,
                                    operation=operation_name,
                                    base_job_id=base_job_id,
                                    attempt_number=attempt_number,
                                    user_code=decision.user_code,
                                    safe_message=decision.user_message,
                                    streaming=True,
                                )
                                if (
                                    decision.retryable
                                    and attempt_number >= self._retry_policy.max_attempts
                                ):
                                    if decision.user_code == "model_busy":
                                        raise user_error from None
                                    raise RetryExhaustedError(
                                        code=decision.user_code,
                                        message=(
                                            "The request could not be completed after mul"
                                            "tiple attempts. Please try again later."
                                        ),
                                        retryable=False,
                                    ) from None
                                raise user_error from None
                            retry_to_front, rate_limit_front_requeues_used = (
                                self._bounded_retry_to_front(
                                    reason=decision.user_code,
                                    requested_retry_to_front=user_error.retry_to_front,
                                    rate_limit_front_requeues_used=rate_limit_front_requeues_used,
                                )
                            )
                            retry_reason = decision.user_code
                            next_attempt_number = (
                                attempt_number + 1 if counts_toward_retry_budget else attempt_number
                            )
                            retry_delay = self._retry_delay_seconds(
                                reason=decision.user_code,
                                attempt_number=next_attempt_number,
                            )
                            if self._retry_deadline_exceeded(
                                started_at,
                                max_elapsed_seconds=effective_timing.retry_max_elapsed_seconds,
                                extra_delay_seconds=retry_delay,
                            ):
                                finish_job("failed")
                                await self._emit_progress(
                                    stage=RetryProgressStage.JOB_FAILED,
                                    provider=provider,
                                    model=model,
                                    operation=operation_name,
                                    base_job_id=base_job_id,
                                    streaming=True,
                                    attempt_number=attempt_number,
                                    max_attempts=self._retry_policy.max_attempts,
                                    limiter_job_id=limiter_job_id,
                                    retryable=False,
                                    reason="retry_time_budget_exhausted",
                                    message=(
                                        "The request could not be completed within the re"
                                        "try time limit. Please try again later."
                                    ),
                                    progress_callback=progress_callback,
                                )
                                raise RetryExhaustedError(
                                    code="retry_time_budget_exhausted",
                                    message=(
                                        "The request could not be completed within the re"
                                        "try time limit. Please try again later."
                                    ),
                                    retryable=False,
                                ) from None
                            if counts_toward_retry_budget:
                                self._metrics.retry_scheduled(
                                    provider=provider,
                                    model=model,
                                    operation=operation_name,
                                    reason=decision.user_code,
                                    delay_seconds=retry_delay,
                                )
                                await self._emit_progress(
                                    stage=RetryProgressStage.RETRY_SCHEDULED,
                                    provider=provider,
                                    model=model,
                                    operation=operation_name,
                                    base_job_id=base_job_id,
                                    streaming=True,
                                    attempt_number=attempt_number,
                                    max_attempts=self._retry_policy.max_attempts,
                                    limiter_job_id=limiter_job_id,
                                    reason=decision.user_code,
                                    retry_delay_seconds=retry_delay,
                                    retryable=True,
                                    progress_callback=progress_callback,
                                )
                                self._log(
                                    logging.INFO,
                                    "retry_scheduled",
                                    provider=provider,
                                    model=model,
                                    operation=operation_name,
                                    base_job_id=base_job_id,
                                    attempt_number=attempt_number,
                                    retry_delay_seconds=retry_delay,
                                    user_code=decision.user_code,
                                    streaming=True,
                                )
                            else:
                                await self._emit_progress(
                                    stage=RetryProgressStage.QUEUE_DEFERRAL_RESCHEDULED,
                                    provider=provider,
                                    model=model,
                                    operation=operation_name,
                                    base_job_id=base_job_id,
                                    streaming=True,
                                    attempt_number=attempt_number,
                                    max_attempts=self._retry_policy.max_attempts,
                                    limiter_job_id=limiter_job_id,
                                    reason=decision.user_code,
                                    retry_delay_seconds=retry_delay,
                                    retryable=decision.retryable,
                                    progress_callback=progress_callback,
                                )
                                self._log(
                                    logging.INFO,
                                    "queue_deferral_rescheduled",
                                    provider=provider,
                                    model=model,
                                    operation=operation_name,
                                    base_job_id=base_job_id,
                                    attempt_number=attempt_number,
                                    retry_delay_seconds=retry_delay,
                                    user_code=decision.user_code,
                                    streaming=True,
                                )
                            if retry_delay > 0:
                                await asyncio.sleep(retry_delay)
                            if counts_toward_retry_budget:
                                attempt_number = next_attempt_number
                            limiter_attempt_number += 1
                            continue

                        elapsed_seconds = self._lease_elapsed_seconds(attempt_started, lease)
                        success_feedback = CompletionFeedback(elapsed_seconds=elapsed_seconds)
                        if result_feedback is not None:
                            feedback = result_feedback(last_chunk, context, elapsed_seconds)
                            if feedback is not None:
                                success_feedback = feedback
                        try:
                            await self._complete_lease(
                                lease,
                                feedback=success_feedback,
                            )
                            lease_finalized = True
                        except asyncio.CancelledError:
                            finish_job("cancelled")
                            raise
                        except BaseException as exc:
                            self._metrics.attempt_finished(
                                provider=provider,
                                model=model,
                                operation=operation_name,
                                outcome="failed",
                                duration_seconds=elapsed_seconds,
                                wait_seconds=getattr(lease, "waited_seconds", None),
                            )
                            finish_job("failed")
                            self._log(
                                logging.ERROR,
                                "attempt_finalization_failed",
                                provider=provider,
                                model=model,
                                operation=operation_name,
                                base_job_id=base_job_id,
                                limiter_job_id=limiter_job_id,
                                attempt_number=attempt_number,
                                error_type=type(exc).__name__,
                                user_code="internal_finalization_failure",
                                safe_message=self._internal_finalization_message(streaming=True),
                                streaming=True,
                            )
                            await self._emit_progress(
                                stage=RetryProgressStage.JOB_FAILED,
                                provider=provider,
                                model=model,
                                operation=operation_name,
                                base_job_id=base_job_id,
                                streaming=True,
                                attempt_number=attempt_number,
                                max_attempts=self._retry_policy.max_attempts,
                                limiter_job_id=limiter_job_id,
                                retryable=False,
                                reason="internal_finalization_failure",
                                message=self._internal_finalization_message(streaming=True),
                                progress_callback=progress_callback,
                            )
                            raise UserVisibleError(
                                code="internal_finalization_failure",
                                message=self._internal_finalization_message(streaming=True),
                                retryable=False,
                            ) from None

                        self._metrics.attempt_finished(
                            provider=provider,
                            model=model,
                            operation=operation_name,
                            outcome="success",
                            duration_seconds=elapsed_seconds,
                            wait_seconds=getattr(lease, "waited_seconds", None),
                        )
                        finish_job("success")
                        await self._emit_progress(
                            stage=RetryProgressStage.JOB_SUCCEEDED,
                            provider=provider,
                            model=model,
                            operation=operation_name,
                            base_job_id=base_job_id,
                            streaming=True,
                            attempt_number=attempt_number,
                            max_attempts=self._retry_policy.max_attempts,
                            limiter_job_id=limiter_job_id,
                            execution_seconds=elapsed_seconds,
                            wait_seconds=getattr(lease, "waited_seconds", None),
                            progress_callback=progress_callback,
                        )
                        self._log(
                            logging.INFO,
                            "job_succeeded",
                            provider=provider,
                            model=model,
                            operation=operation_name,
                            base_job_id=base_job_id,
                            attempt_number=attempt_number,
                            wait_seconds=getattr(lease, "waited_seconds", None),
                            execution_seconds=elapsed_seconds,
                            streaming=True,
                        )
                        return
                    finally:
                        if lease is not None and not lease_finalized:
                            cleanup_error: Exception | None = None
                            try:
                                await self._release_lease_after_stream_abandonment(lease)
                                lease_finalized = True
                            except asyncio.CancelledError:
                                raise
                            except Exception as exc:
                                cleanup_error = exc
                                self._log(
                                    logging.WARNING,
                                    "stream_cleanup_failed",
                                    provider=provider,
                                    model=model,
                                    operation=operation_name,
                                    base_job_id=base_job_id,
                                    limiter_job_id=limiter_job_id,
                                    attempt_number=attempt_number,
                                    error_type=type(exc).__name__,
                                    streaming=True,
                                )
                            if not stream_completed:
                                if cleanup_error is not None:
                                    finish_job("failed")
                                    raise UserVisibleError(
                                        code="internal_finalization_failure",
                                        message=self._internal_finalization_message(streaming=True),
                                        retryable=False,
                                    ) from None
                                finish_job("cancelled")

        return _stream()

    async def execute_stream_events(
        self,
        client: ClientT,
        operation: Callable[
            [ClientT, AttemptContext], AsyncIterator[ChunkT] | Awaitable[AsyncIterator[ChunkT]]
        ],
        *,
        request: RateLimitedRequest,
        classify_exception: ExceptionClassifier | None = None,
        result_feedback: StreamResultFeedbackFactory[ChunkT] | None = default_result_feedback,
        exception_feedback: ExceptionFeedbackFactory = default_exception_feedback,
        progress_callback: RetryProgressCallback | None = None,
    ) -> AsyncIterator[RetryProgressEvent | RetryStreamChunk[ChunkT]]:
        queue: asyncio.Queue[object] = asyncio.Queue()
        sentinel = object()
        stream_failure: BaseException | None = None

        async def queue_progress_event(event: RetryProgressEvent) -> None:
            queue.put_nowait(event)
            if progress_callback is None:
                return
            callback_result = progress_callback(event)
            if inspect.isawaitable(callback_result):
                await callback_result

        stream = await self.execute_stream(
            client,
            operation,
            request=request,
            classify_exception=classify_exception,
            result_feedback=result_feedback,
            exception_feedback=exception_feedback,
            progress_callback=queue_progress_event,
        )

        async def pump_stream() -> None:
            nonlocal stream_failure
            try:
                async for chunk in stream:
                    queue.put_nowait(RetryStreamChunk(chunk=chunk))
            except asyncio.CancelledError:
                raise
            except BaseException as exc:
                stream_failure = exc
            finally:
                queue.put_nowait(sentinel)

        pump_task = asyncio.create_task(
            pump_stream(),
            name="essential-rate-limiter-stream-events",
        )

        async def _events() -> AsyncIterator[RetryProgressEvent | RetryStreamChunk[ChunkT]]:
            try:
                while True:
                    item = await queue.get()
                    if item is sentinel:
                        break
                    yield cast(RetryProgressEvent | RetryStreamChunk[ChunkT], item)
                if stream_failure is not None:
                    raise stream_failure
            finally:
                aclose = getattr(stream, "aclose", None)
                if callable(aclose):
                    try:
                        close_result = aclose()
                        if inspect.isawaitable(close_result):
                            await close_result
                    except Exception:
                        pass
                if not pump_task.done():
                    pump_task.cancel()
                    try:
                        await pump_task
                    except asyncio.CancelledError:
                        pass

        return _events()

    async def _execute_attempt(
        self,
        client: ClientT,
        operation: Callable[[ClientT, AttemptContext], ResultT | Awaitable[ResultT]],
        *,
        request: RateLimitedRequest,
        base_job_id: str,
        attempt_number: int,
        limiter_attempt_number: int,
        retry_to_front: bool,
        busy_threshold_seconds: float | None,
        acquire_timeout_seconds: float | None,
        classifier: ExceptionClassifier,
        result_feedback: ResultFeedbackFactory[ResultT],
        exception_feedback: ExceptionFeedbackFactory,
        progress_callback: RetryProgressCallback | None,
    ) -> SuccessfulAttempt[ResultT]:
        limiter_job_id = f"{base_job_id}-attempt-{limiter_attempt_number}"
        context = AttemptContext(
            request=request,
            base_job_id=base_job_id,
            limiter_job_id=limiter_job_id,
            attempt_number=attempt_number,
            max_attempts=self._retry_policy.max_attempts,
        )
        provider = request.provider_name
        model = request.model
        operation_name = request.operation_name
        started_at = asyncio.get_running_loop().time()

        with self._span_recorder.span(
            "rate_limiter_retry.attempt",
            attributes={
                "provider": provider,
                "model": model,
                "operation": operation_name,
                "job_id": base_job_id,
                "attempt_number": attempt_number,
            },
        ):
            lease: LeaseLike | None = None
            try:
                estimated_wait_seconds = None
                estimated_queue_position = None
                if self._has_progress_listener(progress_callback):
                    (
                        estimated_wait_seconds,
                        estimated_queue_position,
                    ) = await self._estimate_queue_status(
                        request=request,
                        retry_to_front=retry_to_front,
                        busy_threshold_seconds=busy_threshold_seconds,
                    )
                await self._emit_progress(
                    stage=RetryProgressStage.WAITING_FOR_CAPACITY,
                    provider=provider,
                    model=model,
                    operation=operation_name,
                    base_job_id=base_job_id,
                    streaming=False,
                    attempt_number=attempt_number,
                    max_attempts=self._retry_policy.max_attempts,
                    limiter_job_id=limiter_job_id,
                    queue_position=estimated_queue_position,
                    eta_seconds=estimated_wait_seconds,
                    progress_callback=progress_callback,
                )
                async with self._execution_gate():
                    lease = await self._limiter.acquire(
                        model=request.model,
                        limits=request.limits,
                        estimated_tokens=request.estimated_tokens,
                        priority=request.priority,
                        retry_to_front=retry_to_front,
                        busy_threshold_seconds=busy_threshold_seconds,
                        timeout=acquire_timeout_seconds,
                        job_id=limiter_job_id,
                    )
                    self._metrics.attempt_started(
                        provider=provider,
                        model=model,
                        operation=operation_name,
                    )
                    await self._emit_progress(
                        stage=RetryProgressStage.ATTEMPT_STARTED,
                        provider=provider,
                        model=model,
                        operation=operation_name,
                        base_job_id=base_job_id,
                        streaming=False,
                        attempt_number=attempt_number,
                        max_attempts=self._retry_policy.max_attempts,
                        limiter_job_id=limiter_job_id,
                        wait_seconds=getattr(lease, "waited_seconds", None),
                        progress_callback=progress_callback,
                    )
                    operation_result = operation(client, context)
                    result = (
                        await operation_result
                        if inspect.isawaitable(operation_result)
                        else operation_result
                    )
            except BaseException as exc:
                if isinstance(exc, asyncio.CancelledError):
                    raise
                elapsed_seconds = self._lease_elapsed_seconds(started_at, lease)
                decision = classifier(exc, context)
                if lease is not None:
                    try:
                        await self._complete_lease(
                            lease,
                            feedback=exception_feedback(exc, context, elapsed_seconds, decision),
                        )
                    except asyncio.CancelledError:
                        raise
                    except BaseException as finalize_exc:
                        self._metrics.attempt_finished(
                            provider=provider,
                            model=model,
                            operation=operation_name,
                            outcome="failed",
                            duration_seconds=elapsed_seconds,
                            wait_seconds=getattr(lease, "waited_seconds", None),
                        )
                        self._log(
                            logging.ERROR,
                            "attempt_finalization_failed",
                            provider=provider,
                            model=model,
                            operation=operation_name,
                            base_job_id=base_job_id,
                            limiter_job_id=limiter_job_id,
                            attempt_number=attempt_number,
                            error_type=type(finalize_exc).__name__,
                            user_code="internal_finalization_failure",
                            safe_message=self._internal_finalization_message(),
                        )
                        raise UserVisibleError(
                            code="internal_finalization_failure",
                            message=self._internal_finalization_message(),
                            retryable=False,
                        ) from None
                if lease is not None:
                    self._metrics.attempt_finished(
                        provider=provider,
                        model=model,
                        operation=operation_name,
                        outcome="failed",
                        duration_seconds=elapsed_seconds,
                        wait_seconds=getattr(lease, "waited_seconds", None),
                    )
                self._log(
                    logging.WARNING if decision.retryable else logging.ERROR,
                    "attempt_failed",
                    provider=provider,
                    model=model,
                    operation=operation_name,
                    base_job_id=base_job_id,
                    limiter_job_id=limiter_job_id,
                    attempt_number=attempt_number,
                    error_type=type(exc).__name__,
                    retryable=decision.retryable,
                    user_code=decision.user_code,
                    safe_message=decision.user_message,
                )
                user_error = UserVisibleError(
                    code=decision.user_code,
                    message=decision.user_message,
                    retryable=decision.retryable,
                    retry_to_front=self._retry_to_front(
                        reason=decision.user_code,
                        default_retry_to_front=decision.retry_to_front,
                    ),
                )
                user_error.counts_toward_retry_budget = self._counts_toward_retry_budget(
                    reason=decision.user_code,
                    lease_acquired=lease is not None,
                    busy_threshold_seconds=request.busy_threshold_seconds,
                )
                raise user_error from None

            elapsed_seconds = self._lease_elapsed_seconds(started_at, lease)
            try:
                await self._complete_lease(
                    lease,
                    feedback=result_feedback(result, context, elapsed_seconds),
                )
            except asyncio.CancelledError:
                raise
            except BaseException as exc:
                self._metrics.attempt_finished(
                    provider=provider,
                    model=model,
                    operation=operation_name,
                    outcome="failed",
                    duration_seconds=elapsed_seconds,
                    wait_seconds=getattr(lease, "waited_seconds", None),
                )
                self._log(
                    logging.ERROR,
                    "attempt_finalization_failed",
                    provider=provider,
                    model=model,
                    operation=operation_name,
                    base_job_id=base_job_id,
                    limiter_job_id=limiter_job_id,
                    attempt_number=attempt_number,
                    error_type=type(exc).__name__,
                    user_code="internal_finalization_failure",
                    safe_message=self._internal_finalization_message(),
                )
                raise UserVisibleError(
                    code="internal_finalization_failure",
                    message=self._internal_finalization_message(),
                    retryable=False,
                ) from None

            self._metrics.attempt_finished(
                provider=provider,
                model=model,
                operation=operation_name,
                outcome="success",
                duration_seconds=elapsed_seconds,
                wait_seconds=getattr(lease, "waited_seconds", None),
            )
            return SuccessfulAttempt(
                result=result,
                elapsed_seconds=elapsed_seconds,
                wait_seconds=getattr(lease, "waited_seconds", None),
            )

    async def _complete_lease(
        self,
        lease: LeaseLike,
        *,
        feedback: CompletionFeedback | None,
    ) -> None:
        await lease.complete(feedback)

    async def _dispatch_progress_event(
        self,
        event: RetryProgressEvent,
        *,
        progress_callback: RetryProgressCallback | None,
    ) -> None:
        callbacks: list[RetryProgressCallback] = []
        for callback in (self._progress_callback, progress_callback):
            if callback is None:
                continue
            if any(callback is existing for existing in callbacks):
                continue
            callbacks.append(callback)

        for callback in callbacks:
            try:
                callback_result = callback(event)
                if inspect.isawaitable(callback_result):
                    await callback_result
            except asyncio.CancelledError:
                raise
            except Exception:
                continue

    async def _emit_progress(
        self,
        *,
        stage: RetryProgressStage,
        provider: str,
        model: str,
        operation: str,
        base_job_id: str,
        streaming: bool,
        progress_callback: RetryProgressCallback | None,
        attempt_number: int | None = None,
        max_attempts: int | None = None,
        limiter_job_id: str | None = None,
        retryable: bool | None = None,
        reason: str | None = None,
        retry_delay_seconds: float | None = None,
        queue_position: int | None = None,
        wait_seconds: float | None = None,
        execution_seconds: float | None = None,
        message: str | None = None,
        eta_seconds: float | None = None,
    ) -> None:
        await self._dispatch_progress_event(
            RetryProgressEvent(
                stage=stage,
                provider=provider,
                model=model,
                operation=operation,
                base_job_id=base_job_id,
                streaming=streaming,
                attempt_number=attempt_number,
                max_attempts=max_attempts,
                limiter_job_id=limiter_job_id,
                retryable=retryable,
                reason=reason,
                retry_delay_seconds=retry_delay_seconds,
                queue_position=queue_position,
                wait_seconds=wait_seconds,
                execution_seconds=execution_seconds,
                message=message,
                eta_seconds=eta_seconds,
            ),
            progress_callback=progress_callback,
        )

    def _log(self, level: int, event: str, **fields: Any) -> None:
        if not self._log_policy.should_log(level=level, event=event, fields=fields):
            return
        self._logger.log(level, event, extra={"event": event, **fields})

    def _internal_finalization_message(self, *, streaming: bool = False) -> str:
        if streaming:
            return (
                "The streamed response completed but the client could not finalize it safely. "
                "Verify the result before retrying."
            )
        return (
            "The request completed but the client could not finalize it safely. "
            "Verify the result before retrying."
        )

    def _retry_deadline_exceeded(
        self,
        started_at: float,
        *,
        max_elapsed_seconds: float | None = None,
        extra_delay_seconds: float = 0.0,
    ) -> bool:
        effective_max_elapsed_seconds = self._retry_policy.max_elapsed_seconds
        if max_elapsed_seconds is not None:
            effective_max_elapsed_seconds = max_elapsed_seconds
        if effective_max_elapsed_seconds is None:
            return False
        elapsed_seconds = asyncio.get_running_loop().time() - started_at
        return (elapsed_seconds + extra_delay_seconds) >= effective_max_elapsed_seconds
