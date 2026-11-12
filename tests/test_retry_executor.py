from __future__ import annotations

import asyncio
import errno
import logging
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import pytest

from essential_rate_limiter import (
    CompletionFeedback,
    CompletionStatus,
    ErrorClassification,
    LokiJsonFormatter,
    ModelLimits,
    NoOpRetryMetrics,
    QueueEstimate,
    RateLimitedRequest,
    RateLimitedRetryExecutor,
    RetryDecision,
    RetryExhaustedError,
    RetryLogPolicy,
    RetryPolicy,
    RetryProgressEvent,
    RetryProgressStage,
    RetryStreamChunk,
    StreamInterruptedError,
    UserVisibleError,
    default_exception_classifier,
    default_exception_feedback,
    default_result_feedback,
)
from essential_rate_limiter.errors import ModelBusyError
from essential_rate_limiter.retry import AttemptContext


@dataclass(slots=True)
class _LeaseStub:
    waited_seconds: float = 0.0
    completions: list[CompletionFeedback | None] = field(default_factory=list)
    complete_errors: list[BaseException] = field(default_factory=list)

    async def complete(self, feedback: CompletionFeedback | None = None) -> bool:
        self.completions.append(feedback)
        if self.complete_errors:
            raise self.complete_errors.pop(0)
        return True


@dataclass(slots=True)
class _CleanupReleaseLeaseStub(_LeaseStub):
    cleanup_release_errors: list[BaseException] = field(default_factory=list)
    cleanup_release_calls: int = 0

    async def cleanup_release(self) -> bool:
        self.cleanup_release_calls += 1
        if self.cleanup_release_errors:
            raise self.cleanup_release_errors.pop(0)
        return True


@dataclass(slots=True)
class _LimiterStub:
    leases: list[_LeaseStub]
    acquire_calls: int = 0
    estimate_calls: int = 0
    acquire_errors: list[BaseException] = field(default_factory=list)
    job_ids: list[str] = field(default_factory=list)
    retry_to_front_flags: list[bool] = field(default_factory=list)
    timeouts: list[float | None] = field(default_factory=list)
    busy_thresholds: list[float | None] = field(default_factory=list)
    on_acquire: Callable[[], None] | None = None
    acquire_delay_seconds: float = 0.0
    estimate_eta_seconds: float = 0.0
    estimate_queue_position: int | None = 1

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
    ) -> _LeaseStub:
        del model, limits, estimated_tokens, priority
        self.acquire_calls += 1
        if self.on_acquire is not None:
            self.on_acquire()
        self.retry_to_front_flags.append(retry_to_front)
        self.timeouts.append(timeout)
        self.busy_thresholds.append(busy_threshold_seconds)
        if self.acquire_delay_seconds > 0:
            await asyncio.sleep(self.acquire_delay_seconds)
        if self.acquire_errors:
            raise self.acquire_errors.pop(0)
        if job_id is not None:
            self.job_ids.append(job_id)
        return self.leases.pop(0)

    async def estimate(
        self,
        *,
        model: str,
        limits: ModelLimits,
        estimated_tokens: int,
        priority: bool = False,
        busy_threshold_seconds: float | None = None,
    ) -> QueueEstimate:
        del model, limits, estimated_tokens, priority, busy_threshold_seconds
        self.estimate_calls += 1
        return QueueEstimate(
            eta_seconds=self.estimate_eta_seconds,
            queue_position=self.estimate_queue_position,
            priority_depth=0,
            standard_depth=0,
        )


@dataclass(slots=True)
class _MetricsStub(NoOpRetryMetrics):
    retries: list[tuple[str, float]] = field(default_factory=list)
    attempts_finished: list[str] = field(default_factory=list)
    jobs_started: list[tuple[str, str, str]] = field(default_factory=list)
    jobs_finished: list[str] = field(default_factory=list)

    def job_started(self, *, provider: str, model: str, operation: str) -> None:
        self.jobs_started.append((provider, model, operation))

    def job_finished(
        self,
        *,
        provider: str,
        model: str,
        operation: str,
        outcome: str,
        duration_seconds: float,
    ) -> None:
        del provider, model, operation, duration_seconds
        self.jobs_finished.append(outcome)

    def retry_scheduled(
        self,
        *,
        provider: str,
        model: str,
        operation: str,
        reason: str,
        delay_seconds: float,
    ) -> None:
        del provider, model, operation
        self.retries.append((reason, delay_seconds))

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
        del provider, model, operation, duration_seconds, wait_seconds
        self.attempts_finished.append(outcome)


@dataclass(slots=True)
class _AttemptExecutionGateStub:
    active: int = 0
    enter_count: int = 0
    exit_count: int = 0
    events: list[str] = field(default_factory=list)

    async def __aenter__(self) -> None:
        self.enter_count += 1
        self.active += 1
        self.events.append(f"enter-{self.enter_count}")

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        self.exit_count += 1
        self.active -= 1
        self.events.append(f"exit-{self.exit_count}")


def _request() -> RateLimitedRequest:
    return RateLimitedRequest(
        provider_name="openai",
        model="gpt-5-nano",
        limits=ModelLimits(rpm=500, tpm=200_000),
        estimated_tokens=1_024,
        operation_name="chat_completion",
    )


class _RateLimitErrorStub(Exception):
    status_code = 429


@dataclass(slots=True)
class _ResponseStub:
    status_code: int
    headers: dict[str, str] = field(default_factory=dict)
    payload: Any = None
    text: str = ""

    def json(self) -> Any:
        if self.payload is None:
            raise ValueError("no json payload")
        return self.payload


class _HTTPStatusErrorStub(Exception):
    def __init__(self, response: _ResponseStub) -> None:
        super().__init__(f"http {response.status_code}")
        self.response = response
        self.status_code = response.status_code


def _attempt_context() -> AttemptContext:
    return AttemptContext(
        request=_request(),
        base_job_id="job-1",
        limiter_job_id="job-1-attempt-1",
        attempt_number=1,
        max_attempts=3,
    )


def _rate_limited_decision() -> RetryDecision:
    return RetryDecision(
        retryable=True,
        user_code="rate_limited",
        user_message="retry later",
        completion_status=CompletionStatus.RATE_LIMITED,
        error_classification=ErrorClassification.PROVIDER_OVERLOADED,
    )


def test_default_exception_feedback_extracts_retry_after_from_headers() -> None:
    response = _ResponseStub(
        status_code=429,
        headers={
            "retry-after-ms": "1500",
            "x-ratelimit-reset-requests": "8s",
        },
    )

    feedback = default_exception_feedback(
        _HTTPStatusErrorStub(response),
        _attempt_context(),
        0.5,
        _rate_limited_decision(),
    )

    assert feedback.status == CompletionStatus.RATE_LIMITED
    assert feedback.error_classification == ErrorClassification.PROVIDER_OVERLOADED
    assert feedback.rate_limit_retry_after_seconds == pytest.approx(8.0)


def test_default_exception_feedback_extracts_retry_after_from_gemini_body() -> None:
    message = "Quota exceeded for model gemini-2.5-flash-lite. Please retry in 37.417030519s."
    response = _ResponseStub(
        status_code=429,
        payload={
            "error": {
                "code": 429,
                "message": message,
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": "37s",
                    }
                ],
            }
        },
        text=message,
    )

    feedback = default_exception_feedback(
        _HTTPStatusErrorStub(response),
        _attempt_context(),
        0.5,
        _rate_limited_decision(),
    )

    assert feedback.status == CompletionStatus.RATE_LIMITED
    assert feedback.error_classification == ErrorClassification.PROVIDER_OVERLOADED
    assert feedback.rate_limit_retry_after_seconds == pytest.approx(37.417030519)


def test_default_exception_classifier_marks_http_400_as_caller_error() -> None:
    decision = default_exception_classifier(
        _HTTPStatusErrorStub(_ResponseStub(status_code=400)),
        _attempt_context(),
    )

    assert decision.retryable is False
    assert decision.user_code == "request_invalid"
    assert decision.error_classification == ErrorClassification.CALLER


def test_default_exception_classifier_marks_connection_reset_as_provider_transient() -> None:
    decision = default_exception_classifier(
        ConnectionError("provider socket reset"),
        _attempt_context(),
    )

    assert decision.retryable is True
    assert decision.user_code == "temporary_unavailable"
    assert decision.error_classification == ErrorClassification.PROVIDER_TRANSIENT


def test_default_exception_classifier_marks_insufficient_quota_as_provider_permanent() -> None:
    response = _ResponseStub(
        status_code=429,
        payload={
            "type": "insufficient_quota",
            "code": "insufficient_quota",
            "message": "You exceeded your current quota.",
        },
    )

    decision = default_exception_classifier(
        _HTTPStatusErrorStub(response),
        _attempt_context(),
    )

    assert decision.retryable is False
    assert decision.user_code == "quota_exhausted"
    assert decision.completion_status == CompletionStatus.ERROR
    assert decision.error_classification == ErrorClassification.PROVIDER_PERMANENT


def test_default_result_feedback_does_not_extract_success_wait_hint() -> None:
    feedback = default_result_feedback(
        {
            "response_headers": {
                "x-ratelimit-reset-requests": "12ms",
                "x-ratelimit-reset-tokens": "10ms",
            }
        },
        _attempt_context(),
        0.5,
    )

    assert feedback.status == CompletionStatus.SUCCESS
    assert feedback.rate_limit_retry_after_seconds is None


def test_default_exception_feedback_interprets_large_reset_header_as_absolute_timestamp() -> None:
    reset_at = int(datetime.now(timezone.utc).timestamp()) + 7
    response = _ResponseStub(
        status_code=429,
        headers={"x-ratelimit-reset-requests": str(reset_at)},
    )

    feedback = default_exception_feedback(
        _HTTPStatusErrorStub(response),
        _attempt_context(),
        0.5,
        _rate_limited_decision(),
    )

    assert feedback.status == CompletionStatus.RATE_LIMITED
    assert feedback.rate_limit_retry_after_seconds is not None
    assert 5.0 <= feedback.rate_limit_retry_after_seconds <= 7.5


def test_default_result_feedback_ignores_large_success_reset_header() -> None:
    reset_at = int(datetime.now(timezone.utc).timestamp()) + 7

    feedback = default_result_feedback(
        {
            "response_headers": {
                "x-ratelimit-reset-requests": str(reset_at),
            }
        },
        _attempt_context(),
        0.5,
    )

    assert feedback.status == CompletionStatus.SUCCESS
    assert feedback.rate_limit_retry_after_seconds is None


@pytest.mark.asyncio
async def test_execute_result_feedback_excludes_queue_wait() -> None:
    lease = _LeaseStub(waited_seconds=0.05)
    limiter = _LimiterStub(leases=[lease], acquire_delay_seconds=0.05)
    executor = RateLimitedRetryExecutor(
        limiter,
        retry_policy=RetryPolicy(max_attempts=1, initial_backoff_seconds=0.0),
    )

    async def operation(client: object, context: Any) -> dict[str, str]:
        del client, context
        return {"ok": "ok"}

    def result_feedback(
        result: dict[str, str], context: Any, elapsed_seconds: float
    ) -> CompletionFeedback:
        del result, context
        return CompletionFeedback(elapsed_seconds=elapsed_seconds)

    await executor.execute(object(), operation, request=_request(), result_feedback=result_feedback)

    assert lease.completions[0] is not None
    assert lease.completions[0].elapsed_seconds is not None
    assert lease.completions[0].elapsed_seconds < 0.03


@pytest.mark.asyncio
async def test_execute_retries_transient_provider_error_then_succeeds() -> None:
    first_lease = _LeaseStub(waited_seconds=1.0)
    second_lease = _LeaseStub(waited_seconds=0.5)
    limiter = _LimiterStub(leases=[first_lease, second_lease])
    metrics = _MetricsStub()
    executor = RateLimitedRetryExecutor(
        limiter,
        retry_policy=RetryPolicy(max_attempts=2, initial_backoff_seconds=1.5, jitter_ratio=0.0),
        metrics=metrics,
    )
    calls = 0

    async def operation(client: object, context: Any) -> str:
        del client, context
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ConnectionError("provider socket reset")
        return "ok"

    result = await executor.execute(object(), operation, request=_request())

    assert result == "ok"
    assert calls == 2
    assert metrics.attempts_finished == ["failed", "success"]
    assert metrics.retries == [("temporary_unavailable", 1.5)]
    assert first_lease.completions[0].error_classification == ErrorClassification.PROVIDER_TRANSIENT


@pytest.mark.asyncio
async def test_execute_retries_network_errno_os_error_then_succeeds() -> None:
    limiter = _LimiterStub(leases=[_LeaseStub(waited_seconds=0.0), _LeaseStub(waited_seconds=0.0)])
    executor = RateLimitedRetryExecutor(
        limiter,
        retry_policy=RetryPolicy(max_attempts=2, initial_backoff_seconds=0.0),
    )
    calls = 0

    async def operation(client: object, context: Any) -> str:
        del client, context
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError(errno.ECONNRESET, "connection reset by peer")
        return "ok"

    result = await executor.execute(object(), operation, request=_request())

    assert result == "ok"
    assert calls == 2


@pytest.mark.asyncio
async def test_execute_does_not_retry_non_network_os_error() -> None:
    limiter = _LimiterStub(leases=[_LeaseStub(waited_seconds=0.0), _LeaseStub(waited_seconds=0.0)])
    executor = RateLimitedRetryExecutor(
        limiter,
        retry_policy=RetryPolicy(max_attempts=2, initial_backoff_seconds=0.0),
    )

    async def operation(client: object, context: Any) -> str:
        del client, context
        raise OSError(errno.EMFILE, "too many open files")

    with pytest.raises(UserVisibleError) as exc_info:
        await executor.execute(object(), operation, request=_request())

    assert limiter.acquire_calls == 1
    assert exc_info.value.code == "request_failed"
    assert exc_info.value.retryable is False


@pytest.mark.asyncio
async def test_execute_does_not_retry_insufficient_quota_429() -> None:
    lease = _LeaseStub(waited_seconds=0.0)
    limiter = _LimiterStub(leases=[lease, _LeaseStub(waited_seconds=0.0)])
    executor = RateLimitedRetryExecutor(
        limiter,
        retry_policy=RetryPolicy(max_attempts=2, initial_backoff_seconds=0.0),
    )
    response = _ResponseStub(
        status_code=429,
        payload={
            "error": {
                "type": "insufficient_quota",
                "code": "insufficient_quota",
                "message": "You exceeded your current quota.",
            }
        },
    )

    async def operation(client: object, context: Any) -> str:
        del client, context
        raise _HTTPStatusErrorStub(response)

    with pytest.raises(UserVisibleError) as exc_info:
        await executor.execute(object(), operation, request=_request())

    assert limiter.acquire_calls == 1
    assert exc_info.value.code == "quota_exhausted"
    assert exc_info.value.retryable is False
    assert lease.completions[0] is not None
    assert lease.completions[0].status == CompletionStatus.ERROR
    assert lease.completions[0].error_classification == ErrorClassification.PROVIDER_PERMANENT


@pytest.mark.asyncio
async def test_execute_raises_sanitized_retry_exhausted_error() -> None:
    limiter = _LimiterStub(leases=[_LeaseStub(waited_seconds=0.0), _LeaseStub(waited_seconds=0.0)])
    executor = RateLimitedRetryExecutor(
        limiter,
        retry_policy=RetryPolicy(max_attempts=2, initial_backoff_seconds=0.0),
    )

    async def operation(client: object, context: Any) -> str:
        del client, context
        raise ConnectionError("provider socket reset with internal host details")

    with pytest.raises(RetryExhaustedError) as exc_info:
        await executor.execute(object(), operation, request=_request())

    assert exc_info.value.retryable is False
    assert "internal host details" not in str(exc_info.value)


@pytest.mark.asyncio
async def test_execute_sanitizes_busy_error() -> None:
    limiter = _LimiterStub(
        leases=[],
        acquire_errors=[
            ModelBusyError(model="gpt-5-nano", eta_seconds=30.0, queue_position=5),
        ],
    )
    executor = RateLimitedRetryExecutor(
        limiter,
        retry_policy=RetryPolicy(max_attempts=1, initial_backoff_seconds=0.0),
    )

    async def operation(client: object, context: Any) -> str:
        del client, context
        return "ok"

    with pytest.raises(UserVisibleError) as exc_info:
        await executor.execute(object(), operation, request=_request())

    assert exc_info.value.code == "model_busy"
    assert "gpt-5-nano" not in str(exc_info.value)


@pytest.mark.asyncio
async def test_execute_requeues_busy_retry_to_front() -> None:
    limiter = _LimiterStub(
        leases=[_LeaseStub(waited_seconds=0.1)],
        acquire_errors=[ModelBusyError(model="gpt-5-nano", eta_seconds=30.0, queue_position=5)],
    )
    executor = RateLimitedRetryExecutor(
        limiter,
        retry_policy=RetryPolicy(max_attempts=2, initial_backoff_seconds=0.0),
    )

    async def operation(client: object, context: Any) -> str:
        del client, context
        return "ok"

    result = await executor.execute(object(), operation, request=_request())

    assert result == "ok"
    assert limiter.retry_to_front_flags == [False, True]


@pytest.mark.asyncio
async def test_execute_busy_retry_uses_queue_wait_without_local_delay() -> None:
    limiter = _LimiterStub(
        leases=[_LeaseStub(waited_seconds=0.1)],
        acquire_errors=[ModelBusyError(model="gpt-5-nano", eta_seconds=30.0, queue_position=5)],
    )
    metrics = _MetricsStub()
    executor = RateLimitedRetryExecutor(
        limiter,
        retry_policy=RetryPolicy(max_attempts=2, initial_backoff_seconds=5.0, jitter_ratio=0.0),
        metrics=metrics,
    )
    request = RateLimitedRequest(
        provider_name="openai",
        model="gpt-5-nano",
        limits=ModelLimits(rpm=500, tpm=200_000),
        estimated_tokens=1_024,
        operation_name="chat_completion",
        busy_threshold_seconds=120.0,
    )

    async def operation(client: object, context: Any) -> str:
        del client, context
        return "ok"

    result = await executor.execute(object(), operation, request=request)

    assert result == "ok"
    assert limiter.retry_to_front_flags == [False, True]
    assert limiter.busy_thresholds == [120.0, 0.0]
    assert metrics.retries == []
    assert metrics.attempts_finished == ["success"]


@pytest.mark.asyncio
async def test_execute_busy_deferrals_do_not_consume_attempt_budget() -> None:
    limiter = _LimiterStub(
        leases=[_LeaseStub(waited_seconds=0.1)],
        acquire_errors=[
            ModelBusyError(model="gpt-5-nano", eta_seconds=30.0, queue_position=5),
            ModelBusyError(model="gpt-5-nano", eta_seconds=30.0, queue_position=4),
        ],
    )
    metrics = _MetricsStub()
    executor = RateLimitedRetryExecutor(
        limiter,
        retry_policy=RetryPolicy(max_attempts=1, initial_backoff_seconds=0.0),
        metrics=metrics,
    )
    request = RateLimitedRequest(
        provider_name="openai",
        model="gpt-5-nano",
        limits=ModelLimits(rpm=500, tpm=200_000),
        estimated_tokens=1_024,
        operation_name="chat_completion",
        busy_threshold_seconds=120.0,
    )
    calls = 0

    async def operation(client: object, context: Any) -> str:
        del client, context
        nonlocal calls
        calls += 1
        return "ok"

    result = await executor.execute(object(), operation, request=request)

    assert result == "ok"
    assert calls == 1
    assert limiter.acquire_calls == 3
    assert limiter.retry_to_front_flags == [False, True, True]
    assert limiter.busy_thresholds == [120.0, 0.0, 0.0]
    assert metrics.retries == []
    assert metrics.attempts_finished == ["success"]


@pytest.mark.asyncio
async def test_execute_requeues_provider_rate_limits_in_normal_queue_order() -> None:
    first_lease = _LeaseStub(waited_seconds=0.1)
    second_lease = _LeaseStub(waited_seconds=0.2)
    limiter = _LimiterStub(leases=[first_lease, second_lease])
    metrics = _MetricsStub()
    executor = RateLimitedRetryExecutor(
        limiter,
        retry_policy=RetryPolicy(
            max_attempts=2,
            initial_backoff_seconds=1.5,
            jitter_ratio=0.0,
            rate_limit_local_delay_seconds=0.0,
        ),
        metrics=metrics,
    )
    calls = 0

    async def operation(client: object, context: Any) -> str:
        del client, context
        nonlocal calls
        calls += 1
        if calls == 1:
            raise _RateLimitErrorStub("429")
        return "ok"

    result = await executor.execute(object(), operation, request=_request())

    assert result == "ok"
    assert calls == 2
    assert limiter.retry_to_front_flags == [False, False]
    assert metrics.retries == [("rate_limited", 0.0)]
    assert first_lease.completions[0] is not None
    assert first_lease.completions[0].status == CompletionStatus.RATE_LIMITED


@pytest.mark.asyncio
async def test_execute_attaches_provider_retry_after_to_rate_limited_feedback() -> None:
    first_lease = _LeaseStub(waited_seconds=0.1)
    second_lease = _LeaseStub(waited_seconds=0.2)
    limiter = _LimiterStub(leases=[first_lease, second_lease])
    executor = RateLimitedRetryExecutor(
        limiter,
        retry_policy=RetryPolicy(
            max_attempts=2,
            initial_backoff_seconds=0.0,
            jitter_ratio=0.0,
            rate_limit_local_delay_seconds=0.0,
        ),
    )
    calls = 0
    rate_limit_response = _ResponseStub(
        status_code=429,
        payload={
            "error": {
                "message": "Please retry in 12.5s.",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": "12s",
                    }
                ],
            }
        },
        text="Please retry in 12.5s.",
    )

    async def operation(client: object, context: Any) -> str:
        del client, context
        nonlocal calls
        calls += 1
        if calls == 1:
            raise _HTTPStatusErrorStub(rate_limit_response)
        return "ok"

    result = await executor.execute(object(), operation, request=_request())

    assert result == "ok"
    assert first_lease.completions[0] is not None
    assert first_lease.completions[0].status == CompletionStatus.RATE_LIMITED
    assert first_lease.completions[0].rate_limit_retry_after_seconds == pytest.approx(12.5)


@pytest.mark.asyncio
async def test_rate_limit_retry_releases_gate_and_requeues_front() -> None:
    first_lease = _LeaseStub(waited_seconds=0.1)
    second_lease = _LeaseStub(waited_seconds=0.2)
    execution_gate = _AttemptExecutionGateStub()
    acquire_gate_states: list[int] = []

    def observe_acquire() -> None:
        acquire_gate_states.append(execution_gate.active)

    limiter = _LimiterStub(
        leases=[first_lease, second_lease],
        on_acquire=observe_acquire,
    )
    executor = RateLimitedRetryExecutor(
        limiter,
        retry_policy=RetryPolicy(
            max_attempts=2,
            initial_backoff_seconds=0.0,
            rate_limit_retry_to_front=True,
            rate_limit_local_delay_seconds=0.0,
        ),
        attempt_execution_gate=execution_gate,
    )
    calls = 0

    async def operation(client: object, context: Any) -> str:
        del client, context
        nonlocal calls
        assert execution_gate.active == 1
        calls += 1
        if calls == 1:
            raise _RateLimitErrorStub("429")
        return "ok"

    result = await executor.execute(object(), operation, request=_request())

    assert result == "ok"
    assert calls == 2
    assert limiter.retry_to_front_flags == [False, True]
    assert acquire_gate_states == [1, 1]
    assert execution_gate.events == ["enter-1", "exit-1", "enter-2", "exit-2"]
    assert execution_gate.active == 0


@pytest.mark.asyncio
async def test_execute_rate_limited_retry_caps_front_requeues() -> None:
    leases = [
        _LeaseStub(waited_seconds=0.1),
        _LeaseStub(waited_seconds=0.2),
        _LeaseStub(waited_seconds=0.3),
    ]
    limiter = _LimiterStub(leases=leases)
    executor = RateLimitedRetryExecutor(
        limiter,
        retry_policy=RetryPolicy(
            max_attempts=3,
            initial_backoff_seconds=0.0,
            rate_limit_retry_to_front=True,
            rate_limit_retry_to_front_max_requeues=1,
            rate_limit_local_delay_seconds=0.0,
        ),
    )
    calls = 0

    async def operation(client: object, context: Any) -> str:
        del client, context
        nonlocal calls
        calls += 1
        if calls < 3:
            raise _RateLimitErrorStub("429")
        return "ok"

    result = await executor.execute(object(), operation, request=_request())

    assert result == "ok"
    assert calls == 3
    assert limiter.retry_to_front_flags == [False, True, False]


@pytest.mark.asyncio
async def test_execute_does_not_attach_success_wait_hint_to_feedback() -> None:
    lease = _LeaseStub(waited_seconds=0.1)
    limiter = _LimiterStub(leases=[lease])
    executor = RateLimitedRetryExecutor(
        limiter,
        retry_policy=RetryPolicy(max_attempts=1, initial_backoff_seconds=0.0),
    )

    async def operation(client: object, context: Any) -> dict[str, Any]:
        del client, context
        return {
            "response_headers": {
                "x-ratelimit-reset-requests": "12ms",
                "x-ratelimit-reset-tokens": "10ms",
            }
        }

    await executor.execute(object(), operation, request=_request())

    assert lease.completions[0] is not None
    assert lease.completions[0].status == CompletionStatus.SUCCESS
    assert lease.completions[0].rate_limit_retry_after_seconds is None


@pytest.mark.asyncio
async def test_execute_honors_explicit_acquire_timeout_over_busy_threshold() -> None:
    limiter = _LimiterStub(leases=[_LeaseStub(waited_seconds=0.0)])
    executor = RateLimitedRetryExecutor(
        limiter,
        retry_policy=RetryPolicy(max_attempts=1, initial_backoff_seconds=0.0),
    )
    request = RateLimitedRequest(
        provider_name="openai",
        model="gpt-5-nano",
        limits=ModelLimits(rpm=500, tpm=200_000),
        estimated_tokens=1_024,
        operation_name="chat_completion",
        busy_threshold_seconds=120.0,
        acquire_timeout_seconds=30.0,
    )

    async def operation(client: object, context: Any) -> str:
        del client, context
        return "ok"

    result = await executor.execute(object(), operation, request=request)

    assert result == "ok"
    assert limiter.timeouts == [30.0]


@pytest.mark.asyncio
async def test_execute_honors_retry_budget_even_when_busy_threshold_is_larger() -> None:
    limiter = _LimiterStub(leases=[_LeaseStub(waited_seconds=0.0), _LeaseStub(waited_seconds=0.0)])
    executor = RateLimitedRetryExecutor(
        limiter,
        retry_policy=RetryPolicy(
            max_attempts=2,
            max_elapsed_seconds=0.01,
            initial_backoff_seconds=0.0,
        ),
    )
    request = RateLimitedRequest(
        provider_name="openai",
        model="gpt-5-nano",
        limits=ModelLimits(rpm=500, tpm=200_000),
        estimated_tokens=1_024,
        operation_name="chat_completion",
        busy_threshold_seconds=0.1,
    )
    calls = 0

    async def operation(client: object, context: Any) -> str:
        del client, context
        nonlocal calls
        calls += 1
        if calls == 1:
            await asyncio.sleep(0.03)
            raise ConnectionError("temporary")
        return "ok"

    with pytest.raises(RetryExhaustedError) as exc_info:
        await executor.execute(object(), operation, request=request)

    assert exc_info.value.code == "retry_time_budget_exhausted"
    assert calls == 1
    assert limiter.acquire_calls == 1


@pytest.mark.asyncio
async def test_execute_stops_when_retry_time_budget_is_exceeded() -> None:
    limiter = _LimiterStub(leases=[_LeaseStub(waited_seconds=0.0)])
    executor = RateLimitedRetryExecutor(
        limiter,
        retry_policy=RetryPolicy(
            max_attempts=5,
            max_elapsed_seconds=0.01,
            initial_backoff_seconds=0.02,
        ),
    )

    async def operation(client: object, context: Any) -> str:
        del client, context
        raise ConnectionError("temporary")

    with pytest.raises(RetryExhaustedError) as exc_info:
        await executor.execute(object(), operation, request=_request())

    assert exc_info.value.code == "retry_time_budget_exhausted"


@pytest.mark.asyncio
async def test_execute_does_not_retry_when_finalize_fails_after_success() -> None:
    limiter = _LimiterStub(
        leases=[
            _LeaseStub(
                waited_seconds=0.0,
                complete_errors=[ConnectionError("cleanup socket reset with internal host")],
            )
        ]
    )
    metrics = _MetricsStub()
    executor = RateLimitedRetryExecutor(
        limiter,
        retry_policy=RetryPolicy(max_attempts=3, initial_backoff_seconds=0.0),
        metrics=metrics,
    )
    calls = 0

    async def operation(client: object, context: Any) -> str:
        del client, context
        nonlocal calls
        calls += 1
        return "ok"

    with pytest.raises(UserVisibleError) as exc_info:
        await executor.execute(object(), operation, request=_request())

    assert calls == 1
    assert limiter.acquire_calls == 1
    assert metrics.retries == []
    assert exc_info.value.retryable is False
    assert exc_info.value.code == "internal_finalization_failure"
    assert "internal host" not in str(exc_info.value)


@pytest.mark.asyncio
async def test_execute_raises_sanitized_error_when_failure_cleanup_fails() -> None:
    limiter = _LimiterStub(
        leases=[
            _LeaseStub(
                waited_seconds=0.0,
                complete_errors=[ConnectionError("cleanup socket reset with internal host")],
            )
        ]
    )
    metrics = _MetricsStub()
    executor = RateLimitedRetryExecutor(
        limiter,
        retry_policy=RetryPolicy(max_attempts=3, initial_backoff_seconds=0.0),
        metrics=metrics,
    )

    async def operation(client: object, context: Any) -> str:
        del client, context
        raise ConnectionError("provider socket reset")

    with pytest.raises(UserVisibleError) as exc_info:
        await executor.execute(object(), operation, request=_request())

    assert limiter.acquire_calls == 1
    assert metrics.retries == []
    assert metrics.attempts_finished == ["failed"]
    assert exc_info.value.retryable is False
    assert exc_info.value.code == "internal_finalization_failure"
    assert "internal host" not in str(exc_info.value)


@pytest.mark.asyncio
async def test_execute_stream_retries_before_first_chunk() -> None:
    limiter = _LimiterStub(leases=[_LeaseStub(waited_seconds=0.2), _LeaseStub(waited_seconds=0.1)])
    executor = RateLimitedRetryExecutor(
        limiter,
        retry_policy=RetryPolicy(max_attempts=2, initial_backoff_seconds=0.0),
    )
    calls = 0

    async def operation(client: object, context: Any) -> AsyncIterator[str]:
        del client, context
        nonlocal calls
        calls += 1

        async def _gen() -> AsyncIterator[str]:
            if calls == 1:
                raise ConnectionError("temporary")
            yield "a"
            yield "b"

        return _gen()

    stream = await executor.execute_stream(object(), operation, request=_request())
    chunks = [chunk async for chunk in stream]

    assert chunks == ["a", "b"]
    assert calls == 2


@pytest.mark.asyncio
async def test_execute_stream_logs_retry_events_before_first_chunk(
    caplog: pytest.LogCaptureFixture,
) -> None:
    limiter = _LimiterStub(leases=[_LeaseStub(waited_seconds=0.2), _LeaseStub(waited_seconds=0.1)])
    executor = RateLimitedRetryExecutor(
        limiter,
        retry_policy=RetryPolicy(
            max_attempts=2,
            initial_backoff_seconds=1.25,
            jitter_ratio=0.0,
        ),
        log_policy=RetryLogPolicy.verbose(),
    )
    caplog.set_level(logging.INFO, logger="essential_rate_limiter.retry")
    calls = 0

    async def operation(client: object, context: Any) -> AsyncIterator[str]:
        del client, context
        nonlocal calls
        calls += 1

        async def _gen() -> AsyncIterator[str]:
            if calls == 1:
                raise ConnectionError("temporary")
            yield "a"

        return _gen()

    stream = await executor.execute_stream(object(), operation, request=_request())
    chunks = [chunk async for chunk in stream]

    assert chunks == ["a"]
    assert calls == 2
    events = [getattr(record, "event", None) for record in caplog.records]
    assert "attempt_failed" in events
    assert "retry_scheduled" in events


@pytest.mark.asyncio
async def test_execute_stream_production_log_policy_suppresses_retry_chatter(
    caplog: pytest.LogCaptureFixture,
) -> None:
    limiter = _LimiterStub(leases=[_LeaseStub(waited_seconds=0.2), _LeaseStub(waited_seconds=0.1)])
    executor = RateLimitedRetryExecutor(
        limiter,
        retry_policy=RetryPolicy(
            max_attempts=2,
            initial_backoff_seconds=1.25,
            jitter_ratio=0.0,
        ),
    )
    caplog.set_level(logging.INFO, logger="essential_rate_limiter.retry")
    calls = 0

    async def operation(client: object, context: Any) -> AsyncIterator[str]:
        del client, context
        nonlocal calls
        calls += 1

        async def _gen() -> AsyncIterator[str]:
            if calls == 1:
                raise ConnectionError("temporary")
            yield "a"

        return _gen()

    stream = await executor.execute_stream(object(), operation, request=_request())
    chunks = [chunk async for chunk in stream]

    assert chunks == ["a"]
    assert calls == 2
    events = [getattr(record, "event", None) for record in caplog.records]
    assert "attempt_failed" not in events
    assert "retry_scheduled" not in events
    assert "job_succeeded" not in events


@pytest.mark.asyncio
async def test_execute_stream_events_yield_progress_and_chunks() -> None:
    limiter = _LimiterStub(
        leases=[_LeaseStub(waited_seconds=0.2)],
        estimate_eta_seconds=1.5,
        estimate_queue_position=3,
    )
    executor = RateLimitedRetryExecutor(
        limiter,
        retry_policy=RetryPolicy(max_attempts=1, initial_backoff_seconds=0.0),
    )

    async def operation(client: object, context: Any) -> AsyncIterator[str]:
        del client, context

        async def _gen() -> AsyncIterator[str]:
            yield "a"
            yield "b"

        return _gen()

    stream = await executor.execute_stream_events(object(), operation, request=_request())
    items = [item async for item in stream]

    chunks = [item.chunk for item in items if isinstance(item, RetryStreamChunk)]
    progress_items = [item for item in items if isinstance(item, RetryProgressEvent)]
    stages = [item.stage for item in progress_items]
    waiting_event = next(
        item for item in progress_items if item.stage == RetryProgressStage.WAITING_FOR_CAPACITY
    )

    assert chunks == ["a", "b"]
    assert stages == [
        RetryProgressStage.JOB_STARTED,
        RetryProgressStage.WAITING_FOR_CAPACITY,
        RetryProgressStage.ATTEMPT_STARTED,
        RetryProgressStage.JOB_SUCCEEDED,
    ]
    assert waiting_event.eta_seconds == pytest.approx(1.5)
    assert waiting_event.queue_position == 3


@pytest.mark.asyncio
async def test_execute_progress_callback_waiting_event_includes_eta() -> None:
    limiter = _LimiterStub(
        leases=[_LeaseStub(waited_seconds=0.2)],
        estimate_eta_seconds=2.75,
        estimate_queue_position=4,
    )
    executor = RateLimitedRetryExecutor(
        limiter,
        retry_policy=RetryPolicy(max_attempts=1, initial_backoff_seconds=0.0),
    )
    events: list[RetryProgressEvent] = []

    async def operation(client: object, context: Any) -> str:
        del client, context
        return "ok"

    result = await executor.execute(
        object(),
        operation,
        request=_request(),
        progress_callback=events.append,
    )

    waiting_event = next(
        item for item in events if item.stage == RetryProgressStage.WAITING_FOR_CAPACITY
    )

    assert result == "ok"
    assert waiting_event.eta_seconds == pytest.approx(2.75)
    assert waiting_event.queue_position == 4


@pytest.mark.asyncio
async def test_execute_without_progress_listener_skips_queue_estimate_lookup() -> None:
    limiter = _LimiterStub(
        leases=[_LeaseStub(waited_seconds=0.2)],
        estimate_eta_seconds=9.0,
        estimate_queue_position=7,
    )
    executor = RateLimitedRetryExecutor(
        limiter,
        retry_policy=RetryPolicy(max_attempts=1, initial_backoff_seconds=0.0),
    )

    async def operation(client: object, context: Any) -> str:
        del client, context
        return "ok"

    result = await executor.execute(object(), operation, request=_request())

    assert result == "ok"
    assert limiter.estimate_calls == 0


@pytest.mark.asyncio
async def test_execute_stream_events_yield_retry_progress_before_success() -> None:
    limiter = _LimiterStub(leases=[_LeaseStub(waited_seconds=0.2), _LeaseStub(waited_seconds=0.1)])
    executor = RateLimitedRetryExecutor(
        limiter,
        retry_policy=RetryPolicy(max_attempts=2, initial_backoff_seconds=1.25, jitter_ratio=0.0),
    )
    calls = 0

    async def operation(client: object, context: Any) -> AsyncIterator[str]:
        del client, context
        nonlocal calls
        calls += 1

        async def _gen() -> AsyncIterator[str]:
            if calls == 1:
                raise ConnectionError("temporary")
            yield "a"

        return _gen()

    stream = await executor.execute_stream_events(object(), operation, request=_request())
    items = [item async for item in stream]

    chunks = [item.chunk for item in items if isinstance(item, RetryStreamChunk)]
    progress_items = [item for item in items if isinstance(item, RetryProgressEvent)]
    retry_events = [
        item for item in progress_items if item.stage == RetryProgressStage.RETRY_SCHEDULED
    ]

    assert chunks == ["a"]
    assert len(retry_events) == 1
    assert retry_events[0].reason == "temporary_unavailable"
    assert retry_events[0].attempt_number == 1
    assert retry_events[0].retry_delay_seconds == pytest.approx(1.25)


@pytest.mark.asyncio
async def test_execute_stream_attaches_result_feedback_from_last_chunk() -> None:
    lease = _LeaseStub(waited_seconds=0.2)
    limiter = _LimiterStub(leases=[lease])
    executor = RateLimitedRetryExecutor(
        limiter,
        retry_policy=RetryPolicy(max_attempts=1, initial_backoff_seconds=0.0),
    )

    async def operation(client: object, context: Any) -> AsyncIterator[dict[str, int]]:
        del client, context

        async def _gen() -> AsyncIterator[dict[str, int]]:
            yield {"output_tokens": 3, "total_tokens": 5}
            yield {"output_tokens": 8, "total_tokens": 13}

        return _gen()

    def result_feedback(
        result: dict[str, int] | None, context: Any, elapsed_seconds: float
    ) -> CompletionFeedback:
        del context
        assert result is not None
        return CompletionFeedback(
            output_tokens=result["output_tokens"],
            total_tokens=result["total_tokens"],
            elapsed_seconds=elapsed_seconds,
        )

    stream = await executor.execute_stream(
        object(),
        operation,
        request=_request(),
        result_feedback=result_feedback,
    )
    chunks = [chunk async for chunk in stream]

    assert chunks == [
        {"output_tokens": 3, "total_tokens": 5},
        {"output_tokens": 8, "total_tokens": 13},
    ]
    assert lease.completions[0] is not None
    assert lease.completions[0].output_tokens == 8
    assert lease.completions[0].total_tokens == 13
    assert lease.completions[0].elapsed_seconds is not None
    assert lease.completions[0].elapsed_seconds >= 0.0


@pytest.mark.asyncio
async def test_execute_stream_result_feedback_excludes_queue_wait() -> None:
    lease = _LeaseStub(waited_seconds=0.05)
    limiter = _LimiterStub(leases=[lease], acquire_delay_seconds=0.05)
    executor = RateLimitedRetryExecutor(
        limiter,
        retry_policy=RetryPolicy(max_attempts=1, initial_backoff_seconds=0.0),
    )

    async def operation(client: object, context: Any) -> AsyncIterator[str]:
        del client, context

        async def _gen() -> AsyncIterator[str]:
            yield "chunk"

        return _gen()

    def result_feedback(
        result: str | None, context: Any, elapsed_seconds: float
    ) -> CompletionFeedback:
        del result, context
        return CompletionFeedback(elapsed_seconds=elapsed_seconds)

    stream = await executor.execute_stream(
        object(),
        operation,
        request=_request(),
        result_feedback=result_feedback,
    )
    _ = [chunk async for chunk in stream]

    assert lease.completions[0] is not None
    assert lease.completions[0].elapsed_seconds is not None
    assert lease.completions[0].elapsed_seconds < 0.03


@pytest.mark.asyncio
async def test_execute_stream_busy_deferrals_do_not_consume_attempt_budget() -> None:
    limiter = _LimiterStub(
        leases=[_LeaseStub(waited_seconds=0.1)],
        acquire_errors=[
            ModelBusyError(model="gpt-5-nano", eta_seconds=30.0, queue_position=5),
            ModelBusyError(model="gpt-5-nano", eta_seconds=30.0, queue_position=4),
        ],
    )
    metrics = _MetricsStub()
    executor = RateLimitedRetryExecutor(
        limiter,
        retry_policy=RetryPolicy(max_attempts=1, initial_backoff_seconds=0.0),
        metrics=metrics,
    )
    request = RateLimitedRequest(
        provider_name="openai",
        model="gpt-5-nano",
        limits=ModelLimits(rpm=500, tpm=200_000),
        estimated_tokens=1_024,
        operation_name="chat_completion",
        busy_threshold_seconds=120.0,
    )
    calls = 0

    async def operation(client: object, context: Any) -> AsyncIterator[str]:
        del client, context
        nonlocal calls
        calls += 1

        async def _gen() -> AsyncIterator[str]:
            yield "a"

        return _gen()

    stream = await executor.execute_stream(object(), operation, request=request)
    chunks = [chunk async for chunk in stream]

    assert chunks == ["a"]
    assert calls == 1
    assert limiter.acquire_calls == 3
    assert limiter.retry_to_front_flags == [False, True, True]
    assert limiter.busy_thresholds == [120.0, 0.0, 0.0]
    assert metrics.retries == []
    assert metrics.attempts_finished == ["success"]


@pytest.mark.asyncio
async def test_execute_stream_does_not_retry_after_partial_output() -> None:
    limiter = _LimiterStub(leases=[_LeaseStub(waited_seconds=0.2)])
    executor = RateLimitedRetryExecutor(
        limiter,
        retry_policy=RetryPolicy(max_attempts=3, initial_backoff_seconds=0.0),
    )

    async def operation(client: object, context: Any) -> AsyncIterator[str]:
        del client, context

        async def _gen() -> AsyncIterator[str]:
            yield "partial"
            raise ConnectionError("socket reset")

        return _gen()

    stream = await executor.execute_stream(object(), operation, request=_request())
    iterator = stream.__aiter__()
    first_chunk = await iterator.__anext__()

    assert first_chunk == "partial"
    with pytest.raises(StreamInterruptedError) as exc_info:
        await iterator.__anext__()
    assert "socket reset" not in str(exc_info.value)


@pytest.mark.asyncio
async def test_execute_stream_releases_lease_when_consumer_stops_early() -> None:
    lease = _LeaseStub(waited_seconds=0.2)
    metrics = _MetricsStub()
    limiter = _LimiterStub(leases=[lease])
    executor = RateLimitedRetryExecutor(
        limiter,
        retry_policy=RetryPolicy(max_attempts=1, initial_backoff_seconds=0.0),
        metrics=metrics,
    )

    async def operation(client: object, context: Any) -> AsyncIterator[str]:
        del client, context

        async def _gen() -> AsyncIterator[str]:
            yield "a"
            await asyncio.sleep(0)
            yield "b"

        return _gen()

    stream = await executor.execute_stream(object(), operation, request=_request())

    iterator = stream.__aiter__()
    assert await iterator.__anext__() == "a"
    await stream.aclose()

    assert lease.completions
    assert lease.completions[0] is not None
    assert lease.completions[0].status == CompletionStatus.ERROR
    assert metrics.jobs_finished == ["cancelled"]


@pytest.mark.asyncio
async def test_execute_stream_surfaces_cleanup_failure_when_consumer_stops_early() -> None:
    lease = _CleanupReleaseLeaseStub(
        waited_seconds=0.2,
        cleanup_release_errors=[RuntimeError("cleanup failed on internal host")],
    )
    metrics = _MetricsStub()
    limiter = _LimiterStub(leases=[lease])
    executor = RateLimitedRetryExecutor(
        limiter,
        retry_policy=RetryPolicy(max_attempts=1, initial_backoff_seconds=0.0),
        metrics=metrics,
    )

    async def operation(client: object, context: Any) -> AsyncIterator[str]:
        del client, context

        async def _gen() -> AsyncIterator[str]:
            yield "a"
            await asyncio.sleep(0)
            yield "b"

        return _gen()

    stream = await executor.execute_stream(object(), operation, request=_request())

    iterator = stream.__aiter__()
    assert await iterator.__anext__() == "a"
    with pytest.raises(UserVisibleError) as exc_info:
        await stream.aclose()

    assert exc_info.value.code == "internal_finalization_failure"
    assert "internal host" not in str(exc_info.value)
    assert lease.cleanup_release_calls == 1
    assert metrics.jobs_finished == ["failed"]


@pytest.mark.asyncio
async def test_execute_stream_does_not_retry_when_finalize_fails_after_success() -> None:
    limiter = _LimiterStub(
        leases=[
            _LeaseStub(
                waited_seconds=0.2,
                complete_errors=[ConnectionError("cleanup socket reset with internal host")],
            )
        ]
    )
    metrics = _MetricsStub()
    executor = RateLimitedRetryExecutor(
        limiter,
        retry_policy=RetryPolicy(max_attempts=3, initial_backoff_seconds=0.0),
        metrics=metrics,
    )
    calls = 0

    async def operation(client: object, context: Any) -> AsyncIterator[str]:
        del client, context
        nonlocal calls
        calls += 1

        async def _gen() -> AsyncIterator[str]:
            yield "a"
            yield "b"

        return _gen()

    stream = await executor.execute_stream(object(), operation, request=_request())
    iterator = stream.__aiter__()

    assert await iterator.__anext__() == "a"
    assert await iterator.__anext__() == "b"
    with pytest.raises(UserVisibleError) as exc_info:
        await iterator.__anext__()

    assert calls == 1
    assert limiter.acquire_calls == 1
    assert metrics.retries == []
    assert exc_info.value.retryable is False
    assert exc_info.value.code == "internal_finalization_failure"
    assert "internal host" not in str(exc_info.value)


@pytest.mark.asyncio
async def test_execute_stream_background_consumption_finishes_job_once() -> None:
    limiter = _LimiterStub(leases=[_LeaseStub(waited_seconds=0.2)])
    metrics = _MetricsStub()
    executor = RateLimitedRetryExecutor(
        limiter,
        retry_policy=RetryPolicy(max_attempts=2, initial_backoff_seconds=0.0),
        metrics=metrics,
    )

    async def operation(client: object, context: Any) -> AsyncIterator[str]:
        del client, context

        async def _gen() -> AsyncIterator[str]:
            yield "a"
            await asyncio.sleep(0)
            yield "b"

        return _gen()

    stream = await executor.execute_stream(object(), operation, request=_request())

    assert metrics.jobs_started == []
    assert metrics.jobs_finished == []

    async def _consume() -> list[str]:
        return [chunk async for chunk in stream]

    task = asyncio.create_task(_consume())
    assert await task == ["a", "b"]
    assert metrics.jobs_started == [("openai", "gpt-5-nano", "chat_completion")]
    assert metrics.jobs_finished == ["success"]


@pytest.mark.asyncio
async def test_execute_stream_background_consumption_failure_finishes_job_once() -> None:
    limiter = _LimiterStub(leases=[_LeaseStub(waited_seconds=0.2)])
    metrics = _MetricsStub()
    executor = RateLimitedRetryExecutor(
        limiter,
        retry_policy=RetryPolicy(max_attempts=1, initial_backoff_seconds=0.0),
        metrics=metrics,
    )

    async def operation(client: object, context: Any) -> AsyncIterator[str]:
        del client, context

        async def _gen() -> AsyncIterator[str]:
            yield "partial"
            raise ConnectionError("socket reset")

        return _gen()

    stream = await executor.execute_stream(object(), operation, request=_request())

    assert metrics.jobs_started == []
    assert metrics.jobs_finished == []

    async def _consume() -> list[str]:
        chunks: list[str] = []
        async for chunk in stream:
            chunks.append(chunk)
        return chunks

    task = asyncio.create_task(_consume())
    with pytest.raises(StreamInterruptedError):
        await task
    assert metrics.jobs_started == [("openai", "gpt-5-nano", "chat_completion")]
    assert metrics.jobs_finished == ["failed"]


@pytest.mark.asyncio
async def test_execute_stream_never_started_does_not_emit_job_metrics() -> None:
    limiter = _LimiterStub(leases=[_LeaseStub(waited_seconds=0.2)])
    metrics = _MetricsStub()
    executor = RateLimitedRetryExecutor(
        limiter,
        retry_policy=RetryPolicy(max_attempts=1, initial_backoff_seconds=0.0),
        metrics=metrics,
    )

    async def operation(client: object, context: Any) -> AsyncIterator[str]:
        del client, context

        async def _gen() -> AsyncIterator[str]:
            yield "a"

        return _gen()

    stream = await executor.execute_stream(object(), operation, request=_request())
    await stream.aclose()

    assert metrics.jobs_started == []
    assert metrics.jobs_finished == []


def test_loki_json_formatter_serializes_extra_fields() -> None:
    formatter = LokiJsonFormatter()
    record = logging.LogRecord(
        name="essential_rate_limiter.retry",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="attempt_finished",
        args=(),
        exc_info=None,
    )
    record.event = "attempt_finished"
    record.job_id = "job-1"
    payload = formatter.format(record)

    assert '"event": "attempt_finished"' in payload
    assert '"job_id": "job-1"' in payload
