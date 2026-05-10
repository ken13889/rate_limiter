from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import pytest

from essential_rate_limiter import CompletionFeedback, CompletionStatus, ModelLimits
from essential_rate_limiter.errors import ModelBusyError
from essential_rate_limiter_retry import (
    AttemptContext,
    LokiJsonFormatter,
    NoOpRetryMetrics,
    RateLimitedRequest,
    RateLimitedRetryExecutor,
    RetryDecision,
    RetryExhaustedError,
    RetryPolicy,
    StreamInterruptedError,
    UserVisibleError,
    default_exception_feedback,
    default_result_feedback,
)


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
class _LimiterStub:
    leases: list[_LeaseStub]
    acquire_calls: int = 0
    acquire_errors: list[BaseException] = field(default_factory=list)
    job_ids: list[str] = field(default_factory=list)
    retry_to_front_flags: list[bool] = field(default_factory=list)
    timeouts: list[float | None] = field(default_factory=list)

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
        del model, limits, estimated_tokens, priority, busy_threshold_seconds
        self.acquire_calls += 1
        self.retry_to_front_flags.append(retry_to_front)
        self.timeouts.append(timeout)
        if self.acquire_errors:
            raise self.acquire_errors.pop(0)
        if job_id is not None:
            self.job_ids.append(job_id)
        return self.leases.pop(0)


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
    assert feedback.rate_limit_retry_after_seconds == pytest.approx(8.0)


def test_default_exception_feedback_extracts_retry_after_from_gemini_body() -> None:
    message = (
        "Quota exceeded for model gemini-2.5-flash-lite. "
        "Please retry in 37.417030519s."
    )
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
    assert feedback.rate_limit_retry_after_seconds == pytest.approx(37.417030519)


def test_default_result_feedback_extracts_openai_success_wait_hint() -> None:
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
    assert feedback.rate_limit_retry_after_seconds == pytest.approx(0.012)


@pytest.mark.asyncio
async def test_execute_retries_transient_provider_error_then_succeeds() -> None:
    limiter = _LimiterStub(leases=[_LeaseStub(waited_seconds=1.0), _LeaseStub(waited_seconds=0.5)])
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
async def test_execute_attaches_openai_success_wait_hint_to_feedback() -> None:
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
    assert lease.completions[0].rate_limit_retry_after_seconds == pytest.approx(0.012)


@pytest.mark.asyncio
async def test_execute_promotes_acquire_timeout_to_busy_threshold() -> None:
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
    assert limiter.timeouts == [120.0]


@pytest.mark.asyncio
async def test_execute_promotes_retry_budget_to_busy_threshold() -> None:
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

    result = await executor.execute(object(), operation, request=request)

    assert result == "ok"
    assert calls == 2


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

    assert metrics.jobs_started == [("openai", "gpt-5-nano", "chat_completion")]
    assert metrics.jobs_finished == []

    async def _consume() -> list[str]:
        return [chunk async for chunk in stream]

    task = asyncio.create_task(_consume())
    assert await task == ["a", "b"]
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

    assert metrics.jobs_started == [("openai", "gpt-5-nano", "chat_completion")]
    assert metrics.jobs_finished == []

    async def _consume() -> list[str]:
        chunks: list[str] = []
        async for chunk in stream:
            chunks.append(chunk)
        return chunks

    task = asyncio.create_task(_consume())
    with pytest.raises(StreamInterruptedError):
        await task
    assert metrics.jobs_finished == ["failed"]


def test_loki_json_formatter_serializes_extra_fields() -> None:
    formatter = LokiJsonFormatter()
    record = logging.LogRecord(
        name="essential_rate_limiter_retry",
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
