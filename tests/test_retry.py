from __future__ import annotations

import pytest

import model_rate_semaphore.limiter as limiter_module
from model_rate_semaphore import JobState, RateSemaphore, RetryPolicy


class _FakeResponse:
    def __init__(self, *, status_code: int, headers: dict[str, str] | None = None) -> None:
        self.status_code = status_code
        self.headers = headers or {}


class _HttpError(Exception):
    def __init__(
        self,
        status_code: int,
        *,
        headers: dict[str, str] | None = None,
        message: str = "provider error",
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.headers = headers
        self.response = _FakeResponse(status_code=status_code, headers=headers)


@pytest.mark.asyncio
async def test_run_retries_transient_connection_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    limiter = RateSemaphore.memory()
    sleep_delays: list[float] = []

    async def fake_sleep(delay_seconds: float) -> None:
        sleep_delays.append(delay_seconds)

    monkeypatch.setattr(limiter_module, "_sleep_for_retry", fake_sleep)

    attempts = 0

    async def operation() -> dict[str, int]:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise ConnectionError("temporary disconnect")
        return {"total_tokens": 7}

    result = await limiter.run(
        model_family="gpt-5-mini",
        model_limits={"RPM": 1_000_000, "TPM": 200_000},
        estimated_tokens=10,
        job_id="retry-job",
        retry_policy=RetryPolicy(max_attempts=3, initial_delay_seconds=1.0),
        operation=operation,
        get_actual_tokens=lambda response: response["total_tokens"],
    )

    first_status = await limiter.get_job_status("retry-job")
    second_status = await limiter.get_job_status("retry-job:attempt:2")
    stats = await limiter.get_statistics()

    assert result.attempts == 3
    assert result.job_id == "retry-job:attempt:3"
    assert result.waited_seconds == pytest.approx(0.0, abs=0.05)
    assert result.backoff_seconds == pytest.approx(3.0)
    assert result.status.state is JobState.COMPLETED
    assert result.status.actual_tokens == 7
    assert first_status.state is JobState.FAILED
    assert second_status.state is JobState.FAILED
    assert sleep_delays == [1.0, 2.0]
    assert stats.submitted_jobs == 3
    assert stats.completed_jobs == 1
    assert stats.failed_jobs == 2


@pytest.mark.asyncio
async def test_run_does_not_retry_non_retryable_client_errors() -> None:
    limiter = RateSemaphore.memory()
    attempts = 0

    async def operation() -> None:
        nonlocal attempts
        attempts += 1
        raise _HttpError(400, message="bad request")

    with pytest.raises(_HttpError):
        await limiter.run(
            model_family="gpt-5-mini",
            model_limits={"RPM": 500, "TPM": 200_000},
            estimated_tokens=10,
            job_id="bad-request-job",
            retry_policy=RetryPolicy(max_attempts=5, initial_delay_seconds=1.0),
            operation=operation,
        )

    status = await limiter.get_job_status("bad-request-job")
    stats = await limiter.get_statistics()

    assert attempts == 1
    assert status.state is JobState.FAILED
    assert stats.submitted_jobs == 1
    assert stats.failed_jobs == 1
    assert stats.rate_limited_jobs == 0


@pytest.mark.asyncio
async def test_run_uses_retry_after_on_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    limiter = RateSemaphore.memory()
    sleep_delays: list[float] = []

    async def fake_sleep(delay_seconds: float) -> None:
        sleep_delays.append(delay_seconds)

    monkeypatch.setattr(limiter_module, "_sleep_for_retry", fake_sleep)

    attempts = 0

    async def operation() -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise _HttpError(429, headers={"retry-after": "12"}, message="quota hit")
        return "ok"

    result = await limiter.run(
        model_family="gpt-5-mini",
        model_limits={"RPM": 1_000_000, "TPM": 200_000},
        estimated_tokens=10,
        job_id="quota-job",
        retry_policy=RetryPolicy(max_attempts=2, initial_delay_seconds=1.0),
        operation=operation,
    )

    first_status = await limiter.get_job_status("quota-job")
    stats = await limiter.get_statistics()

    assert result.attempts == 2
    assert result.job_id == "quota-job:attempt:2"
    assert result.backoff_seconds == pytest.approx(12.0)
    assert first_status.state is JobState.FAILED
    assert sleep_delays == [12.0]
    assert stats.submitted_jobs == 2
    assert stats.completed_jobs == 1
    assert stats.failed_jobs == 1
    assert stats.rate_limited_jobs == 1