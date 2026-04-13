# ruff: noqa: E402
from __future__ import annotations

import asyncio
import logging
import math
import os
import time
from dataclasses import dataclass
from typing import Any

from _example_utils import (
    clamp_total_requests,
    conservative_total_token_estimate,
    ensure_src_on_path,
    estimate_openai_prompt_tokens,
    load_dotenv_if_present,
    strip_provider_prefix,
)

ensure_src_on_path()

from openai import AsyncOpenAI

from model_rate_semaphore import (
    RateSemaphore,
    RetryPolicy,
)
from model_rate_semaphore import (
    extract_retry_after_seconds as _library_extract_retry_after_seconds,
)
from model_rate_semaphore import (
    is_rate_limited_error as _library_is_rate_limited_error,
)

load_dotenv_if_present()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
LOGGER = logging.getLogger("openai_parallel_shaped")

MODEL_ENV = os.getenv("OPENAI_MODEL") or os.getenv("OPENAI_DEFAULT_MODEL") or "gpt-5-nano"
MODEL = strip_provider_prefix(MODEL_ENV)
MODEL_FAMILY = os.getenv("OPENAI_MODEL_FAMILY", MODEL)
PROMPT = os.getenv("OPENAI_PROMPT", "Write a long poem")
TOTAL_REQUESTS = clamp_total_requests(int(os.getenv("TOTAL_REQUESTS", "30")))
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "4000"))
RPM = float(os.getenv("OPENAI_RPM", "500"))
TPM = float(os.getenv("OPENAI_TPM", "200000"))
MAX_CONCURRENCY_FRACTION = max(
    0.0,
    float(os.getenv("OPENAI_MAX_CONCURRENCY_FRACTION", "0.1")),
)
UTILIZATION_FRACTION = float(os.getenv("OPENAI_UTILIZATION_FRACTION", "0.9"))
REQUEST_OVERHEAD_TOKENS = max(0, int(os.getenv("OPENAI_REQUEST_OVERHEAD_TOKENS", "128")))
PROMPT_ESTIMATE_MULTIPLIER = max(
    1.0,
    float(os.getenv("OPENAI_PROMPT_ESTIMATE_MULTIPLIER", "1.15")),
)
REDIS_URL = os.getenv("REDIS_URL")
ESTIMATED_PROMPT_TOKENS = estimate_openai_prompt_tokens(PROMPT, model=MODEL)
ESTIMATED_TOTAL_TOKENS = conservative_total_token_estimate(
    prompt_tokens=ESTIMATED_PROMPT_TOKENS,
    max_output_tokens=MAX_OUTPUT_TOKENS,
    fixed_overhead_tokens=REQUEST_OVERHEAD_TOKENS,
    prompt_token_multiplier=PROMPT_ESTIMATE_MULTIPLIER,
)

RETRY_POLICY = RetryPolicy(
    max_attempts=5,
    initial_delay_seconds=1.0,
    max_delay_seconds=32.0,
    exp_base=2.0,
)


@dataclass(slots=True)
class RunResult:
    index: int
    waited_seconds: float
    runtime_seconds: float
    actual_tokens: int
    state: str


def _extract_total_tokens(response: Any, fallback: int) -> int:
    usage = getattr(response, "usage", None)
    if usage is None:
        return fallback

    total_tokens = getattr(usage, "total_tokens", None)
    if isinstance(total_tokens, int):
        return total_tokens

    input_tokens = getattr(usage, "input_tokens", None)
    output_tokens = getattr(usage, "output_tokens", None)
    if isinstance(input_tokens, int) and isinstance(output_tokens, int):
        return input_tokens + output_tokens
    return fallback


def _looks_rate_limited(exc: Exception) -> bool:
    return _library_is_rate_limited_error(exc)


def _extract_retry_after_seconds(exc: Exception) -> float | None:
    return _library_extract_retry_after_seconds(exc)


async def run_one(index: int, client: AsyncOpenAI, limiter: RateSemaphore) -> RunResult:
    estimated_tokens = ESTIMATED_TOTAL_TOKENS
    model_limits: dict[str, float | int] = {
        "RPM": RPM,
        "TPM": TPM,
        "utilization_fraction": UTILIZATION_FRACTION,
    }
    if MAX_CONCURRENCY_FRACTION > 0.0:
        model_limits["max_concurrency"] = max(1, math.ceil(RPM * MAX_CONCURRENCY_FRACTION))
    job_id = f"openai-example-{index}"
    LOGGER.info(
        (
            "submitting request index=%s job_id=%s model=%s estimated_prompt_tokens=%s "
            "estimated_tokens=%s utilization_fraction=%.3f"
        ),
        index,
        job_id,
        MODEL,
        ESTIMATED_PROMPT_TOKENS,
        estimated_tokens,
        UTILIZATION_FRACTION,
    )
    started_at = time.perf_counter()
    try:
        execution = await limiter.run(
            model_family=MODEL_FAMILY,
            model_limits=model_limits,
            estimated_tokens=estimated_tokens,
            job_id=job_id,
            retry_policy=RETRY_POLICY,
            operation=lambda: client.responses.create(
                model=MODEL,
                input=PROMPT,
                max_output_tokens=MAX_OUTPUT_TOKENS,
            ),
            get_actual_tokens=lambda response: _extract_total_tokens(response, estimated_tokens),
        )
        runtime_seconds = time.perf_counter() - started_at
        response = execution.value
        actual_tokens = execution.status.actual_tokens
        if actual_tokens is None:
            actual_tokens = estimated_tokens
        LOGGER.info(
            (
                "completed request index=%s job_id=%s state=%s waited=%.3fs runtime=%.3fs "
                "attempts=%s backoff=%.3fs actual_tokens=%s response_id=%s"
            ),
            index,
            execution.job_id,
            execution.status.state,
            execution.waited_seconds,
            runtime_seconds,
            execution.attempts,
            execution.backoff_seconds,
            actual_tokens,
            getattr(response, "id", "unknown"),
        )
        return RunResult(
            index=index,
            waited_seconds=execution.waited_seconds,
            runtime_seconds=runtime_seconds,
            actual_tokens=actual_tokens,
            state=str(execution.status.state),
        )
    except Exception as exc:
        runtime_seconds = time.perf_counter() - started_at
        retry_after_seconds = _extract_retry_after_seconds(exc)
        LOGGER.exception(
            (
                "request failed index=%s job_id=%s state=%s runtime=%.3fs "
                "retry_after_seconds=%s rate_limited=%s"
            ),
            index,
            job_id,
            "failed",
            runtime_seconds,
            retry_after_seconds,
            _looks_rate_limited(exc),
        )
        return RunResult(
            index=index,
            waited_seconds=0.0,
            runtime_seconds=runtime_seconds,
            actual_tokens=estimated_tokens,
            state="failed",
        )


async def main() -> None:
    limiter = RateSemaphore.redis_from_url(REDIS_URL) if REDIS_URL else RateSemaphore.memory()
    client = AsyncOpenAI(max_retries=0)
    started_at = time.perf_counter()
    LOGGER.info(
        (
            "starting OpenAI example backend=%s model=%s model_family=%s total_requests=%s "
            "estimated_prompt_tokens=%s estimated_tokens=%s utilization_fraction=%.3f"
        ),
        "redis" if REDIS_URL else "memory",
        MODEL,
        MODEL_FAMILY,
        TOTAL_REQUESTS,
        ESTIMATED_PROMPT_TOKENS,
        ESTIMATED_TOTAL_TOKENS,
        UTILIZATION_FRACTION,
    )
    try:
        results = await asyncio.gather(
            *(run_one(i, client, limiter) for i in range(1, TOTAL_REQUESTS + 1))
        )
        stats = await limiter.get_statistics()
    finally:
        await limiter.aclose()
        await client.close()

    elapsed_seconds = time.perf_counter() - started_at
    completed = sum(1 for result in results if result.state == "completed")
    failed = sum(1 for result in results if result.state == "failed")
    LOGGER.info(
        (
            "openai example summary elapsed=%.3fs completed=%s failed=%s avg_wait=%.3fs "
            "avg_runtime=%.3fs total_actual_tokens=%s"
        ),
        elapsed_seconds,
        completed,
        failed,
        stats.average_wait_seconds,
        stats.average_running_seconds,
        sum(result.actual_tokens for result in results),
    )
    for family in stats.families:
        LOGGER.info(
            (
                "family summary family=%s submitted=%s completed=%s failed=%s rate_limited=%s "
                "avg_wait=%.3fs avg_runtime=%.3fs"
            ),
            family.model_family,
            family.submitted_jobs,
            family.completed_jobs,
            family.failed_jobs,
            family.rate_limited_jobs,
            family.average_wait_seconds,
            family.average_running_seconds,
        )


if __name__ == "__main__":
    asyncio.run(main())
