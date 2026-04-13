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
    estimate_gemini_prompt_tokens,
    load_dotenv_if_present,
)

ensure_src_on_path()

from google.genai import Client, types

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
LOGGER = logging.getLogger("gemini_parallel_shaped")

MODEL = os.getenv("GEMINI_MODEL") or os.getenv("GOOGLE_DEFAULT_MODEL") or "gemini-2.5-flash"
MODEL_FAMILY = os.getenv("GEMINI_MODEL_FAMILY", f"google:{MODEL}")
PROMPT = os.getenv("GEMINI_PROMPT", "Write a long poem")
TOTAL_REQUESTS = clamp_total_requests(int(os.getenv("TOTAL_REQUESTS", "30")))
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "4000"))
RPM = float(os.getenv("GOOGLE_RPM", os.getenv("GEMINI_RPM", "500")))
TPM = float(os.getenv("GOOGLE_TPM", os.getenv("GEMINI_TPM", "200000")))
RPD_TEXT = os.getenv("GOOGLE_RPD", os.getenv("GEMINI_RPD", "")).strip()
RPD = None if not RPD_TEXT else int(RPD_TEXT)
MAX_CONCURRENCY_FRACTION = max(
    0.0,
    float(os.getenv("GEMINI_MAX_CONCURRENCY_FRACTION", "0.1")),
)
UTILIZATION_FRACTION = float(os.getenv("GEMINI_UTILIZATION_FRACTION", "0.9"))
REQUEST_OVERHEAD_TOKENS = max(0, int(os.getenv("GEMINI_REQUEST_OVERHEAD_TOKENS", "256")))
PROMPT_ESTIMATE_MULTIPLIER = max(
    1.0,
    float(os.getenv("GEMINI_PROMPT_ESTIMATE_MULTIPLIER", "1.25")),
)
USE_VERTEXAI = os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "").lower() in {"1", "true", "yes"}
ESTIMATED_PROMPT_TOKENS = estimate_gemini_prompt_tokens(PROMPT)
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
    usage_metadata = getattr(response, "usage_metadata", None)
    if usage_metadata is None:
        return fallback

    total_token_count = getattr(usage_metadata, "total_token_count", None)
    if isinstance(total_token_count, int):
        return total_token_count

    prompt_token_count = getattr(usage_metadata, "prompt_token_count", None)
    candidates_token_count = getattr(usage_metadata, "candidates_token_count", None)
    if isinstance(prompt_token_count, int) and isinstance(candidates_token_count, int):
        return prompt_token_count + candidates_token_count
    return fallback


def _looks_rate_limited(exc: Exception) -> bool:
    return _library_is_rate_limited_error(exc)


def _extract_retry_after_seconds(exc: Exception) -> float | None:
    return _library_extract_retry_after_seconds(exc)


async def run_one(index: int, client: Client, limiter: RateSemaphore) -> RunResult:
    estimated_tokens = ESTIMATED_TOTAL_TOKENS
    model_limits: dict[str, float | int] = {
        "RPM": RPM,
        "TPM": TPM,
        "utilization_fraction": UTILIZATION_FRACTION,
    }
    if RPD is not None:
        model_limits["RPD"] = RPD
    if MAX_CONCURRENCY_FRACTION > 0.0:
        model_limits["max_concurrency"] = max(1, math.ceil(RPM * MAX_CONCURRENCY_FRACTION))
    job_id = f"gemini-example-{index}"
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
            model_name=MODEL,
            job_id=job_id,
            retry_policy=RETRY_POLICY,
            operation=lambda: client.aio.models.generate_content(
                model=MODEL,
                contents=PROMPT,
                config={"max_output_tokens": MAX_OUTPUT_TOKENS},
            ),
            get_actual_tokens=lambda response: _extract_total_tokens(response, estimated_tokens),
        )
        runtime_seconds = time.perf_counter() - started_at
        actual_tokens = execution.status.actual_tokens
        if actual_tokens is None:
            actual_tokens = estimated_tokens
        LOGGER.info(
            (
                "completed request index=%s job_id=%s state=%s waited=%.3fs runtime=%.3fs "
                "attempts=%s backoff=%.3fs actual_tokens=%s"
            ),
            index,
            execution.job_id,
            execution.status.state,
            execution.waited_seconds,
            runtime_seconds,
            execution.attempts,
            execution.backoff_seconds,
            actual_tokens,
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
    limiter = RateSemaphore.memory()
    if os.getenv("REDIS_URL"):
        limiter = RateSemaphore.redis_from_url(os.environ["REDIS_URL"])

    client = Client(
        vertexai=USE_VERTEXAI,
        http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(
                attempts=1,
            )
        ),
    )
    started_at = time.perf_counter()
    LOGGER.info(
        (
            "starting Gemini example backend=%s model=%s model_family=%s total_requests=%s "
            "vertexai=%s estimated_prompt_tokens=%s estimated_tokens=%s utilization_fraction=%.3f"
        ),
        "redis" if os.getenv("REDIS_URL") else "memory",
        MODEL,
        MODEL_FAMILY,
        TOTAL_REQUESTS,
        USE_VERTEXAI,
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
        await client.aio.aclose()

    elapsed_seconds = time.perf_counter() - started_at
    completed = sum(1 for result in results if result.state == "completed")
    failed = sum(1 for result in results if result.state == "failed")
    LOGGER.info(
        (
            "gemini example summary elapsed=%.3fs completed=%s failed=%s avg_wait=%.3fs "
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
