# ruff: noqa: E402
from __future__ import annotations

import asyncio
import math
import os
from typing import Any

from _example_utils import (
    conservative_total_token_estimate,
    ensure_src_on_path,
    estimate_openai_prompt_tokens,
    load_dotenv_if_present,
    strip_provider_prefix,
)

ensure_src_on_path()

from openai import AsyncOpenAI

from model_rate_semaphore import RateSemaphore, RetryPolicy

load_dotenv_if_present()

MODEL_ENV = os.getenv("OPENAI_MODEL") or os.getenv("OPENAI_DEFAULT_MODEL") or "gpt-5-mini"
MODEL = strip_provider_prefix(MODEL_ENV)
MODEL_FAMILY = os.getenv("OPENAI_MODEL_FAMILY", MODEL)
PROMPT = os.getenv("OPENAI_PROMPT", "Write a short haiku about steady traffic.")
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "800"))
RPM = float(os.getenv("OPENAI_RPM", "500"))
TPM = float(os.getenv("OPENAI_TPM", "200000"))
UTILIZATION_FRACTION = float(os.getenv("OPENAI_UTILIZATION_FRACTION", "0.9"))
REQUEST_OVERHEAD_TOKENS = max(0, int(os.getenv("OPENAI_REQUEST_OVERHEAD_TOKENS", "128")))
PROMPT_ESTIMATE_MULTIPLIER = max(
    1.0,
    float(os.getenv("OPENAI_PROMPT_ESTIMATE_MULTIPLIER", "1.15")),
)
MAX_CONCURRENCY_FRACTION = max(
    0.0,
    float(os.getenv("OPENAI_MAX_CONCURRENCY_FRACTION", "0.1")),
)
RETRY_POLICY = RetryPolicy(
    max_attempts=5,
    initial_delay_seconds=1.0,
    max_delay_seconds=32.0,
    exp_base=2.0,
)


def _model_limits() -> dict[str, float | int]:
    limits: dict[str, float | int] = {
        "RPM": RPM,
        "TPM": TPM,
        "utilization_fraction": UTILIZATION_FRACTION,
    }
    if MAX_CONCURRENCY_FRACTION > 0.0:
        limits["max_concurrency"] = max(1, math.ceil(RPM * MAX_CONCURRENCY_FRACTION))
    return limits


def _estimate_total_tokens(prompt: str) -> int:
    prompt_tokens = estimate_openai_prompt_tokens(prompt, model=MODEL)
    return conservative_total_token_estimate(
        prompt_tokens=prompt_tokens,
        max_output_tokens=MAX_OUTPUT_TOKENS,
        fixed_overhead_tokens=REQUEST_OVERHEAD_TOKENS,
        prompt_token_multiplier=PROMPT_ESTIMATE_MULTIPLIER,
    )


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


async def call_openai(
    prompt: str,
    *,
    client: AsyncOpenAI,
    limiter: RateSemaphore,
    job_id: str,
) -> str:
    estimated_tokens = _estimate_total_tokens(prompt)
    execution = await limiter.run(
        model_family=MODEL_FAMILY,
        model_limits=_model_limits(),
        estimated_tokens=estimated_tokens,
        job_id=job_id,
        retry_policy=RETRY_POLICY,
        operation=lambda: client.responses.create(
            model=MODEL,
            input=prompt,
            max_output_tokens=MAX_OUTPUT_TOKENS,
        ),
        get_actual_tokens=lambda response: _extract_total_tokens(response, estimated_tokens),
    )
    return getattr(execution.value, "output_text", "") or ""


async def main() -> None:
    redis_url = os.getenv("REDIS_URL")
    if not redis_url:
        raise RuntimeError("REDIS_URL must be set for this production example")

    limiter = RateSemaphore.redis_from_url(
        redis_url,
        namespace=os.getenv("RATE_LIMITER_NAMESPACE", "openai-production"),
    )
    client = AsyncOpenAI(max_retries=0)

    try:
        output_text = await call_openai(
            PROMPT,
            client=client,
            limiter=limiter,
            job_id="openai-production-example",
        )
        print(output_text)
    finally:
        await limiter.aclose()


if __name__ == "__main__":
    asyncio.run(main())