# ruff: noqa: E402
from __future__ import annotations

import asyncio
import math
import os
from typing import Any

from _example_utils import (
    conservative_total_token_estimate,
    ensure_src_on_path,
    estimate_gemini_prompt_tokens,
    load_dotenv_if_present,
)

ensure_src_on_path()

from google.genai import Client, types

from model_rate_semaphore import RateSemaphore, RetryPolicy

load_dotenv_if_present()

MODEL = os.getenv("GEMINI_MODEL") or os.getenv("GOOGLE_DEFAULT_MODEL") or "gemini-2.5-flash"
MODEL_FAMILY = os.getenv("GEMINI_MODEL_FAMILY", f"google:{MODEL}")
PROMPT = os.getenv("GEMINI_PROMPT", "Write a short haiku about steady traffic.")
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "800"))
RPM = float(os.getenv("GOOGLE_RPM", os.getenv("GEMINI_RPM", "500")))
TPM = float(os.getenv("GOOGLE_TPM", os.getenv("GEMINI_TPM", "200000")))
RPD_TEXT = os.getenv("GOOGLE_RPD", os.getenv("GEMINI_RPD", "")).strip()
RPD = None if not RPD_TEXT else int(RPD_TEXT)
UTILIZATION_FRACTION = float(os.getenv("GEMINI_UTILIZATION_FRACTION", "0.9"))
REQUEST_OVERHEAD_TOKENS = max(0, int(os.getenv("GEMINI_REQUEST_OVERHEAD_TOKENS", "256")))
PROMPT_ESTIMATE_MULTIPLIER = max(
    1.0,
    float(os.getenv("GEMINI_PROMPT_ESTIMATE_MULTIPLIER", "1.25")),
)
MAX_CONCURRENCY_FRACTION = max(
    0.0,
    float(os.getenv("GEMINI_MAX_CONCURRENCY_FRACTION", "0.1")),
)
USE_VERTEXAI = os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "").lower() in {"1", "true", "yes"}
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
    if RPD is not None:
        limits["RPD"] = RPD
    if MAX_CONCURRENCY_FRACTION > 0.0:
        limits["max_concurrency"] = max(1, math.ceil(RPM * MAX_CONCURRENCY_FRACTION))
    return limits


def _estimate_total_tokens(prompt: str) -> int:
    prompt_tokens = estimate_gemini_prompt_tokens(prompt)
    return conservative_total_token_estimate(
        prompt_tokens=prompt_tokens,
        max_output_tokens=MAX_OUTPUT_TOKENS,
        fixed_overhead_tokens=REQUEST_OVERHEAD_TOKENS,
        prompt_token_multiplier=PROMPT_ESTIMATE_MULTIPLIER,
    )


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


async def call_gemini(
    prompt: str,
    *,
    client: Client,
    limiter: RateSemaphore,
    job_id: str,
) -> str:
    estimated_tokens = _estimate_total_tokens(prompt)
    execution = await limiter.run(
        model_family=MODEL_FAMILY,
        model_limits=_model_limits(),
        estimated_tokens=estimated_tokens,
        model_name=MODEL,
        job_id=job_id,
        retry_policy=RETRY_POLICY,
        operation=lambda: client.aio.models.generate_content(
            model=MODEL,
            contents=prompt,
            config={"max_output_tokens": MAX_OUTPUT_TOKENS},
        ),
        get_actual_tokens=lambda response: _extract_total_tokens(response, estimated_tokens),
    )
    return getattr(execution.value, "text", "") or ""


async def main() -> None:
    redis_url = os.getenv("REDIS_URL")
    if not redis_url:
        raise RuntimeError("REDIS_URL must be set for this production example")

    limiter = RateSemaphore.redis_from_url(
        redis_url,
        namespace=os.getenv("RATE_LIMITER_NAMESPACE", "gemini-production"),
    )
    client = Client(
        vertexai=USE_VERTEXAI,
        http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(
                attempts=1,
            )
        ),
    )

    try:
        output_text = await call_gemini(
            PROMPT,
            client=client,
            limiter=limiter,
            job_id="gemini-production-example",
        )
        print(output_text)
    finally:
        await limiter.aclose()


if __name__ == "__main__":
    asyncio.run(main())