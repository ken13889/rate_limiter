# ruff: noqa: E402
from __future__ import annotations

import asyncio

from _example_utils import ensure_src_on_path

ensure_src_on_path()

from model_rate_semaphore import RateSemaphore


async def worker(index: int, limiter: RateSemaphore) -> None:
    job_id = f"demo-job-{index}"
    limits = {
        "RPM": 6,
        "TPM": 12_000,
        "utilization_fraction": 0.9,
        "adaptive_limit_range_fraction": 0.2,
    }
    permit = await limiter.wait(
        model_family="demo-family",
        model_limits=limits,
        estimated_tokens=2_000,
        job_id=job_id,
    )
    status = await limiter.get_job_status(permit.job_id)
    print(
        "worker="
        f"{index} job_id={permit.job_id} state={status.state} "
        f"waited={permit.waited_seconds:.3f}s"
    )

    await asyncio.sleep(0.2 + (index * 0.05))
    actual_tokens = 1_700 + (index * 75)
    release_status = await limiter.release(permit.job_id, actual_tokens=actual_tokens)
    print(
        "released"
        f" worker={index} actual_tokens={actual_tokens}"
        f" running={release_status.running_jobs_in_family}"
        f" adaptive_multiplier={release_status.adaptive_multiplier:.2f}"
    )


async def main() -> None:
    limiter = RateSemaphore.memory()
    await asyncio.gather(*(worker(i, limiter) for i in range(8)))


if __name__ == "__main__":
    asyncio.run(main())
