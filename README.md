# Essential Rate Limiter

`essential-rate-limiter` is a smaller replacement for the current limiter. It keeps only the parts needed to protect a vendor API:

- Redis is the only distributed coordination layer.
- Each model has one shared rate bucket.
- There are only two queue lanes per model: `priority` and `standard`.
- Priority always runs before standard for the same model.
- Finished jobs are deleted immediately from Redis.
- If the estimated start time is too far out, the call is rejected early with a busy error.
- Stale queued or running entries expire automatically so one escaped worker cannot wedge the model forever.

## What This Project Intentionally Does Not Do

- No retry engine.
- No observability stack.
- No adaptive throttling.
- No finished-job history in Redis.
- No cross-model family abstraction. The caller chooses the shared `model` key directly.
- No in-memory backend yet. A TODO stub is included so the backend boundary stays clean.

## Core Strategy

For each model, Redis stores:

- One scheduler state hash with three clocks:
  - request clock for `RPM`
  - token clock for `TPM`
  - day clock for `RPD`
- One priority queue.
- One standard queue.
- One queued-job lease set.
- One running-job lease set.

Admission is a pure scheduling problem:

1. Reap expired queued/running leases.
2. Put the caller in the chosen queue if not already queued.
3. Replay only the jobs that are ahead of it.
4. Compute the earliest start time from the three clocks.
5. If ETA is above the busy threshold, reject immediately.
6. If ETA is now, move the job to `running`.
7. On release, delete the running job immediately.

This means the Redis footprint stays small and self-healing:

- queued jobs are ephemeral
- running jobs are ephemeral
- finished jobs do not exist
- idle model keys expire by TTL

## Important Tradeoff

`RPD` is implemented as a smoothed 24-hour clock (`86400 / RPD`) instead of a midnight reset counter.

That is intentional:

- it keeps ETA calculation simple and deterministic
- it avoids another Redis data structure
- it stays on the safe side for vendor protection

If your vendor resets at a specific wall-clock time, this limiter may be slightly conservative, but it will not overshoot the daily envelope.

## Installation

Install name and import name are intentionally different:

- package: `essential-rate-limiter`
- import: `essential_rate_limiter`

From this folder:

```bash
cd essential_rate_limiter
python -m pip install .
```

Or from anywhere by path:

```bash
python -m pip install path/to/essential_rate_limiter
```

Then import it with underscores:

```python
from essential_rate_limiter import DistributedRateLimiter, ModelLimits
```

## Public API

```python
from essential_rate_limiter import DistributedRateLimiter, ModelBusyError, ModelLimits

limits = ModelLimits(rpm=600, tpm=120_000, rpd=10_000)

limiter = DistributedRateLimiter.redis_from_url(
    "redis://localhost:6379/15",
    namespace="vendor-api",
)

async with limiter.slot(
    model="gpt-5-mini",
    limits=limits,
    estimated_tokens=900,
    priority=True,
):
    await call_vendor()
```

## Busy Rejection

The default busy threshold is 30 minutes. If the computed ETA is longer than that, `acquire()` raises `ModelBusyError` immediately.

```python
try:
    await limiter.acquire(
        model="gpt-5-mini",
        limits=limits,
        estimated_tokens=900,
    )
except ModelBusyError as exc:
    print(exc.eta_seconds)
```

`estimate()` is a dry run. It computes queue position and ETA without consuming request, token, or day budget.

If you want a reusable monitoring tool for a Celery worker or async periodic task, import `poll_model_queue_stats()` from the library. It polls queue depth, running count, ETA, next-free clocks, and optional warning thresholds per model.

```python
from essential_rate_limiter import (
    DistributedRateLimiter,
    ModelLimits,
    ModelQueueMonitorRequest,
    poll_model_queue_stats,
)

requests = [
    ModelQueueMonitorRequest(
        model="gpt-5-mini",
        limits=ModelLimits(rpm=600, tpm=120_000),
        estimated_tokens=900,
        warning_queue_length=20,
        warning_eta_seconds=60.0,
    ),
    ModelQueueMonitorRequest(
        model="gpt-5-nano",
        limits=ModelLimits(rpm=1_200, tpm=300_000),
        estimated_tokens=300,
    ),
]

async for stats_by_model in poll_model_queue_stats(
    limiter,
    requests,
    interval_seconds=2.0,
):
    for model, stats in stats_by_model.items():
        print(model, stats.queue_length, stats.running_count, stats.eta_seconds)
        for warning in stats.warnings:
            print("warning:", warning.message)
```

## Self-Healing

This project avoids the usual dead-queue failure mode in two ways:

- queued callers must renew a short queue lease while they wait
- every acquire/release/cleanup operation reaps expired queue heads and stale running entries

There is also a manual cleanup method:

```python
await limiter.cleanup_model(model="gpt-5-mini", limits=limits)
```

If a running lease expires or is reaped before the caller releases it, `lease.release()` raises `LeaseLostError` so the caller can fail closed instead of silently assuming the reservation still existed.

When tuning `idle_ttl_seconds`, keep it greater than the limiter max poll interval, queued lease, heartbeat interval, and running lease so shared model state cannot expire before the active lease window does.

## Deployment Notes

This implementation is intended for a single Redis primary or a Sentinel-managed primary. Redis Cluster is not supported by the current key layout.

Run the limiter on a Redis instance with enough headroom for this namespace and a `maxmemory-policy` that does not evict coordination keys, such as `noeviction`.

If Redis loses the scheduler state hash while queued or running entries still exist, the limiter now fails closed by raising `CoordinationStateLostError` from `acquire()`, `estimate()`, and `snapshot()` instead of rebuilding the clocks from zero.

## Development

```bash
cd essential_rate_limiter
python -m pip install -e .[dev]
pytest
```
