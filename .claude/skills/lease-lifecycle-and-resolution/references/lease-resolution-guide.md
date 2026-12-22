# Lease Resolution Guide

## Main surfaces

- `job_id` on limiter and retry requests
- `release()`
- `complete()`
- lease cleanup helpers and backend heartbeat (running leases are heartbeated automatically)

## Repo anchors

- Public notes on job resolution: `README.md`
- Public error types: `src/essential_rate_limiter/errors.py`
- Lifecycle and heartbeat tests: `tests/test_limiter_runtime.py`

## Important outcomes

- `release()` and `complete()` return `False` for genuinely missing jobs
- `RedisBackend.heartbeat()` returns `False` for genuinely missing jobs; `DistributedRateLimiter` does not expose `heartbeat` directly, and running leases are heartbeated automatically by the lease object
- ambiguous or unsafe model resolution raises `JobResolutionError`; when `model=` is supplied and the job exists under exactly one other model, release and complete resolve to that model and can return `True`
- duplicate active job IDs can raise `DuplicateJobError`; re-acquiring the same queued job with matching parameters reuses the queued job
