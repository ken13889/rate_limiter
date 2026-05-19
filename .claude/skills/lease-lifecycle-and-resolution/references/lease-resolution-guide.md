# Lease Resolution Guide

## Main surfaces

- `job_id` on limiter and retry requests
- `release()`
- `complete()`
- lease heartbeat and cleanup helpers

## Repo anchors

- Public notes on job resolution: `README.md`
- Public error types: `src/essential_rate_limiter/errors.py`
- Lifecycle and heartbeat tests: `tests/test_limiter_runtime.py`

## Important outcomes

- `release()` and `complete()` return `False` for genuinely missing jobs
- heartbeat returns `False` for genuinely missing jobs
- ambiguous or unsafe model resolution raises `JobResolutionError`
- duplicate active job IDs can raise `DuplicateJobError`
