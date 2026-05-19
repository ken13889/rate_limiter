# Busy Threshold Guide

## Main surfaces

- `busy_threshold_seconds` on limiter calls
- `RateLimitedRequest.busy_threshold_seconds`
- `RateLimitedRequest.acquire_timeout_seconds`

## Repo anchors

- Busy-threshold examples: `README.md`
- Request validation: `src/essential_rate_limiter/retry.py`
- Admission helpers: `src/essential_rate_limiter/limiter.py`

## Important distinction

- `busy_threshold_seconds`: reject when ETA is too high
- `timeout` or `acquire_timeout_seconds`: bound local waiting
- `RetryPolicy.max_elapsed_seconds`: bound total retry time

## Rule

Do not use a larger busy threshold to silently widen caller retry or timeout budgets.
