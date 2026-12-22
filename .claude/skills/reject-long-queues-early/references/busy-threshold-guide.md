# Busy Threshold Guide

## Main surfaces

- `busy_threshold_seconds` on `acquire`, `slot`, `run`, `estimate`, and `stats`
- `RateLimitedRequest.busy_threshold_seconds`
- `RateLimitedRequest.acquire_timeout_seconds`

## Repo anchors

- Busy-threshold examples: `README.md`
- Request validation: `src/essential_rate_limiter/retry.py`
- Admission helpers: `src/essential_rate_limiter/limiter.py`

## Important distinction

- `busy_threshold_seconds`: causes `ModelBusyError` when estimated queue ETA is too high. Only `acquire()`, `slot()`, and `run()` raise; `estimate()` returns the estimate and `stats()` only validates the parameter. When omitted it inherits `RedisLimiterSettings.busy_threshold_seconds` (1800s default); `0` disables busy rejection (but `RateLimitedRequest.busy_threshold_seconds` requires a finite value greater than zero).
- `timeout` or `acquire_timeout_seconds`: bound local waiting
- `RetryPolicy.max_elapsed_seconds`: bound total retry time

## Retry wrapper interaction

- `ModelBusyError` deferrals do not consume the retry attempt budget when `busy_threshold_seconds` is set.
- Queue-managed retries with `retry_to_front` pass `busy_threshold_seconds=0.0` on the retried attempt.

## Rule

Do not use a larger busy threshold to silently widen caller retry or timeout budgets.
