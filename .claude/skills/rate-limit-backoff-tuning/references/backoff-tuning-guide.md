# Backoff Tuning Guide

## Main surfaces

- `RateLimitBackoffSettings`
- `RedisLimiterSettings.rate_limit_backoff`
- `RetryPolicy.rate_limit_local_delay_seconds`

## Repo anchors

- Backoff settings type: `src/essential_rate_limiter/config.py`
- Retry wrapper rate-limit notes: `README.md`
- Retry behavior tests: `tests/test_retry_executor.py`

## Main knobs

- `enabled`
- `base_seconds`
- `max_seconds`
- `multiplier`
- `decay_step_seconds`
- `min_increase_interval_seconds`

## Rule of thumb

Use Redis backoff for shared provider pressure. Use local retry delay only as a caller-local complement.
