# Backoff Tuning Guide

## Main surfaces

- `RateLimitBackoffSettings`
- `RedisLimiterSettings.rate_limit_backoff`
- `RetryPolicy.rate_limit_local_delay_seconds` (currently inert for executor rate-limit retries; `429` and `model_busy` retries use zero local delay)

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

## Current behavior

- `429` (`rate_limited`) and `model_busy` retries are queue-managed: the executor applies zero local retry delay and relies on the shared Redis cooldown and limiter queue.
- Repeated `429` completions inside an active `rate_limit_backoff_until_ms` window do not increase the level or penalty; they only guard or extend the deadline.
- Provider `retry_after` hints act as a floor on the shared penalty and deadline. Even with `enabled=False`, a provider hint still extends `request_next_free_ms`.

## Rule of thumb

Use Redis backoff as the pacing mechanism for shared provider pressure. Local exponential backoff applies to other retryable failures.
