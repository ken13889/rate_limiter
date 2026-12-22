# Retry Budget Guide

## Main surface

- `RetryPolicy`

## Repo anchors

- Retry policy type: `src/essential_rate_limiter/retry.py`
- Retry wrapper overview: `README.md`
- Retry executor tests: `tests/test_retry_executor.py`

## Main knobs

- `max_attempts`
- `max_elapsed_seconds`
- `initial_backoff_seconds`
- `max_backoff_seconds`
- `backoff_multiplier`
- `jitter_ratio`
- `rate_limit_retry_to_front`
- `rate_limit_retry_to_front_max_requeues`
- `rate_limit_local_delay_seconds` (currently inert in the executor path; queue-managed retries use zero local delay)
