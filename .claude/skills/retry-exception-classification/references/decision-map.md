# Retry Decision Map

## Main categories

- transient transport: retryable, temporary unavailable
- transient server error: retryable, temporary failure
- provider rate limit: retryable, rate limited
- permanent quota exhaustion: non-retryable, quota exhausted (`insufficient_quota` / `billing_hard_limit_reached` are checked before 429 handling, so a 429 carrying `insufficient_quota` is not treated as transient)
- caller error: non-retryable, request invalid
- internal limiter pressure: retryable (`model_busy`, `start_timeout`) and requeued at the front
- other internal limiter errors: non-retryable user-visible service issue
- unknown/unclassified: non-retryable, request failed

## Repo anchors

- Classification logic: `src/essential_rate_limiter/retry.py`
- Sanitized retry errors: `src/essential_rate_limiter/retry_errors.py`
- Retry behavior tests: `tests/test_retry_executor.py`

## Notes

- Classification affects queue order, retry budget, and user-facing codes.
- By default `rate_limited` sets `retry_to_front=False`; the wrapper overrides it from `RetryPolicy.rate_limit_retry_to_front`, while `model_busy` and `start_timeout` default to front-of-queue.
- Preserve sanitized messaging; do not leak provider internals to end users.
- Keep permanent quota errors distinct from transient 429 pressure.
