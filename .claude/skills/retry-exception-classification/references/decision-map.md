# Retry Decision Map

## Main categories

- transient transport: retryable, temporary unavailable
- transient server error: retryable, temporary failure
- provider rate limit: retryable, rate limited
- permanent quota exhaustion: non-retryable, quota exhausted
- caller error: non-retryable, request invalid
- internal limiter error: generally non-retryable user-visible service issue

## Repo anchors

- Classification logic: `src/essential_rate_limiter/retry.py`
- Sanitized retry errors: `src/essential_rate_limiter/retry_errors.py`
- Retry behavior tests: `tests/test_retry_executor.py`

## Notes

- Classification affects queue order, retry budget, and user-facing codes.
- Preserve sanitized messaging; do not leak provider internals to end users.
- Keep permanent quota errors distinct from transient 429 pressure.
