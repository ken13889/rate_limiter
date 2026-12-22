# Cleanup Guide

## Main surfaces

- `await limiter.aclose()`
- `async with DistributedRateLimiter.redis_from_url(...)`
- `cleanup_model()`

## Repo anchors

- Limiter ownership example: `README.md`
- Limiter cleanup behavior: `src/essential_rate_limiter/limiter.py`
- Runtime cleanup tests: `tests/test_limiter_runtime.py`

## Notes

- `cleanup_model()` requires `limits=` and returns the post-cleanup snapshot from the same cleanup pass. That snapshot populates only base fields; adaptive and rate-limit-backoff fields are `None`.
- Cleanup also removes tenant-tag hashes when queue state is gone.
- Error-path cleanup may continue in the background so user-facing error propagation stays prompt.
- `CleanupFailureError` usually means cleanup work could not be finished safely.
