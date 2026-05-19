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

- `cleanup_model()` returns the post-cleanup snapshot from the same cleanup pass.
- Error-path cleanup may continue in the background so user-facing error propagation stays prompt.
- `CleanupFailureError` usually means cleanup work could not be finished safely.
