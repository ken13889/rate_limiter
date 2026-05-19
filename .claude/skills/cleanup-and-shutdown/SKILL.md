---
name: cleanup-and-shutdown
description: 'Use cleanup_model(), aclose(), and async context ownership safely. Trigger this when shutting down a limiter, cleaning stale queue state, reasoning about background cleanup tasks, or debugging CleanupFailureError and lease cleanup behavior.'
---

# Cleanup And Shutdown

## When to Use

- The limiter owns its Redis client and must shut down cleanly.
- Queue state needs maintenance cleanup.
- Error-path cleanup timing or shutdown behavior is under investigation.

## Procedure

1. Use `async with` for the limiter when ownership should be scoped automatically.
2. Otherwise call `await limiter.aclose()` during shutdown.
3. Use `cleanup_model()` as a maintenance operation, not as a routine hot-path step.
4. If shutdown errors appear, inspect whether background cleanup tasks are still draining.

## References

- [Cleanup guide](./references/cleanup-guide.md)
