---
name: reject-long-queues-early
description: 'Use busy_threshold_seconds and acquire timeout correctly. Trigger this when rejecting work whose ETA is too high, keeping caller budgets authoritative, or separating shared limiter pacing from caller-local wait tolerance.'
---

# Reject Long Queues Early

## When to Use

- A caller should fail fast instead of waiting in queue.
- Busy rejection and acquire timeout semantics need to stay distinct.
- Retry and queue budgets must remain explicit and bounded.

## Procedure

1. Use `busy_threshold_seconds` when the caller has a maximum acceptable queue ETA.
2. Use acquire timeout only for local wait budget, not as a substitute for ETA-based rejection.
3. Keep retry budgets in `RetryPolicy.max_elapsed_seconds` rather than widening limiter wait budgets.
4. Re-check the exact request path so admission inputs match the real operation.

## References

- [Busy threshold guide](./references/busy-threshold-guide.md)
