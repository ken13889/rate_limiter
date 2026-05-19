---
name: retry-budget-tuning
description: 'Tune RetryPolicy budgets and local backoff. Use when max_attempts, max_elapsed_seconds, exponential delay, jitter, rate_limit_local_delay_seconds, or rate_limit_retry_to_front_max_requeues need to change for one integration.'
---

# Retry Budget Tuning

## When to Use

- One integration needs a tighter or looser retry budget.
- Local backoff behavior is too slow or too bursty.
- Rate-limit retries need different requeue or local delay behavior.

## Procedure

1. Start by deciding whether the bound is attempt count, elapsed time, or both.
2. Tune `initial_backoff_seconds`, `max_backoff_seconds`, `backoff_multiplier`, and `jitter_ratio` together.
3. Only set `rate_limit_local_delay_seconds` when the integration truly needs a local floor beyond the normal exponential delay.
4. Keep rate-limit front-of-queue behavior explicit and bounded.

## References

- [Retry budget guide](./references/retry-budget-guide.md)
