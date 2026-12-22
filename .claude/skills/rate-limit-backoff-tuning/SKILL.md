---
name: rate-limit-backoff-tuning
description: 'Tune RateLimitBackoffSettings and shared 429 cooldown behavior. Use when provider rate-limit penalties ramp too aggressively or too slowly, repeated 429s should share one Redis cooldown across workers, or local delay and shared backoff must be coordinated.'
---

# Rate Limit Backoff Tuning

## When to Use

- Shared 429 cooldown behavior is too weak or too strong.
- Multiple workers should coordinate one provider backoff window.
- You are checking whether local retry delay and shared Redis cooldown interact.

## Procedure

1. Start with `RedisLimiterSettings.rate_limit_backoff` rather than per-caller sleeps.
2. Tune `base_seconds`, `max_seconds`, and `multiplier` first.
3. Use `decay_step_seconds` and `min_increase_interval_seconds` to control recovery and re-penalization behavior.
4. Remember that `rate_limited` and `model_busy` retries are queue-managed: the executor applies zero local retry delay and relies on the shared Redis cooldown and limiter queue. `rate_limit_local_delay_seconds` is not applied by the executor path.
5. Keep repeated 429s inside one active cooldown from escalating: they only guard or extend the current deadline, and provider retry-after hints act as a floor on the penalty.

## References

- [Backoff tuning guide](./references/backoff-tuning-guide.md)
