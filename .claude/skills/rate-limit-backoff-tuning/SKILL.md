---
name: rate-limit-backoff-tuning
description: 'Tune RateLimitBackoffSettings and shared 429 cooldown behavior. Use when provider rate-limit penalties ramp too aggressively or too slowly, repeated 429s should share one Redis cooldown across workers, or local delay and shared backoff must be coordinated.'
---

# Rate Limit Backoff Tuning

## When to Use

- Shared 429 cooldown behavior is too weak or too strong.
- Multiple workers should coordinate one provider backoff window.
- Local retry delay and shared Redis cooldown need to be balanced.

## Procedure

1. Start with `RedisLimiterSettings.rate_limit_backoff` rather than per-caller sleeps.
2. Tune `base_seconds`, `max_seconds`, and `multiplier` first.
3. Use `decay_step_seconds` and `min_increase_interval_seconds` to control recovery and re-penalization behavior.
4. Re-check local retry policy so shared cooldown and local delay are not fighting each other.

## References

- [Backoff tuning guide](./references/backoff-tuning-guide.md)
