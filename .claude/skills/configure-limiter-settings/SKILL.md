---
name: configure-limiter-settings
description: 'Configure DistributedRateLimiter.redis_from_url() and RedisLimiterSettings. Use when choosing namespace, lease TTLs, heartbeat cadence, poll intervals, reaper batch size, adaptive_policy, or shared rate_limit_backoff defaults for a deployment.'
---

# Configure Limiter Settings

## When to Use

- A deployment needs non-default Redis limiter behavior.
- You need to pick safe lease TTL and heartbeat values.
- A shared namespace or backoff policy must be coordinated across workers.

## Procedure

1. Start from `DistributedRateLimiter.redis_from_url()` if the limiter should own the Redis client.
2. Set `namespace` deliberately so only the intended worker group shares pacing state.
3. Tune `busy_threshold_seconds` as the default maximum acceptable queue ETA (1800s by default; `0` disables busy rejection). Per-call `timeout` is the local wait budget, not a retry budget.
4. Keep `queued_lease_seconds`, `running_lease_seconds`, and `heartbeat_interval_seconds` internally consistent.
5. Adjust `adaptive_policy` and `rate_limit_backoff` only when the defaults do not fit the workload.

## References

- [Limiter settings guide](./references/limiter-settings-guide.md)
