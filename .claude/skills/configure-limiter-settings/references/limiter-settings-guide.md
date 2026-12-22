# Limiter Settings Guide

## Main surfaces

- `DistributedRateLimiter.redis_from_url()`
- `RedisLimiterSettings`
- `AdaptivePolicySettings`
- `RateLimitBackoffSettings`

## Repo anchors

- Settings types: `src/essential_rate_limiter/config.py`
- Limiter construction: `src/essential_rate_limiter/limiter.py`
- Quick-start ownership guidance: `README.md`

## Key constraints

- all timing fields must be finite and greater than zero
- `max_poll_seconds` must be greater than or equal to `min_poll_seconds`
- `queued_lease_seconds` must be greater than `max_poll_seconds`
- `running_lease_seconds` must be greater than `heartbeat_interval_seconds`
- `running_lease_seconds` must be at least 3x `heartbeat_interval_seconds`
- `reaper_batch_size` must be greater than zero

## Practical guidance

- Use one namespace per shared vendor or quota domain.
- Only change TTL and heartbeat values with a concrete reason.
- Keep shared backoff in Redis settings and caller-local retry budgets in `RetryPolicy`.
