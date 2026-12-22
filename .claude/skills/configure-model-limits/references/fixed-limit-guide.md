# Fixed Limit Guide

## Main surface

- `ModelLimits(rpm=..., tpm=..., rpd=..., idle_ttl_seconds=...)`

## Repo anchors

- Limit validation: `src/essential_rate_limiter/config.py`
- Quick-start fixed-limit examples: `README.md`
- Runtime behavior and validation tests: `tests/test_redis_limiter.py`

## Validation rules

- `rpm` and `tpm` must be finite and greater than zero when set
- `rpd` must be a positive integer when set (booleans and non-integral values raise `TypeError`)
- `idle_ttl_seconds` must be finite and greater than zero
- At runtime, `idle_ttl_seconds` must be strictly greater than `max(max_poll_seconds, heartbeat_interval_seconds, queued_lease_seconds, running_lease_seconds)` (90s with default settings)

## Decision rule

- Fixed mode when quotas are known, or when any one of `rpm`, `tpm`, or `rpd` is set.
- Adaptive mode when quotas are unknown (`rpm`, `tpm`, and `rpd` are all `None`).
