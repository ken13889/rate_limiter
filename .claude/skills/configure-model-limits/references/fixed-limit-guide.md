# Fixed Limit Guide

## Main surface

- `ModelLimits(rpm=..., tpm=..., rpd=..., idle_ttl_seconds=...)`

## Repo anchors

- Limit validation: `src/essential_rate_limiter/config.py`
- Quick-start fixed-limit examples: `README.md`
- Runtime behavior and validation tests: `tests/test_redis_limiter.py`

## Validation rules

- `rpm` and `tpm` must be finite and greater than zero when set
- `rpd` must be a positive integer when set
- `idle_ttl_seconds` must be finite and greater than zero

## Decision rule

- Fixed mode when quotas are known.
- Adaptive mode when quotas are unknown.
