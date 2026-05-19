# Estimate Guide

## Main surface

- `DistributedRateLimiter.estimate()`

## Repo anchors

- Estimate flow: `src/essential_rate_limiter/limiter.py`
- Queue estimate types: `src/essential_rate_limiter/types.py`
- Estimate examples: `README.md`

## Choose the right tool

- `estimate()`: exact dry-run admission for one request
- `stats()`: cheaper snapshot plus estimate pair for one model
- `collect_model_queue_stats()`: one-shot dashboard read across models
