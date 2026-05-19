# Feedback And Tuning Guide

## Main knobs

- `initial_rpm`, `min_rpm`, `max_rpm`
- `increase_interval_seconds`, `increase_factor_per_window`
- `min_successes_per_window`, `min_window_tokens`
- `slowdown_tolerance`, `slowdown_decrease_factor`
- `rate_limit_decrease_factor`, `min_decrease_interval_seconds`

## Inputs that matter most

- `CompletionFeedback(total_tokens=..., elapsed_seconds=...)`
- provider rate-limit feedback and retry-after hints
- distinction between provider failures and caller mistakes

## Repo anchors

- Adaptive settings: `src/essential_rate_limiter/config.py`
- Adaptive behavior overview: `README.md`
- Deep regression coverage: `tests/test_redis_limiter.py`

## Common diagnosis path

1. Verify adaptive mode was intended.
2. Verify real completion feedback is reaching `complete()`.
3. Check whether the workload is genuinely low throughput or bursty.
4. Only then tune growth, slowdown, and decrease settings.
