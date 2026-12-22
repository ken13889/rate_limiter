# Feedback And Tuning Guide

## Main knobs

- `initial_rpm`, `min_rpm`, `max_rpm`
- `increase_interval_seconds`, `increase_factor_per_window`
- `min_successes_per_window`, `min_window_tokens`
- `slowdown_tolerance`, `slowdown_decrease_factor`
- `rate_limit_decrease_factor`, `min_decrease_interval_seconds`
- `cooldown_after_rate_limit_seconds`, `min_service_seconds`
- `fast_ms_per_token_ewma_weight`, `slow_ms_per_token_ewma_weight`
- `max_upward_step_fraction_per_interval`, `min_upward_step_rpm`

## Inputs that matter most

- `CompletionFeedback(total_tokens=..., elapsed_seconds=..., status=..., error_classification=...)`
- provider rate-limit feedback and retry-after hints (also feed the shared Redis `RateLimitBackoffSettings`)
- distinction between provider failures and caller mistakes via `ErrorClassification` (`error_classification` must be omitted for `SUCCESS`)

## Repo anchors

- Adaptive settings: `src/essential_rate_limiter/config.py`
- Adaptive behavior overview: `README.md`
- Deep regression coverage: `tests/test_redis_limiter.py`

## Common diagnosis path

1. Verify adaptive mode was intended.
2. Verify real completion feedback is reaching `complete()`.
3. Check whether `adaptive_window_constrained_successes` is non-zero; upward RPM adjustments require at least one success that waited for admission, not just success or token volume.
4. Check whether the workload is genuinely low throughput or bursty.
5. Only then tune growth, slowdown, and decrease settings.
