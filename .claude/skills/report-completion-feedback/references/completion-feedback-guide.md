# Completion Feedback Guide

## Main surfaces

- `CompletionFeedback` (`status`, `total_tokens`, `output_tokens`, `elapsed_seconds`, `rate_limit_retry_after_seconds`, `error_classification`)
- `lease.complete(feedback=...)`
- retry feedback helpers: `default_exception_feedback`, `default_result_feedback`

## Repo anchors

- Feedback types: `src/essential_rate_limiter/types.py`
- Quick-start and adaptive notes: `README.md`
- Retry feedback helpers: `src/essential_rate_limiter/retry.py`

## What matters most

- `total_tokens` is the strongest signal when available
- `elapsed_seconds` improves adaptive service-time learning
- `output_tokens` is optional metadata; it is not used for pacing or fixed TPM reconciliation (adaptive learning uses `total_tokens`, falling back to reserved `estimated_tokens`)
- `error_classification` controls whether adaptive mode reacts to an error; provider classifications reduce RPM, while caller/internal/unknown leave the clean-success window intact
- `rate_limit_retry_after_seconds` feeds the shared 429 cooldown and provider penalty

## Common rule

Use estimated tokens only for admission. Use real tokens for completion whenever the provider gives them. Omit `error_classification` when `status` is `SUCCESS`; construction raises `ValueError` otherwise.
