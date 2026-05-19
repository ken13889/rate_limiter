# Completion Feedback Guide

## Main surfaces

- `CompletionFeedback`
- `lease.complete(feedback=...)`
- retry feedback helpers in the retry wrapper

## Repo anchors

- Feedback types: `src/essential_rate_limiter/types.py`
- Quick-start and adaptive notes: `README.md`
- Retry feedback helpers: `src/essential_rate_limiter/retry.py`

## What matters most

- `total_tokens` is the strongest signal when available
- `elapsed_seconds` improves adaptive service-time learning
- `output_tokens` is useful but not the primary pacing signal

## Common rule

Use estimated tokens only for admission. Use real tokens for completion whenever the provider gives them.
