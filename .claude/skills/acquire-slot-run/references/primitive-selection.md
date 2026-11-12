# Primitive Selection Guide

Use this skill to choose the smallest correct limiter surface.

## Decision table

| Need | Primitive |
|---|---|
| Manual lease control, explicit `complete()`, long-running work | `acquire()` |
| Scoped block with automatic cleanup on exit | `slot()` |
| Single coroutine wrapper with minimal boilerplate | `run()` |

## Repo anchors

- Public helper entrypoints: `src/essential_rate_limiter/limiter.py`
- Quick-start usage: `README.md`
- Cleanup failure behavior: `tests/test_limiter_runtime.py`

## Things to verify

- `estimated_tokens` is sized for admission, not exact billing.
- `busy_threshold_seconds` is caller-local and should match UX tolerance.
- `timeout` is not accidentally being used as a retry budget.
- If the provider exposes actual usage, pass `CompletionFeedback(total_tokens=...)` when possible.


## Version 0.2

Use `on_wait` on acquire or slot for ETA, queue position and lane depths from each existing poll. Callback failures never interrupt admission.
