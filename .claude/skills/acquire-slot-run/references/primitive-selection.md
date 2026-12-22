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
- `busy_threshold_seconds` is a per-call maximum acceptable queue ETA. When omitted it inherits `RedisLimiterSettings.busy_threshold_seconds` (1800s default); `0` disables busy rejection.
- Pass the same stable, non-secret `tenant` you use elsewhere so fair ordering and position stay consistent.
- `timeout` is the local wait budget, not a retry budget.
- If the provider exposes actual usage, pass `CompletionFeedback(total_tokens=...)` when possible.


## Wait callbacks and fair queueing

Use `on_wait` on acquire or slot for ETA, queue position and lane depths from each existing poll. Callback failures never interrupt admission.

Pass `tenant=` to `acquire`, `slot`, `run`, and `estimate` (fixed limits) for fair ordering; `stats()` accepts the argument but returns an arrival-order approximation.
