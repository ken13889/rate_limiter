# UI Integration Patterns

## Preferred event set

- `job_started`
- `waiting_for_capacity`
- `attempt_started`
- `retry_scheduled`
- `queue_deferral_rescheduled`
- `job_succeeded`
- `job_failed`

## Repo anchors

- Progress event types: `src/essential_rate_limiter/types.py`
- Stream event API: `src/essential_rate_limiter/retry.py`
- Cookbook examples: `cookbook/retry_observability_examples.md`
- Live probe: `cookbook/live_openai_stream_retry_probe.py`

## Transport guidance

- SSE: emit progress and chunk messages as separate `kind` values
- WebSocket: send JSON envelopes with `kind=progress` or `kind=chunk`
- Background worker: feed `RetryProgressEvent` into a queue or bus

## Do not use logs as UI state

Logs are for operators. `RetryProgressEvent` and `RetryStreamChunk` are the intended application-facing surfaces.
