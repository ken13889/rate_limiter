# UI Integration Patterns

## Preferred event set

- `job_started`
- `waiting_for_capacity`
- `attempt_started`
- `retry_scheduled`
- `queue_deferral_rescheduled`
- `job_succeeded`
- `job_failed`

## Timing fields worth forwarding

- `queue_position` on `waiting_for_capacity` for pre-run queue placement
- `eta_seconds` on `waiting_for_capacity` for pre-run queue ETA
- `wait_seconds` on `attempt_started` and `job_succeeded` events for actual observed queue wait (`job_failed` does not carry it)
- `retry_delay_seconds` on retry scheduling events for local retry delay visibility

## Event cadence

- one `job_started` per wrapper job
- one `waiting_for_capacity` per attempt before acquire, and one `attempt_started` per successful acquire; a failed acquire emits `waiting_for_capacity` then a retry/deferral event, not `attempt_started`
- one retry or queue-deferral event per reschedule decision
- one terminal `job_succeeded` or `job_failed`
- `execute_stream()` yields chunks only; chunks are yielded alongside progress events only with `execute_stream_events()`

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
