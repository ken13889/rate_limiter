---
name: stream-events-for-ui
description: 'Use execute_stream_events(), RetryProgressEvent, RetryStreamChunk, and progress callbacks for frontend integrations. Trigger this when building SSE, WebSocket, or streaming UI transport that must show backend status like waiting_for_capacity, retry_scheduled, job_failed, and streamed chunks.'
---

# Stream Events For UI

## When to Use

- A website must display backend retry and queue progress during streaming.
- The integration should avoid parsing logs for user-facing status.
- SSE, WebSocket, or similar transport needs one stream containing both progress and output.

## Procedure

1. Decide between push-style callback and pull-style async iteration.
2. Use `execute_stream()` only if chunk-only output is enough.
3. Use `execute_stream_events()` when both backend progress and chunks must share a transport.
4. Forward only essential progress stages and queue fields such as `queue_position`, `eta_seconds`, and `wait_seconds` to the UI.
5. Close the stream early with `aclose()` when the client disconnects.

## References

- [UI integration patterns](./references/ui-integration-patterns.md)
