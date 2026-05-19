---
name: choose-retry-entrypoint
description: 'Choose between execute(), execute_stream(), and execute_stream_events(). Use when wrapping provider calls, deciding how retries behave for non-streaming versus streaming requests, or selecting chunk-only versus progress-plus-chunk transport.'
---

# Choose Retry Entrypoint

## When to Use

- A provider call should be wrapped with the retry executor.
- You need to choose between non-streaming and streaming entrypoints.
- The transport may need chunks only or chunks plus backend progress.

## Procedure

1. Use `execute()` for ordinary awaited provider calls.
2. Use `execute_stream()` when you only need streamed chunks.
3. Use `execute_stream_events()` when the same stream must carry progress and chunks.
4. Remember that streaming retries stop once the first chunk has been emitted.

## References

- [Retry entrypoint guide](./references/retry-entrypoint-guide.md)
