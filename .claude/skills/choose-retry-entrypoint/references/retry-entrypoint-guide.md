# Retry Entrypoint Guide

## Main surfaces

- `RateLimitedRetryExecutor.execute()`
- `RateLimitedRetryExecutor.execute_stream()`
- `RateLimitedRetryExecutor.execute_stream_events()`

## Repo anchors

- Retry executor implementation: `src/essential_rate_limiter/retry.py`
- Streaming examples: `README.md`
- Observability cookbook: `cookbook/retry_observability_examples.md`

## Selection rule

- non-stream response: `execute()`
- chunk-only stream: `execute_stream()`
- progress plus chunks: `execute_stream_events()`
