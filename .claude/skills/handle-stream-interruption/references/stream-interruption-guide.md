# Stream Interruption Guide

## Main surfaces

- `StreamInterruptedError`
- `execute_stream()`
- `execute_stream_events()`
- `stream.aclose()`

## Repo anchors

- Streaming retry implementation: `src/essential_rate_limiter/retry.py`
- Streaming contract notes: `README.md`
- Streaming retry tests: `tests/test_retry_executor.py`

## Behavior summary

- before first chunk: retry can still happen
- after first chunk: raise `StreamInterruptedError`
- early consumer stop: close the stream explicitly
