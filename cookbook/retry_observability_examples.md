# Retry Observability Cookbook

This guide shows how to use the retry observability and streaming progress features that were added to `essential_rate_limiter`.

Use these examples when you want:

- production-safe retry logging without log spam
- Prometheus metrics and Tempo spans from your host application
- push-style progress callbacks for HTTP handlers, workers, or queues
- pull-style progress events for SSE, WebSockets, or streaming UI transport
- a live local probe to inspect the end-to-end behavior

## 1. Production-Safe Default Bundle

Use this when your website already owns the Grafana stack and you want to pass the services into the library.

```python
from essential_rate_limiter import (
    DistributedRateLimiter,
    ModelLimits,
    PrometheusRetryMetrics,
    RateLimitedRequest,
    RateLimitedRetryExecutor,
    RetryLogPolicy,
    RetryObservability,
    RetryPolicy,
    maybe_tempo_span_recorder,
)

limiter = DistributedRateLimiter.redis_from_url("redis://localhost:6379/0")

observability = RetryObservability(
    metrics=PrometheusRetryMetrics(registry=prometheus_registry),
    span_recorder=maybe_tempo_span_recorder(enabled=True),
    log_policy=RetryLogPolicy.production(),
)

executor = RateLimitedRetryExecutor(
    limiter,
    observability=observability,
    retry_policy=RetryPolicy(max_attempts=4, max_elapsed_seconds=45.0),
)

request = RateLimitedRequest(
    provider_name="openai",
    operation_name="chat_completion",
    model="gpt-5-mini",
    limits=ModelLimits(rpm=600, tpm=120_000),
    estimated_tokens=1_200,
)
```

`RetryLogPolicy.production()` keeps metrics and spans rich while suppressing routine retry chatter from logs.

## 2. Verbose Retry Logs For Debugging

Use this only for troubleshooting. It enables retry scheduling and attempt-failure logs that are intentionally suppressed in production mode.

```python
import logging

from essential_rate_limiter import (
    LokiJsonFormatter,
    RateLimitedRetryExecutor,
    RetryLogPolicy,
    RetryObservability,
)

retry_logger = logging.getLogger("essential_rate_limiter.retry")
retry_logger.setLevel(logging.INFO)
retry_logger.propagate = False

handler = logging.StreamHandler()
handler.setFormatter(LokiJsonFormatter())

retry_logger.handlers.clear()
retry_logger.addHandler(handler)

executor = RateLimitedRetryExecutor(
    limiter,
    observability=RetryObservability(
        logger=retry_logger,
        log_policy=RetryLogPolicy.verbose(),
    ),
)
```

Recommended split:

- production: `RetryLogPolicy.production()`
- ad hoc debugging: `RetryLogPolicy.verbose()`

## 3. Executor-Level Progress Callback

Use this when your app wants push-style backend status updates for every retried operation.

```python
from essential_rate_limiter import RetryObservability, RetryProgressEvent

progress_buffer: list[RetryProgressEvent] = []

def capture_progress(event: RetryProgressEvent) -> None:
    progress_buffer.append(event)

executor = RateLimitedRetryExecutor(
    limiter,
    observability=RetryObservability(
        log_policy=RetryLogPolicy.production(),
        progress_callback=capture_progress,
    ),
)
```

Each `RetryProgressEvent` includes essential fields such as:

- `stage`
- `provider`
- `model`
- `operation`
- `base_job_id`
- `attempt_number`
- `max_attempts`
- `reason`
- `retry_delay_seconds`
- `queue_position`
- `eta_seconds`
- `wait_seconds`
- `message`

## 4. Per-Call Progress Callback Override

Use this when you want request-local progress handling without changing the executor defaults.

```python
from essential_rate_limiter import RetryProgressEvent

request_progress: list[RetryProgressEvent] = []

def capture_request_progress(event: RetryProgressEvent) -> None:
    request_progress.append(event)

result = await executor.execute(
    client,
    call_provider,
    request=request,
    progress_callback=capture_request_progress,
)
```

This composes cleanly with an executor-level callback. The per-call callback is useful for HTTP request context, background job context, or tenant-scoped event fan-out.

## 5. Non-Streaming Request With Progress Updates

Use this when the provider call is not streamed but the UI still needs retry/backoff visibility.

```python
from essential_rate_limiter import RetryProgressEvent

async def call_provider(provider_client, context):
    response = await provider_client.responses.create(
        model=context.request.model,
        input="Say hi",
        max_output_tokens=50,
    )
    return response.output_text

def capture_progress(event: RetryProgressEvent) -> None:
    print(event.stage, event.attempt_number, event.reason)

text = await executor.execute(
    client,
    call_provider,
    request=request,
    progress_callback=capture_progress,
)
```

Typical stage sequence:

- `job_started`
- `waiting_for_capacity`
- `attempt_started`
- maybe `retry_scheduled` or `queue_deferral_rescheduled`
- `job_succeeded` or `job_failed`

## 6. Raw Streaming With `execute_stream()`

Use this when you only want provider chunks and do not need structured backend progress.

```python
stream = await executor.execute_stream(
    client,
    stream_provider,
    request=request,
)

async for chunk in stream:
    print(chunk)
```

This preserves the original contract: only chunks are yielded.

## 7. Structured Streaming With `execute_stream_events()`

Use this when the UI needs both backend progress and provider output from a single async stream.

```python
from essential_rate_limiter import RetryProgressEvent, RetryStreamChunk

stream = await executor.execute_stream_events(
    client,
    stream_provider,
    request=request,
)

async for item in stream:
    if isinstance(item, RetryProgressEvent):
        print("progress", item.stage, item.attempt_number, item.reason)
        continue

    if isinstance(item, RetryStreamChunk):
        print("chunk", item.chunk)
```

This is the simplest integration for a website stream transport.

## 8. SSE Bridge Example

Use this when your web server streams newline-delimited SSE events to the browser.

```python
import json

from essential_rate_limiter import RetryProgressEvent, RetryStreamChunk


def encode_sse(payload: dict[str, object]) -> bytes:
    return f"data: {json.dumps(payload)}\n\n".encode("utf-8")


async def sse_body():
    stream = await executor.execute_stream_events(
        client,
        stream_provider,
        request=request,
    )

    async for item in stream:
        if isinstance(item, RetryProgressEvent):
            yield encode_sse(
                {
                    "kind": "progress",
                    "stage": item.stage.value,
                    "attempt_number": item.attempt_number,
                    "reason": item.reason,
                    "retry_delay_seconds": item.retry_delay_seconds,
                    "wait_seconds": item.wait_seconds,
                    "message": item.message,
                }
            )
            continue

        if isinstance(item, RetryStreamChunk):
            yield encode_sse({"kind": "chunk", "text": item.chunk})
```

Suggested browser handling:

- `kind=progress`: update status banner or spinner text
- `kind=chunk`: append visible model output

## 9. WebSocket Bridge Example

Use this when your backend pushes retry progress and chunks over a WebSocket.

```python
from essential_rate_limiter import RetryProgressEvent, RetryStreamChunk


async def stream_to_websocket(websocket):
    stream = await executor.execute_stream_events(
        client,
        stream_provider,
        request=request,
    )

    async for item in stream:
        if isinstance(item, RetryProgressEvent):
            await websocket.send_json(
                {
                    "kind": "progress",
                    "stage": item.stage.value,
                    "attempt_number": item.attempt_number,
                    "max_attempts": item.max_attempts,
                    "reason": item.reason,
                    "retry_delay_seconds": item.retry_delay_seconds,
                    "message": item.message,
                }
            )
            continue

        if isinstance(item, RetryStreamChunk):
            await websocket.send_json({"kind": "chunk", "text": item.chunk})
```

## 10. Custom Progress Queue For Background Workers

Use this when a worker should emit progress into an internal queue instead of directly touching HTTP transport.

```python
import asyncio

from essential_rate_limiter import RetryProgressEvent

progress_queue: asyncio.Queue[RetryProgressEvent] = asyncio.Queue()


async def enqueue_progress(event: RetryProgressEvent) -> None:
    await progress_queue.put(event)


executor = RateLimitedRetryExecutor(
    limiter,
    observability=RetryObservability(
        progress_callback=enqueue_progress,
        log_policy=RetryLogPolicy.production(),
    ),
)
```

This is useful when another component is responsible for forwarding events to WebSockets, Kafka, Redis streams, or a task dashboard.

## 11. Lowest-Overhead Path With No Progress Surface

Use this when you do not need UI status updates and only care about the final result or provider chunks.

```python
text = await executor.execute(
    client,
    call_provider,
    request=request,
)

stream = await executor.execute_stream(
    client,
    stream_provider,
    request=request,
)

async for chunk in stream:
    print(chunk)
```

This is the fast path. Metrics, spans, and log policy still apply, but the executor does not do progress-callback dispatch and does not fetch `queue_position` or `eta_seconds` for waiting events because no progress listener is attached.

## 12. Request-Scoped Status Store With Progress Callback

Use this when your HTTP layer, worker runtime, or task tracker already owns status delivery and just needs the latest state.

```python
import asyncio

from essential_rate_limiter import RetryProgressEvent, RetryProgressStage

request_state = {
    "stage": "queued",
    "queue_position": None,
    "eta_seconds": None,
    "wait_seconds": None,
}


def capture_progress(event: RetryProgressEvent) -> None:
    request_state["stage"] = event.stage.value
    if event.stage == RetryProgressStage.WAITING_FOR_CAPACITY:
        request_state["queue_position"] = event.queue_position
        request_state["eta_seconds"] = event.eta_seconds
    if event.wait_seconds is not None:
        request_state["wait_seconds"] = event.wait_seconds


task = asyncio.create_task(
    executor.execute(
        client,
        call_provider,
        request=request,
        progress_callback=capture_progress,
    )
)
```

This pattern fits request-status polling endpoints, background-job dashboards, or any host that wants to keep the transport and storage outside the library.

## 13. Two-Channel Streaming: Callback For Status, `execute_stream()` For Chunks

Use this when your app already has its own status transport and you want to keep the provider stream chunk-only.

```python
import asyncio

from essential_rate_limiter import RetryProgressEvent

status_queue: asyncio.Queue[dict[str, object]] = asyncio.Queue()


async def publish_progress(event: RetryProgressEvent) -> None:
    await status_queue.put(
        {
            "stage": event.stage.value,
            "queue_position": event.queue_position,
            "eta_seconds": event.eta_seconds,
            "retry_delay_seconds": event.retry_delay_seconds,
            "wait_seconds": event.wait_seconds,
        }
    )


stream = await executor.execute_stream(
    client,
    stream_provider,
    request=request,
    progress_callback=publish_progress,
)

async for chunk in stream:
    print(chunk)
```

Use this when a WebSocket hub, SSE broadcaster, Redis pub/sub bridge, or task bus already exists. Compared with `execute_stream_events()`, this keeps status and provider output on separate channels and avoids the merged async iterator layer.

## 14. Live Local Probe Commands

Use the existing live probe when you want to inspect the behavior end to end with `.env` credentials.

```bash
python cookbook/live_openai_stream_retry_probe.py
```

Force a retry before the first chunk:

```bash
python cookbook/live_openai_stream_retry_probe.py --inject-first-transport-error
```

Enable verbose retry logger output in addition to structured progress events:

```bash
python cookbook/live_openai_stream_retry_probe.py --verbose-retry-logs
```

## 15. Integration Notes

- `RetryLogPolicy.production()` is the right default for websites and services.
- `RetryLogPolicy.verbose()` is for temporary debugging only.
- no callback and no `execute_stream_events()`: lowest communication overhead.
- `execute_stream()` is chunk-only.
- `execute_stream()` plus `progress_callback`: best when your host already owns status transport.
- `execute_stream_events()` is the simplest single-channel API for UI integration.
- `RetryObservability.progress_callback` is the simplest push-style API for request handlers and background workers.
- This library does not ship a direct OpenMeter adapter. If your platform already uses OpenMeter, Prometheus, Tempo, Loki, Alloy, or a custom observability layer, wire those existing services into `RetryObservability` from the host app.