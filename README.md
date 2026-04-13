# model-rate-semaphore

An async, FIFO rate semaphore for model APIs.

It is designed for workloads that need smooth request-per-minute (RPM) and token-per-minute (TPM) shaping, explicit release-time settlement, queue visibility, and production-style observability without turning rate control into a distributed systems project.

## Feature summary

- FIFO queueing per model family in both backends
- RPM and TPM shaping with smooth per-second pacing
- optional RPD enforcement per model via `model_name`
- no burst behavior by default, with optional `burst_seconds`
- `wait()` plus explicit `release()` for accurate post-call token settlement
- async context manager support through `acquire()` and `slot()`
- optional caller-supplied `job_id` for queue and status tracking
- job lifecycle states: `queued`, `running`, `completed`, `failed`
- timeout support with terminal job status retention
- adaptive per-family slow-down and recovery after slow jobs or provider 429s
- utilization headroom through `utilization_fraction`
- TTL-based cleanup for idle families, finished jobs, and stale running jobs
- thread-safe in-memory backend for one process
- Redis backend for shared shaping across multiple workers or containers
- per-family and aggregate statistics snapshots
- Prometheus exporter for queue depth, running jobs, success/failure counts, and wait/runtime metrics
- structured JSON logging and OTLP tracing helpers
- Docker compose stack with Redis, Prometheus, Loki, Tempo, Alloy, and Grafana

## Why this design

This project uses a strict shaper instead of minute buckets or event-log replay.

For each model family the coordinator tracks:

- the next time a request may start according to RPM
- the next time a request may start according to TPM
- a FIFO queue of waiting jobs
- family-local adaptive pacing state
- optional UTC-day request counters keyed by `model_name` when `RPD` is configured

Only the queue head can consume capacity, which preserves order within a family while still allowing unrelated families to progress independently.

That gives you:

- steady throughput instead of minute-boundary bursts
- consistent shaping across in-memory and Redis backends
- queue introspection while requests are waiting
- release-time correction when actual token usage differs from the estimate
- family-local backoff when one provider/model starts slowing down or rate limiting

## Brief comparison

Compared with the adaptive-rate-limiter repo, this project is simpler and more explicit.

- This repo assumes you already know the provider limits you want to enforce, then shapes against those limits directly with FIFO order and no-burst pacing.
- The adaptive-rate-limiter repo tries to learn safe throughput from headers and `429` feedback, uses vendor and model scope inference, and prioritizes retries over fresh requests.
- In this repo the production pattern is `acquire()` or `wait()`, run the provider call, then `complete()`, `fail()`, or `release()` with actual token usage.
- In the adaptive-rate-limiter repo the production pattern is `acquire()`, run the provider call, then `record_result()` with headers, status code, and token usage so the limiter can keep learning.

For OpenAI and Gemini when you already know the RPM and TPM limits and want predictable average-per-second pacing, this repo is the more direct fit.

## Installation

Core package:

```bash
pip install model-rate-semaphore
```

With Redis backend support:

```bash
pip install "model-rate-semaphore[redis]"
```

With metrics, structured logs, and OTLP tracing helpers:

```bash
pip install "model-rate-semaphore[observability]"
```

If you want to run the live OpenAI example in `examples/openai_parallel_shaped.py`, also install the OpenAI SDK:

```bash
pip install openai
```

If you want to run the live Gemini example in `examples/gemini_parallel_shaped.py`, also install the Google GenAI SDK:

```bash
pip install google-genai
```

## Core concepts

### Model family

`model_family` is the shaping key. Jobs in the same family share one queue and one RPM/TPM budget. Jobs in different families do not block each other.

Use the provider family or deployment bucket you actually want to control, for example:

- `gpt-5-mini`
- `gpt-5-nano`
- `openai:gpt-5-mini`
- `google:gemini-2.5-flash-lite`

### Model name for RPD

`model_name` is the provider model identifier for daily quotas.

You only need to pass it when `model_limits` includes `RPD` or `rpd`. In that case the limiter keeps a separate UTC-day request counter per `model_name`, not per `model_family`.

When a model exhausts its daily budget, `wait()`, `acquire()`, and `run()` raise `DailyRequestLimitExceededError` immediately instead of holding the family queue open until the next day. Daily counters are retained for multiple windows so they do not disappear right at rollover.

### Estimated tokens versus actual tokens

Admission uses `estimated_tokens`. When the real provider call finishes, `release()` can settle `actual_tokens`.

That means you can:

- reserve enough TPM budget up front
- correct over-estimates later and recover capacity
- charge under-estimates back into the family budget after the call finishes

### Job lifecycle

If you provide a `job_id`, you can inspect the job while it waits or runs.

The lifecycle is:

- `queued`
- `running`
- `completed`
- `failed`

Finished jobs stay available for a TTL window and then expire.

## Quick start

### 1. Minimal `wait()` and `release()`

```python
import asyncio

from model_rate_semaphore import RateSemaphore


async def main() -> None:
    limiter = RateSemaphore.memory()
    permit = await limiter.wait(
        model_family="gpt-5-mini",
        model_limits={
            "RPM": 500,
            "TPM": 200_000,
            "utilization_fraction": 0.95,
        },
        estimated_tokens=3_500,
        job_id="job-42",
    )

    try:
        actual_tokens = 2_900
        await limiter.release(permit.job_id, actual_tokens=actual_tokens)
    except Exception as exc:
        await limiter.release(
            permit.job_id,
            actual_tokens=3_500,
            rate_limited="429" in str(exc),
            failure_message=str(exc),
        )
        raise


asyncio.run(main())
```

### 2. Async context manager

Use `acquire()` when you want context-manager ergonomics. `slot()` is an alias of `acquire()`.

For production workers, prefer `acquire()` over raw `wait()`: the async context manager auto-releases on exit, the in-memory backend reaps unreleased running jobs after `active_job_ttl_seconds`, and the Redis backend renews running-job leases automatically.

If you need to settle real token usage or provider backoff metadata, call `complete()` or `fail()` on the yielded lease inside the block. If you do nothing, the lease still auto-releases on exit using the original estimate.

```python
import asyncio

from model_rate_semaphore import RateSemaphore


async def main() -> None:
    limiter = RateSemaphore.memory()

    async with limiter.acquire(
        model_family="gpt-5-mini",
        model_limits={"RPM": 500, "TPM": 200_000},
        estimated_tokens=2_000,
        job_id="ctx-job",
    ) as permit:
        actual_tokens = 1_850
        print(permit.job_id, permit.waited_seconds)
        await asyncio.sleep(0.25)
        await permit.complete(actual_tokens=actual_tokens)


asyncio.run(main())
```

### 3. Built-in retry runner

Use `run()` when you want the library to own the full acquire, settle, and retry loop.

Each retry attempt is shaped as its own provider call. By default, `run()` retries only timeout, connection or transport, rate-limit, and server-side provider errors. It does not retry malformed or other non-retryable `4xx` requests.

```python
import asyncio

from model_rate_semaphore import RateSemaphore, RetryPolicy


async def call_provider() -> dict[str, object]:
    await asyncio.sleep(0.25)
    return {"text": "ok", "total_tokens": 1_850}


async def main() -> None:
    limiter = RateSemaphore.memory()
    result = await limiter.run(
        model_family="gpt-5-mini",
        model_limits={"RPM": 500, "TPM": 200_000},
        estimated_tokens=2_000,
        job_id="run-job",
        retry_policy=RetryPolicy(
            max_attempts=5,
            initial_delay_seconds=1.0,
            max_delay_seconds=32.0,
            exp_base=2.0,
        ),
        operation=call_provider,
        get_actual_tokens=lambda response: int(response["total_tokens"]),
    )

    print(result.value["text"], result.attempts, result.waited_seconds)


asyncio.run(main())
```

### 4. Status lookup while queued

```python
status = await limiter.get_job_status("job-42")
print(
    status.state,
    status.queue_position,
    status.waited_seconds,
    status.running_jobs_in_family,
    status.adaptive_multiplier,
)
```

### 5. Convenience methods

If you do not want to call `release()` directly, you can use `complete_job()` and `fail_job()`.

```python
try:
    permit = await limiter.wait(
        model_family="gpt-5-mini",
        model_limits={"RPM": 500, "TPM": 200_000},
        estimated_tokens=1_500,
        job_id="convenience-job",
    )
    await limiter.complete_job(permit.job_id, actual_tokens=1_320)
except Exception as exc:
    await limiter.fail_job(
        "convenience-job",
        message=str(exc),
        actual_tokens=1_500,
        rate_limited="429" in str(exc),
    )
```

### 5. Redis backend

```python
import asyncio

from model_rate_semaphore import RateSemaphore


async def main() -> None:
    limiter = RateSemaphore.redis_from_url(
        "redis://localhost:6379/0",
        namespace="openai-shaper",
    )
    try:
        permit = await limiter.wait(
            model_family="gpt-5-mini",
            model_limits={"RPM": 500, "TPM": 200_000},
            estimated_tokens=3_000,
            job_id="redis-job-42",
        )
        await limiter.release(permit.job_id, actual_tokens=2_750)
    finally:
        await limiter.aclose()


asyncio.run(main())
```

### 6. Timeout handling

```python
from model_rate_semaphore import AcquireTimeoutError

try:
    await limiter.wait(
        model_family="gpt-5-mini",
        model_limits={"RPM": 500, "TPM": 200_000},
        estimated_tokens=3_500,
        timeout=2.0,
        job_id="timeout-job",
    )
except AcquireTimeoutError:
    status = await limiter.get_job_status("timeout-job")
    print(status.state, status.failure_message)
```

## Limits object

You can pass either a `ModelLimits` instance or a mapping.

`RPM`, `TPM`, and `RPD` are each optional. If a field is omitted or set to `None`, that dimension is disabled and the limiter does not track or charge usage for it.

Supported mapping keys:

- `RPM` or `rpm`
- `TPM` or `tpm`
- `RPD` or `rpd`
- `burst_seconds`
- `idle_ttl_seconds`
- `utilization_fraction`
- `adaptive_limit_range_fraction`
- `adaptive_adjustment_step_fraction`
- `slow_job_ratio_threshold`
- `slow_job_penalty_count`
- `recovery_job_count`

Example:

```python
limits = {
    "RPM": 500,
    "TPM": 200_000,
    "RPD": 50_000,
    "burst_seconds": 0.0,
    "idle_ttl_seconds": 300.0,
    "utilization_fraction": 0.95,
    "adaptive_limit_range_fraction": 0.2,
    "adaptive_adjustment_step_fraction": 0.05,
    "slow_job_ratio_threshold": 0.6,
    "slow_job_penalty_count": 3,
    "recovery_job_count": 5,
}
```

What each knob does:

- `RPM`: request budget per minute
- `TPM`: token budget per minute
- `RPD`: request budget per UTC day for one `model_name`; once exhausted, new admissions for that model fail fast until the next day
- `burst_seconds`: how much short-term credit the shaper may use before forcing wait time; keep this at `0.0` for the steadiest and cheapest production behavior unless you explicitly need short bursts
- `idle_ttl_seconds`: how long an inactive family may stay resident before cleanup
- `utilization_fraction`: reserve headroom below the raw provider limit
- `adaptive_limit_range_fraction`: how far the adaptive multiplier may move below the ceiling
- `adaptive_adjustment_step_fraction`: step size for adaptive slow-down and recovery
- `slow_job_ratio_threshold`: how much slower than baseline a job must be to count as degraded
- `slow_job_penalty_count`: degraded jobs needed before the family is slowed down
- `recovery_job_count`: healthy jobs needed before the family recovers toward the ceiling

Examples of disabled dimensions:

```python
token_only_limits = {"RPM": None, "TPM": 200_000}
request_only_limits = {"RPM": 500, "TPM": None}
fully_open_limits = {"RPM": None, "TPM": None, "RPD": None}
```

## Statistics

Both backends maintain aggregate and per-family statistics.

```python
stats = await limiter.get_statistics()

print(
    stats.submitted_jobs,
    stats.completed_jobs,
    stats.failed_jobs,
    stats.average_wait_seconds,
    stats.average_running_seconds,
)

for family in stats.families:
    print(
        family.model_family,
        family.queued_jobs,
        family.running_jobs,
        family.completed_jobs,
        family.failed_jobs,
        family.rate_limited_jobs,
    )
```

The snapshot includes:

- current queued jobs
- current running jobs
- cumulative submitted jobs
- cumulative admitted jobs
- cumulative finished-running jobs
- cumulative completed jobs
- cumulative failed jobs
- cumulative rate-limited jobs
- total and average wait time
- total and average time spent inside the semaphore

## Observability helpers

### Prometheus export

```python
import asyncio

from model_rate_semaphore import PrometheusStatisticsExporter, RateSemaphore


async def main() -> None:
    limiter = RateSemaphore.redis_from_url("redis://localhost:6379/0")
    exporter = PrometheusStatisticsExporter()
    exporter.start_http_server(8000)

    await exporter.run(limiter, interval_seconds=5.0)


asyncio.run(main())
```

The exporter publishes global gauges under `family="__all__"` and per-family gauges for queue depth, running jobs, submissions, completions, failures, rate-limited jobs, and average wait/runtime metrics.

### Structured logs and OTLP traces

```python
import logging

from model_rate_semaphore import (
    configure_otel_tracing,
    configure_structured_logging,
)


configure_structured_logging(
    service_name="my-worker",
    level="INFO",
    log_file_path="./logs/semaphore.log",
    job_event_log_mode="summary",
    job_event_summary_interval_seconds=1.0,
)
configure_otel_tracing(
    service_name="my-worker",
    endpoint="http://alloy:4317",
    sampling_ratio=0.05,
)

logger = logging.getLogger("model_rate_semaphore.demo")
logger.info("worker started", extra={"event": "worker.start"})
```

The public semaphore API emits structured events and tracing spans for:

- acquire attempts
- admissions
- releases
- status lookups

For high-throughput production services, do not leave both of these at maximum volume unless you actually need them. The practical defaults are:

- use `job_event_log_mode="summary"` so successful admissions and releases are emitted as passive summary windows instead of one log line per job
- use `job_event_log_mode="anomalies_only"` if you want only warnings and errors in logs while relying on Prometheus for normal throughput
- lower `sampling_ratio` below `1.0` so traces are representative instead of exhaustive
- keep Prometheus refresh intervals in seconds, not milliseconds
- if tracing is not configured, the semaphore hot path now short-circuits span work entirely

`job_event_log_mode` supports three values:

- `summary`: aggregate normal job traffic into one structured `semaphore.summary` event per backend and approximately per interval; failures and rate limits still log immediately
- `per_job`: emit one `INFO` log per successful admission and release, plus immediate anomaly logs
- `anomalies_only`: suppress normal job success logs and keep only warnings and errors

Summary logs are passive: no background timer runs, and the next incoming job flushes the previous window if the interval elapsed. A final flush also happens on process shutdown.

## Practical examples

The `examples/` directory contains runnable demos.

### `examples/in_memory_demo.py`

Local, process-only demo that shows:

- queued versus admitted jobs
- per-job wait time
- release-time token settlement
- adaptive multiplier reporting

Run it with:

```bash
python examples/in_memory_demo.py
```

### `examples/redis_demo.py`

Simple Redis-backed demo for shared shaping:

```bash
python examples/redis_demo.py
```

Optional environment variable:

- `REDIS_URL`

### `examples/production_service_main.py`

Production-oriented service skeleton that is wired to the local Grafana stack by default.

It shows:

- one global, process-local limiter runtime defined at module scope
- Redis-backed shaping for cross-worker coordination
- Prometheus metrics on a dedicated HTTP port
- structured JSON logs emitted to stdout by default for container log collection
- OTLP traces exported to Alloy and then Tempo
- a queue-plus-worker layout that is easier to lift into larger projects than the smaller demos

If you still want file-based logs for the local Grafana and Loki demo stack, set `LOG_FILE_PATH` explicitly. The bundled `docker-compose.yml` does that so Alloy can tail the shared demo log volume, but the example itself no longer requires file logging.

The limiter runtime itself is guarded by a thread lock so startup and shutdown stay idempotent even if multiple async entry points try to initialize it in the same process.

Run it directly with:

```bash
python examples/production_service_main.py
```

Useful environment variables:

- `REDIS_URL`
- `MRS_NAMESPACE`
- `METRICS_PORT`
- `PROMETHEUS_REFRESH_SECONDS`
- `OTLP_GRPC_ENDPOINT`
- `JOB_EVENT_LOG_MODE`
- `JOB_EVENT_SUMMARY_INTERVAL_SECONDS`
- `LOG_FILE_PATH` if you explicitly want a mirrored rotating log file in addition to stdout
- `SERVICE_WORKERS`
- `SERVICE_QUEUE_MAX_SIZE`
- `OPENAI_MODEL_FAMILY`
- `OPENAI_RPM`
- `OPENAI_TPM`
- `OPENAI_UTILIZATION_FRACTION`
- `OPENAI_MAX_CONCURRENCY_FRACTION`
- `GEMINI_MODEL_FAMILY`
- `GEMINI_RPM` or `GOOGLE_RPM`
- `GEMINI_TPM` or `GOOGLE_TPM`
- `GEMINI_UTILIZATION_FRACTION`
- `GEMINI_MAX_CONCURRENCY_FRACTION`

### `examples/env_multi_family_benchmark.py`

Practical synthetic benchmark that auto-loads `.env` if present and uses the models it finds there.

It looks for, in order:

- `BENCHMARK_MODELS` as a comma-separated override
- `OPENAI_DEFAULT_MODEL`
- `GOOGLE_DEFAULT_MODEL`

It caps total requests at 100, runs a mixed-family workload, logs every submission, admission, and completion, and prints final semaphore statistics.

Useful environment variables:

- `TOTAL_REQUESTS`
- `REDIS_URL`
- `OPENAI_RPM`
- `OPENAI_TPM`
- `GOOGLE_RPM`
- `GOOGLE_TPM`
- `DEFAULT_RPM`
- `DEFAULT_TPM`
- `UTILIZATION_FRACTION`
- `ADAPTIVE_LIMIT_RANGE_FRACTION`
- `ADAPTIVE_ADJUSTMENT_STEP_FRACTION`
- `BURST_SECONDS`

Run it with:

```bash
python examples/env_multi_family_benchmark.py
```

What it logs:

- submission time per synthetic call
- admission wait time
- simulated runtime
- simulated failures and simulated rate limits
- total elapsed wall time
- throughput
- per-family average wait and runtime

### `examples/openai_parallel_shaped.py`

Live example that uses the OpenAI Responses API, auto-loads `.env` if present, and prints per-request and final summary logs.

It resolves the model in this order:

- `OPENAI_MODEL`
- `OPENAI_DEFAULT_MODEL`
- fallback `gpt-5-nano`

If the model name has an `openai:` prefix, the script strips it before calling the OpenAI SDK while still letting you keep provider-prefixed names in your env files.

Useful environment variables:

- `OPENAI_API_KEY`
- `OPENAI_MODEL`
- `OPENAI_DEFAULT_MODEL`
- `OPENAI_MODEL_FAMILY`
- `OPENAI_PROMPT`
- `TOTAL_REQUESTS`
- `MAX_OUTPUT_TOKENS`
- `OPENAI_RPM`
- `OPENAI_TPM`
- `OPENAI_MAX_CONCURRENCY_FRACTION`
- `OPENAI_UTILIZATION_FRACTION`
- `OPENAI_REQUEST_OVERHEAD_TOKENS`
- `OPENAI_PROMPT_ESTIMATE_MULTIPLIER`
- `REDIS_URL`

The example uses a conservative token estimate before admission: prompt tokens are counted with `tiktoken` when available, otherwise a heuristic fallback is used, then output budget and fixed overhead are added on top. By default it also shapes at `90%` of the configured OpenAI limit and sets `max_concurrency` to `ceil(RPM * 0.1)`.

The OpenAI examples use the library retry runner with `RetryPolicy(max_attempts=5, initial_delay_seconds=1.0, max_delay_seconds=32.0, exp_base=2.0)`. The library retries timeout, connection or transport, `429`, and `5xx` provider failures by default, while leaving malformed or other non-retryable `4xx` requests as immediate failures.

When the provider returns a rate-limit response, `run()` also honors `retry-after`, `retry-after-ms`, and OpenAI reset headers such as `x-ratelimit-reset-requests` and `x-ratelimit-reset-tokens`.

Run it with:

```bash
python examples/openai_parallel_shaped.py
```

What it prints:

- request submission logs
- admission wait time per request
- runtime per provider call
- actual token totals when the API reports usage
- final limiter statistics and elapsed wall time

### `examples/gemini_parallel_shaped.py`

Live example that uses the Google GenAI SDK, auto-loads `.env` if present, and prints per-request and final summary logs.

Useful environment variables:

- `GOOGLE_API_KEY`
- `GOOGLE_GENAI_USE_VERTEXAI`
- `GEMINI_MODEL`
- `GOOGLE_DEFAULT_MODEL`
- `GEMINI_MODEL_FAMILY`
- `GEMINI_PROMPT`
- `TOTAL_REQUESTS`
- `MAX_OUTPUT_TOKENS`
- `GEMINI_RPM` or `GOOGLE_RPM`
- `GEMINI_TPM` or `GOOGLE_TPM`
- `GEMINI_MAX_CONCURRENCY_FRACTION`
- `GEMINI_UTILIZATION_FRACTION`
- `GEMINI_REQUEST_OVERHEAD_TOKENS`
- `GEMINI_PROMPT_ESTIMATE_MULTIPLIER`
- `REDIS_URL`

The Gemini example uses a conservative heuristic for prompt tokens, adds fixed request overhead, and by default shapes at `90%` of the configured Gemini or Google quota while setting `max_concurrency` to `ceil(RPM * 0.1)`.

The Gemini examples also use the library retry runner with `RetryPolicy(max_attempts=5, initial_delay_seconds=1.0, max_delay_seconds=32.0, exp_base=2.0)`. SDK retries are pinned to a single attempt so the retry behavior stays centralized in this library.

Run it with:

```bash
python examples/gemini_parallel_shaped.py
```

What it prints:

- request submission logs
- admission wait time per request
- runtime per provider call
- actual token totals when the API reports usage
- final limiter statistics and elapsed wall time

### Production worker templates

If you want smaller examples closer to how a service worker would call the limiter in production, see:

- `examples/openai_production_worker.py`
- `examples/gemini_production_worker.py`

These examples are intentionally narrower than the parallel demos:

- Redis is required instead of silently falling back to in-memory shaping
- the examples use `limiter.run(...)` so acquire, settle, and retry behavior stays in the library
- successful calls settle actual tokens through `get_actual_tokens`
- failed attempts feed rate-limit feedback back into the family before any retry or final failure

## Operational notes

- The in-memory coordinator is process-local and thread-safe. It reaps unreleased running jobs after `active_job_ttl_seconds`, so keep that setting above the longest expected `wait()` to `release()` duration.
- The Redis coordinator is for shared shaping across multiple workers or containers, and it is the recommended production backend when you need crash-tolerant stale-job cleanup.
- The Redis backend uses position-aware polling so deep queues do not hammer Redis with 20 polls per second per waiting job.
- Redis statistics snapshots use a family registry plus a short local cache to avoid repeated keyspace scans and redundant refresh traffic.
- Structured logging defaults are production-oriented: anomaly logs are immediate, while normal job traffic can be summarized without background tasks or extra Redis communication.
- FIFO ordering is enforced independently per model family.
- Families with different names do not share a queue.
- Both backends reject conflicting limits for an active model family instead of silently mixing schedulers.
- Both backends keep finished jobs for a TTL window so status remains queryable after completion.
- Cancelling a waiting acquire now fails that job and frees its queue slot immediately instead of relying on TTL expiry.
- Cancelling a task inside `async with limiter.acquire(...)` now still releases the running slot before the cancellation propagates.
- `wait()` returns a running job and expects an explicit `release()` when the call finishes.
- Exiting the async context auto-releases the job if you do not release it manually, and it is the safest production pattern when worker tasks may be cancelled.
- Rate-limited releases penalize only the affected family.
- Adaptive recovery is clamped at the provider ceiling and never overshoots it.
- If you need strict distributed concurrency caps in addition to RPM/TPM shaping, layer that separately.

## Docker and Grafana stack

`docker-compose.yml` includes:

- Redis
- a demo workload that emits Prometheus metrics, structured JSON logs, and OTLP traces
- a production-style service example with a global limiter runtime and the same observability wiring
- Prometheus
- Loki
- Tempo
- Alloy as the log shipper and OTLP collector
- Grafana with provisioned datasources and dashboard

Bring the stack up with:

```bash
docker compose up --build
```

Useful endpoints:

- Grafana: `http://localhost:3000`
- Prometheus: `http://localhost:9090`
- Demo metrics: `http://localhost:8000/metrics`
- Production example metrics: `http://localhost:8001/metrics`
- Loki: `http://localhost:3100`
- Tempo: `http://localhost:3200`
- Alloy UI and metrics: `http://localhost:12345`

If you want to send OTLP telemetry from outside Docker into the local stack, use Alloy:

- OTLP gRPC: `http://localhost:4317`
- OTLP HTTP: `http://localhost:4318`

The Grafana dashboard is intended for local testing and inspection. The limiter runtime itself remains usable without the compose stack.

## Development

Run tests:

```bash
python -m pytest
```

Run lint and typing:

```bash
python -m ruff check .
python -m mypy
```

## Repository layout

- `src/model_rate_semaphore/in_memory.py`: thread-safe in-process coordinator
- `src/model_rate_semaphore/redis_backend.py`: distributed Redis coordinator
- `src/model_rate_semaphore/observability.py`: Prometheus exporter plus logging/tracing helpers
- `src/model_rate_semaphore/shaper.py`: core pacing logic
- `examples/in_memory_demo.py`: local demo
- `examples/redis_demo.py`: Redis demo
- `examples/env_multi_family_benchmark.py`: env-driven benchmark up to 100 total calls
- `examples/openai_parallel_shaped.py`: live OpenAI example with timing and statistics logs
- `examples/production_service_main.py`: production-style global limiter runtime with metrics, logs, and traces
- `examples/observability_demo.py`: Redis-backed metrics/logs/traces demo for the compose stack
