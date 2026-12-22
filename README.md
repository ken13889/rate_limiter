# Essential Rate Limiter

`essential-rate-limiter` is an async, Redis-backed rate limiter for shared model or API capacity.

It can:

- coordinate rate limits across multiple workers with Redis
- enforce request, token, and daily budgets per model
- prioritize urgent work with `priority` and `standard` queue lanes
- admit fairly between owners with `tenant=` (round-robin across owners, FIFO within one)
- compute an exact queue ETA in Redis during admission
- reject work early when the computed queue ETA is above a configurable threshold
- expose cheap snapshot-based monitoring for UI polling without re-running full queue admission logic
- run in adaptive mode when you do not know the vendor's published limits yet
- expose queue estimates and monitoring data for each model

## Install

Requires Python 3.10+ and a Redis server.

The package is not yet published to PyPI. Install it directly from GitHub:

```bash
python -m pip install "git+https://github.com/ken13889/rate_limiter.git"
```

Or clone the repository and install locally:

```bash
git clone https://github.com/ken13889/rate_limiter.git
cd rate_limiter
python -m pip install .
```

Optional extras:

- `python -m pip install ".[observability]"` for Prometheus and OpenTelemetry support used by the retry wrapper.
- `python -m pip install ".[cookbook]"` for the live probe cookbook scripts.
- `python -m pip install ".[dev]"` for development and test tooling.

Import with underscores:

```python
from essential_rate_limiter import DistributedRateLimiter, ModelLimits
```

## Quick Start

Use fixed vendor limits when you know them.

```python
from essential_rate_limiter import DistributedRateLimiter, ModelBusyError, ModelLimits

limiter = DistributedRateLimiter.redis_from_url(
    "redis://localhost:6379/0",
    namespace="vendor-api",
)

limits = ModelLimits(rpm=600, tpm=120_000, rpd=10_000)

# `rpd` is enforced as a calendar-day quota that resets at midnight UTC.
# If the quota is exhausted, work can wait in queue until the reset if the ETA
# stays within your busy threshold; otherwise the limiter rejects it early.

# Input validation is strict at the Python boundary:
# - `rpm` and `tpm` must be finite values greater than zero when provided
# - `rpd` must be a positive integer when provided
# - `idle_ttl_seconds` must be finite and greater than zero

try:
    async with limiter.slot(
        model="gpt-5-mini",
        limits=limits,
        estimated_tokens=900,
        priority=False,
    ):
        response = await call_vendor()
except ModelBusyError as exc:
    print(f"retry later, ETA is about {exc.eta_seconds:.1f}s")
```

When the limiter owns its Redis client, close it cleanly on shutdown with
`await limiter.aclose()`. You can also use it as an async context manager:

```python
async with DistributedRateLimiter.redis_from_url("redis://localhost:6379/0") as limiter:
    ...
```

This lets pending error-path cleanup tasks finish before the Redis client closes.

## Wait Updates and Throughput

`acquire(..., on_wait=callback)` and `slot(..., on_wait=callback)` call your
synchronous callback on every existing wait poll, without another Redis round
trip. The callback receives a `QueueEstimate` with ETA, exact queue position, and
lane depths. Exceptions are isolated and logged by type; acquisition continues.

```python
wait_updates = []

async with limiter.slot(
    model="gpt-5-mini",
    limits=limits,
    estimated_tokens=900,
    tenant="hash-of-owner-id",
    on_wait=wait_updates.append,
):
    response = await call_vendor()
```

`ModelSnapshot.admitted_total` is a cumulative per-model admission counter. It is
incremented atomically in the admitting Redis path, survives idle state expiry,
and resets on namespace cleanup. Use differences between snapshots to compute
throughput.

## Fair admission between owners

Pass a stable, non-secret `tenant` to `acquire`, `slot`, `run`, `estimate`, or `stats`:

```python
lease = await limiter.acquire(
    model="gpt-5-mini",
    limits=limits,
    estimated_tokens=900,
    tenant="hash-of-owner-id",
    job_id="request-123",
)
```

Ordering is start-time fair queuing: jobs are round-robin between tenants and
first-in-first-out within one tenant, so an owner with ten queued requests does not
put a new owner eleventh. Omitting `tenant` gives one shared default tenant, which is
exactly first-in-first-out. Fairness is by request count; token or plan weighting is
out of scope. `retry_to_front` still goes ahead of everything in its lane, and the
priority lane is still served before the standard lane.

If your provider returns actual usage, prefer calling `lease.complete()` with
`CompletionFeedback(total_tokens=...)` so fixed TPM enforcement can reconcile
reserved token debt against real consumption.

If you prefer a helper that wraps acquisition and release for one coroutine, use `run()`:

```python
result = await limiter.run(
    model="gpt-5-mini",
    limits=limits,
    estimated_tokens=900,
    operation=call_vendor,
)
```

## Retry Wrapper

The main package also ships a retry wrapper that adds bounded retries, sanitized user-visible errors, and optional observability hooks.

Use it when you want provider calls to:

- retry transient transport and server failures
- retry provider `429` failures through the shared limiter gate instead of only sleeping locally
- stop retrying after either a maximum attempt count or a total retry time budget
- emit Prometheus metrics, Loki-friendly JSON logs, and Tempo spans when configured

```python
from essential_rate_limiter import (
    DistributedRateLimiter,
    ModelLimits,
    RateLimitedRequest,
    RateLimitedRetryExecutor,
    RetryPolicy,
)

limiter = DistributedRateLimiter.redis_from_url("redis://localhost:6379/0")
executor = RateLimitedRetryExecutor(
    limiter,
    retry_policy=RetryPolicy(max_attempts=4, max_elapsed_seconds=45.0),
)

request = RateLimitedRequest(
    provider_name="openai",
    operation_name="chat_completion",
    model="gpt-5-mini",
    limits=ModelLimits(rpm=600, tpm=120_000),
    estimated_tokens=1_200,
)

result = await executor.execute(
    client,
    call_provider,
    request=request,
)
```

Retry semantics:

- limiter pressure such as `ModelBusyError` and acquire timeouts are retried at the front of the queue, but caller-local busy-threshold rejections do not mutate shared Redis pacing for other callers
- provider `429` errors are requeued in normal queue order by default and rely on the shared Redis cooldown to hold admission across workers; repeated `429` completions inside one active cooldown window do not ratchet the shared penalty again
- permanent quota failures such as OpenAI `insufficient_quota` are classified as non-retryable provider errors instead of being retried like transient rate limits
- other retryable failures use the standard queue order and the normal local exponential backoff
- once the retry budget is exhausted, the wrapper raises a sanitized `RetryExhaustedError`
- streaming retries only happen before the first chunk is emitted

Provider-rate-limit backoff is configurable through `RedisLimiterSettings.rate_limit_backoff`.
`rate_limited` and `model_busy` retries are queue-managed: the retry wrapper applies
zero local retry delay and relies on the shared Redis cooldown and limiter queue.
Repeated `429` completions inside an active cooldown window do not raise the penalty,
and provider retry-after hints act as a floor on the shared penalty.
`RetryPolicy.rate_limit_local_delay_seconds` is currently inert in the executor path;
`RetryPolicy.rate_limit_retry_to_front` and `rate_limit_retry_to_front_max_requeues`
still control bounded front-of-queue requeues.

Observability surface:

- `PrometheusRetryMetrics` exposes counters, histograms, and inflight gauges for jobs, attempts, waits, and retry delays
- `LokiJsonFormatter` produces structured JSON logs that work well with Loki or Alloy ingestion
- `TempoSpanRecorder` emits OpenTelemetry spans when `opentelemetry-api` is installed
- `RetryObservability` bundles metrics, spans, logger, log policy, and a progress callback into one importable object that can be passed from a hosting web app
- `RetryLogPolicy.production()` is now the safe default: keep metrics and spans rich, but only log terminal/operationally important failures unless you opt into `RetryLogPolicy.verbose()` for debugging

Website integration example:

```python
from essential_rate_limiter import (
    PrometheusRetryMetrics,
    RateLimitedRetryExecutor,
    RetryLogPolicy,
    RetryObservability,
    maybe_tempo_span_recorder,
)

progress_events: list[object] = []

observability = RetryObservability(
    metrics=PrometheusRetryMetrics(registry=prometheus_registry),
    span_recorder=maybe_tempo_span_recorder(enabled=True),
    log_policy=RetryLogPolicy.production(),
    progress_callback=progress_events.append,
)

executor = RateLimitedRetryExecutor(
    limiter,
    observability=observability,
)
```

This library stays provider-neutral. If your platform already uses Grafana with Prometheus, Tempo, Alloy, or OpenMeter, pass the services or adapters you already own into `RetryObservability` instead of wiring another observability stack inside the library.

Streaming example:

```python
from essential_rate_limiter import (
    ModelLimits,
    RateLimitedRequest,
    RateLimitedRetryExecutor,
    RetryProgressEvent,
    RetryStreamChunk,
)

executor = RateLimitedRetryExecutor(limiter)
request = RateLimitedRequest(
    provider_name="openai",
    operation_name="stream_chat_completion",
    model="gpt-5-mini",
    limits=ModelLimits(rpm=600, tpm=120_000),
    estimated_tokens=1_200,
)

stream = await executor.execute_stream(
    client,
    stream_provider,
    request=request,
)

async for chunk in stream:
    print(chunk)
```

If you want UI-friendly backend progress without parsing logs, use `execute_stream_events()` instead:

```python
stream = await executor.execute_stream_events(
    client,
    stream_provider,
    request=request,
)

async for item in stream:
    if isinstance(item, RetryProgressEvent):
        print(item.stage, item.attempt_number, item.reason, item.queue_position, item.eta_seconds)
        continue

    if isinstance(item, RetryStreamChunk):
        print(item.chunk)
```

`execute_stream_events()` yields a small essential event set intended for UI status updates: job start, waiting for limiter capacity, attempt start, retry scheduling, queue deferral rescheduling, success, and terminal failure. These are transition-based events, not periodic polling. A normal one-attempt success emits four progress events. `waiting_for_capacity` events now include `queue_position` and `eta_seconds` before admission, while later success events keep exposing actual `wait_seconds` after admission.

If the provider fails before the first chunk, the wrapper can retry. If it fails after output has already started, the wrapper raises `StreamInterruptedError` instead of replaying a partially visible response.

If you stop consuming a stream early, close it explicitly with `await stream.aclose()` so the shared limiter slot is released promptly.

`execute_stream()` starts wrapper job accounting when iteration actually begins. Creating and then discarding or closing an unstarted stream does not open a job. Retry time budgeting also begins when iteration starts.

## Reject Long Queues Early

You can set a per-call or global queue wait threshold. If the script estimates that the job would start more than 5 minutes from now, it raises `ModelBusyError` immediately instead of leaving the job queued.

Timing inputs are validated before any Redis call is made: `busy_threshold_seconds`
must be finite and greater than zero, and `timeout` for `acquire()` must be finite
and greater than or equal to zero.

The retry wrapper also keeps explicit caller budgets authoritative. Setting a large
`busy_threshold_seconds` does not widen `acquire_timeout_seconds` or
`RetryPolicy.max_elapsed_seconds`.

```python
from essential_rate_limiter import DistributedRateLimiter, ModelBusyError, ModelLimits

limiter = DistributedRateLimiter.redis_from_url("redis://localhost:6379/0")
limits = ModelLimits(rpm=600, tpm=120_000)

try:
    await limiter.acquire(
        model="gpt-5-mini",
        limits=limits,
        estimated_tokens=900,
        busy_threshold_seconds=300,
    )
except ModelBusyError as exc:
    print(f"rejected because ETA is {exc.eta_seconds:.1f}s")
```

## Adaptive Mode

If you do not know the real quotas yet, construct `ModelLimits()` with no `rpm`, `tpm`, or `rpd`. The limiter will fall back to adaptive control for that model.

```python
from essential_rate_limiter import CompletionFeedback, DistributedRateLimiter, ModelLimits

limiter = DistributedRateLimiter.redis_from_url("redis://localhost:6379/0")
adaptive_limits = ModelLimits()

async with limiter.slot(
    model="openai/gpt-5-mini",
    limits=adaptive_limits,
    estimated_tokens=1_200,
) as lease:
    response = await call_vendor()
    await lease.complete(
        CompletionFeedback(output_tokens=response.output_tokens)
    )
```

Adaptive mode assumes the caller will report real completion feedback when possible.
For best results, call `lease.complete()` with actual `total_tokens` and let the
lease infer `elapsed_seconds`, or provide both explicitly. When `total_tokens`
is not available, adaptive mode falls back to the reserved `estimated_tokens`
for service-time learning so the scheduler stays dimensionally consistent with
how admission priced the job. `output_tokens` is still useful optional feedback,
but it is no longer the primary signal for throughput learning.

By default, adaptive mode now starts conservatively at about one request every
5 seconds and then raises throughput as it learns from completions. The learned
service-time model can drop below one second when the workload is genuinely
faster, with a hard floor of 100ms to avoid unstable over-admission from noisy
or near-zero samples. Clean completions can now accumulate across low-throughput
gaps, so an adaptive model that decays to its floor can still recover instead
of getting pinned indefinitely, and transient service-token spikes decay once
smaller workloads arrive again.

## Estimate Before Enqueueing

`estimate()` gives you queue depth and ETA without consuming capacity. Pass the same
`tenant` you will use for `acquire` so the reported position reflects the fair order.

```python
estimate = await limiter.estimate(
    model="gpt-5-mini",
    limits=limits,
    estimated_tokens=900,
    tenant="hash-of-owner-id",
)

print(estimate.queue_position)
print(estimate.eta_seconds)
print(estimate.priority_depth, estimate.standard_depth)
```

## Monitor Model Queues

Use `poll_model_queue_stats()` to watch queue health for one or more models.

Monitoring stats are optimized for polling: queue depths and next-free clocks come from Redis snapshots, and the reported ETA is an approximate UI-facing value. Exact queue admission and busy rejection still happen in the Lua acquire path.

Use `estimate()` when you need the exact dry-run admission result for one request. Use `stats()` or `collect_model_queue_stats()` when you need a cheaper snapshot-based monitoring read for dashboards, polling loops, or operator views.

`cleanup_model()` is a maintenance operation. It now returns the post-cleanup snapshot produced by the same Redis-side cleanup pass, so the reported queue depths and next-free clocks are consistent with that cleanup run rather than a later follow-up read.

For lease-resolution helpers, the policy is intentionally conservative:

- `release()` and `complete()` still return `False` for genuinely missing jobs
- `heartbeat()` still returns `False` when the target job is genuinely missing
- if you provide a model and the library cannot safely verify a mismatch, or Redis lookup fails during model resolution, the library raises `JobResolutionError` instead of silently degrading

```python
from essential_rate_limiter import (
    DistributedRateLimiter,
    JobResolutionError,
    ModelLimits,
    ModelQueueMonitorRequest,
    poll_model_queue_stats,
)

requests = [
    ModelQueueMonitorRequest(
        model="gpt-5-mini",
        limits=ModelLimits(rpm=600, tpm=120_000),
        estimated_tokens=900,
        warning_queue_length=20,
        warning_eta_seconds=60.0,
    )
]

async for stats_by_model in poll_model_queue_stats(
    limiter,
    requests,
    interval_seconds=2.0,
):
    stats = stats_by_model["gpt-5-mini"]
    print(stats.queue_length, stats.running_count, stats.eta_seconds)

estimate, snapshot = await limiter.stats(
    model="gpt-5-mini",
    limits=ModelLimits(rpm=600, tpm=120_000),
    estimated_tokens=900,
)

print(estimate.eta_seconds, snapshot.running_count)

cleanup_snapshot = await limiter.cleanup_model(
    model="gpt-5-mini",
    limits=ModelLimits(rpm=600, tpm=120_000),
)

print(cleanup_snapshot.priority_depth, cleanup_snapshot.running_count)

try:
    await limiter.release("job-id", model="gpt-5-mini")
except JobResolutionError:
    print("job resolution became ambiguous during release")
```

## Public Surface

The top-level `essential_rate_limiter` package exports:

- Limiter and configuration: `DistributedRateLimiter`, `ModelLimits`, `RedisLimiterSettings`, `RateLimitBackoffSettings`, `AdaptivePolicySettings`
- Errors: `RateLimiterError`, `AcquireTimeoutError`, `ModelBusyError`, `JobResolutionError`, `DuplicateJobError`, `LeaseLostError`, `LeaseNotFoundError`, `CleanupFailureError`, `ConfigurationMismatchError`, `CoordinationStateLostError`
- Types and monitoring: `CompletionFeedback`, `CompletionStatus`, `ErrorClassification`, `LeaseInfo`, `QueuePriority`, `QueueEstimate`, `ModelSnapshot`, `ModelQueueStats`, `ModelQueueMonitorRequest`, `ModelQueueEstimateRequest`, `ModelQueueEstimate`, `ModelQueueWarning`, `QueueWarningKind`, `collect_model_queue_stats()`, `poll_model_queue_stats()`
- Retry wrapper: `RateLimitedRetryExecutor`, `RateLimitedRequest`, `RetryPolicy`, `RetryDecision`, `AttemptContext`, `RetryExhaustedError`, `StreamInterruptedError`, `UserVisibleError`, `default_exception_classifier`, `default_exception_feedback`, `default_result_feedback`
- Streaming and observability: `RetryObservability`, `RetryLogPolicy`, `RetryProgressCallback`, `RetryProgressEvent`, `RetryProgressStage`, `RetryStreamChunk`, `PrometheusRetryMetrics`, `LokiJsonFormatter`, `TempoSpanRecorder`, `maybe_tempo_span_recorder`, `NoOpRetryMetrics`, `NoOpSpanRecorder`

## Notes

- The package name is `essential-rate-limiter`, but the import name is `essential_rate_limiter`.
- Redis is the distributed coordination backend.
- The default busy threshold is 30 minutes, configurable through `RedisLimiterSettings`.
- The retry wrapper is part of the main `essential_rate_limiter` import surface.
- `job_id` deduplication is scoped per model. If you intentionally reuse the same raw `job_id` across multiple models, pass `model=` to later release-style operations because model-less resolution becomes ambiguous.

## Cookbook

The cookbook now includes:

- `cookbook/retry_observability_examples.md` for copy-paste examples covering `RetryObservability`, `RetryLogPolicy`, executor-level and per-call progress callbacks, `execute_stream()`, `execute_stream_events()`, and SSE/WebSocket bridging.
- `cookbook/live_openai_stream_retry_probe.py` for a live `.env`-driven OpenAI streaming probe that prints structured progress events and streamed text.
- the other live probe scripts under `cookbook/` for provider-specific burst, retry, and header diagnostics.

The live probes require the `cookbook` extra because they use `httpx` for direct provider HTTP calls:

```bash
python -m pip install .[cookbook]
```

For a bounded local Redis queue-scale benchmark, there is also an opt-in pytest probe that seeds a queue instead of waiting for all queued work to drain:

```bash
$env:RUN_QUEUE_SCALE_BENCHMARK = "1"
$env:QUEUE_SCALE_BENCHMARK_SIZE = "1000"
$env:QUEUE_SCALE_BENCHMARK_TIMEOUT_SECONDS = "55"
pytest -q tests/test_queue_scale_benchmark.py
```

It measures the fixed-limit and adaptive hot paths at the requested queue depth and exits within the configured timeout budget.

## Development

Install the development extras and run the unit tests from the repository root:

```bash
python -m pip install -e ".[dev]"
pytest
```

Useful checks:

```bash
ruff check .
mypy
```

The live probes under `cookbook/` and live tests require provider credentials in
a local `.env` file, which is gitignored. Add only the variables you need, such
as `OPENAI_API_KEY`, `GOOGLE_API_KEY`, or `OPENROUTER_API_KEY`, and never commit
real keys.

## License

MIT
