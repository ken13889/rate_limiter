# Adaptive Rate Limiter

Adaptive Rate Limiter is a production-focused Python library for distributed API throttling. It learns provider limits from OpenAI-style and IETF RateLimit response headers when they exist, falls back to AIMD discovery when they do not, and exposes optional telemetry without making observability dependencies mandatory.

The limiter now enforces throughput hierarchically: a shared vendor-wide cap is always learned and enforced, while stricter per-model caps are inferred only when fresh multi-model traffic shows that one model is being constrained more tightly than its peers. Sparse or stale cross-model activity is ignored for that inference path.

Header-driven and headerless providers are both supported. If a provider returns `x-ratelimit-*`, IETF `RateLimit-*`, or `Retry-After`, those signals are blended into the learned vendor cap. If it returns only successes and occasional `429` or quota-exhausted errors, the limiter falls back to AIMD discovery plus multiplicative backoff and the configured default cooldown.

The default runtime posture is conservative: invalid scope values raise immediately, and internal store errors fail closed unless you explicitly opt into fail-open behavior.

## Installation

Install from a local checkout:

pip install .

Install directly from a private Git repository:

pip install "git+ssh://git@github.com/your-org/adaptive-rate-limiter.git"

Optional extras:

pip install .[redis]
pip install .[telemetry]
pip install .[dev]

## Import and Use

```python
import asyncio

from rate_limiter import AdaptiveRateSemaphore, InMemoryStateStore, ScopePolicy, VendorPolicy


async def main() -> None:
    limiter = AdaptiveRateSemaphore(
        store=InMemoryStateStore(),
        fail_open_on_error=False,
        policies={
            "openai": VendorPolicy(
                base=ScopePolicy(
                    initial_request_rate=1.0,
                    max_request_rate=20.0,
                )
            )
        },
    )

    estimated_tokens = await limiter.acquire(
        vendor="openai",
        model="gpt-5",
        category="chat",
    )

    await limiter.record_result(
        vendor="openai",
        model="gpt-5",
        category="chat",
        estimated_tokens=estimated_tokens,
        actual_tokens=180,
        headers={
            "x-ratelimit-remaining-requests": "99",
            "x-ratelimit-reset-requests": "60s",
        },
        status_code=200,
    )


asyncio.run(main())
```

Telemetry is optional. If you do not pass a telemetry sink, the limiter uses a no-op sink and behaves exactly like a core-only rate limiter.

## OpenAI Client Example

If you want to use the limiter directly around the official OpenAI Python client, see [`examples/openai_async_client.py`](examples/openai_async_client.py).

The important integration details are:

- The limiter can tell you that a request is blocked and how long it has been waiting via `on_wait` / `on_stall` hooks.
- It does not expose a true queue position or FIFO queue length, because it schedules by learned scope state rather than maintaining an explicit request queue.
- Call `acquire()` before the API request.
- Use `client.responses.stream(...)` and print `response.output_text.delta` events as they arrive.
- Pass `actual_tokens` from the final streamed response so category estimates improve over time.
- On `APIStatusError`, forward `exc.response.headers` into `record_result()` so the limiter still learns from `429` responses.
- Disable OpenAI SDK retries (`max_retries=0`) if you want the limiter to learn from the first `429` instead of only seeing the SDK's final outcome.

The example also shows a terminal queue reporter that prints limiter status every 5 seconds while `acquire()` is blocked.

Minimal pattern:

```python
import openai
import sys
from openai import AsyncOpenAI

from rate_limiter import AdaptiveRateSemaphore, InMemoryStateStore


async def call_openai(client: AsyncOpenAI, limiter: AdaptiveRateSemaphore) -> str:
    estimated_tokens = await limiter.acquire(
        vendor="openai",
        model="gpt-5.2",
        category="responses",
    )

    try:
        async with client.responses.stream(
            model="gpt-5.2",
            input="Write a haiku about rate limiting.",
        ) as stream:
            async for event in stream:
                if event.type == "response.output_text.delta":
                    sys.stdout.write(event.delta)
                    sys.stdout.flush()
            response = await stream.get_final_response()
    except openai.APIStatusError as exc:
        await limiter.record_result(
            vendor="openai",
            model="gpt-5.2",
            category="responses",
            estimated_tokens=estimated_tokens,
            headers=dict(exc.response.headers),
            status_code=exc.status_code,
            error_message=str(exc),
        )
        raise

    await limiter.record_result(
        vendor="openai",
        model="gpt-5.2",
        category="responses",
        estimated_tokens=estimated_tokens,
        actual_tokens=response.usage.total_tokens if response.usage else None,
        status_code=200,
    )
    sys.stdout.write("\n")
    return response.output_text


client = AsyncOpenAI(max_retries=0)
limiter = AdaptiveRateSemaphore(store=InMemoryStateStore())
```

## Synthetic Benchmarking

The repository also includes a synthetic benchmark harness at [`benchmarks/run_synthetic_adaptive_growth.py`](benchmarks/run_synthetic_adaptive_growth.py).

It launches many fake requests across multiple vendor/model scopes, sleeps to simulate model runtime, records results back into the limiter, and writes CSV/JSON/PNG artifacts under `benchmark_results/`.

Useful runs:

```bash
python benchmarks/run_synthetic_adaptive_growth.py --requests-per-scope 50
python benchmarks/run_synthetic_adaptive_growth.py --requests-per-scope 100 --api-limit-per-window 50 --api-window-seconds 60
```

Notes:

- The benchmark is a repository tool, not part of the published package surface.
- PNG plots are generated when `matplotlib` is installed; CSV and JSON summaries are always written.
- `--api-limit-per-window` simulates an upstream sliding-window cap and records synthetic `429` feedback with `retry-after`.

## Operational Defaults

- Scope validation is strict by default. Empty or non-string vendor and model values raise instead of being silently folded into a shared bucket.
- Limiter state updates fail closed by default. Set `fail_open_on_error=True` only if bypassing throttling during backend failures is an explicit operational choice.
- When you use `RedisStateStore`, distributed timestamps come from Redis `TIME`, which keeps limiter scheduling aligned to the Redis server clock instead of each application host.

## Optional Telemetry

```python
import logging

from rate_limiter import AdaptiveRateSemaphore, build_telemetry_from_env


telemetry = build_telemetry_from_env(logger=logging.getLogger("rate_limiter.telemetry"))
limiter = AdaptiveRateSemaphore(store=..., telemetry=telemetry)
```

Supported telemetry extras:

- Prometheus metrics via prometheus-client
- Loki-friendly structured logs through your logger
- Tempo traces through opentelemetry-api

## Grafana Strategy

The package ships the dashboard JSON as package data and provides both Python helpers and a CLI.

Python helpers:

```python
from rate_limiter import get_packaged_dashboard_json
from rate_limiter.grafana import import_grafana_dashboard, write_grafana_dashboard

dashboard = get_packaged_dashboard_json()
write_grafana_dashboard("./rate-limiter-dashboard.json")

import_grafana_dashboard(
    grafana_url="https://grafana.example.com",
    api_token="...",
    prometheus_uid="prom-main",
    loki_uid="loki-main",
    tempo_uid="tempo-main",
)
```

CLI examples:

rate-limiter-grafana export --output ./rate-limiter-dashboard.json
rate-limiter-grafana import --grafana-url https://grafana.example.com --api-token ... --prometheus-uid prom-main --loki-uid loki-main --tempo-uid tempo-main

If Loki or Tempo are not available, the import helper drops panels that still point at unresolved datasource placeholders so the dashboard remains importable.

## Testing

Install dev dependencies and run the test suite:

python -m pip install -e .[dev]
python -m pytest

Use Python 3.11 or newer when running local validation.

GitHub Actions runs the same validation before publish-oriented changes are merged:

- editable install with dev dependencies
- ruff check
- pyright
- pytest
- source and wheel build via pyproject

## Package Surface

Primary imports:

- AdaptiveRateSemaphore
- ScopePolicy
- VendorPolicy
- InMemoryStateStore
- RedisStateStore
- PrometheusTelemetrySink
- build_telemetry_from_env

## License

MIT

