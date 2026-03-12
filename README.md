# Adaptive Rate Limiter

Adaptive Rate Limiter is a production-focused Python library for distributed API throttling. It learns provider limits from headers when they exist, falls back to AIMD discovery when they do not, and exposes optional telemetry without making observability dependencies mandatory.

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

pip install .[dev]
pytest

GitHub Actions runs the same validation before publish-oriented changes are merged:

- editable install with dev dependencies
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

