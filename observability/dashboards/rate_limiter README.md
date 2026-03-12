# Rate Limiter Dashboard

The packaged dashboard is now shipped inside the Python distribution and can be used in two ways:

1. Export it to a JSON file with the installed CLI:

rate-limiter-grafana export --output ./rate-limiter-dashboard.json

2. Import it directly into Grafana through the HTTP API:

rate-limiter-grafana import --grafana-url https://grafana.example.com --api-token ... --prometheus-uid prom-main --loki-uid loki-main --tempo-uid tempo-main

If Loki or Tempo are not available, omit those UIDs. The import helper will drop panels that still point at unresolved datasource placeholders so the remaining dashboard is still valid.

## Datasources

- Prometheus is required.
- Loki is optional.
- Tempo is optional.

## Telemetry Assumptions

The logs panels expect structured JSON logs containing component=adaptive_rate_limiter.

The trace panels expect spans named like:

- rate_limiter.acquire
- rate_limiter.record_result
- rate_limiter.high_load
- rate_limiter.stall

The trace attributes expected by the dashboard are:

- rl.vendor
- rl.model

