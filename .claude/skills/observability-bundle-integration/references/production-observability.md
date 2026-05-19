# Production Observability Guide

## Main surfaces

- `RetryObservability`
- `RetryLogPolicy.production()`
- `PrometheusRetryMetrics`
- `TempoSpanRecorder` or `maybe_tempo_span_recorder()`
- `LokiJsonFormatter`
- `RetryProgressCallback`

## Repo anchors

- Observability types: `src/essential_rate_limiter/retry_observability.py`
- Retry executor integration points: `src/essential_rate_limiter/retry.py`
- Host integration examples: `README.md`
- Cookbook examples: `cookbook/retry_observability_examples.md`

## Production defaults

- metrics: on when dashboards need them
- spans: on when distributed tracing is already present
- logs: production policy by default, verbose only for active debugging
- progress: callback or stream events for app-facing status

## Log-volume rule of thumb

- keep metrics and traces rich
- keep logs sparse and operationally meaningful
- never rely on retry logs as the only frontend progress surface
