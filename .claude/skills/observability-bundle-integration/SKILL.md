---
name: observability-bundle-integration
description: 'Integrate RetryObservability with Prometheus, Tempo, Loki, Grafana, OpenMeter-adjacent stacks, and host-owned progress callbacks. Use when embedding this repo inside a website or service that already owns logging, metrics, tracing, and backend status transport.'
---

# Observability Bundle Integration

## When to Use

- A host application already owns Prometheus, tracing, or logging setup.
- Retry logs must stay production-safe and avoid noisy routine chatter.
- Metrics, spans, logs, and UI progress should be injected from the service boundary.

## Procedure

1. Start from `RetryObservability` as the integration boundary.
2. Keep production default on `RetryLogPolicy.production()` unless actively debugging.
3. Pass host-owned metrics, spans, logger, and progress callback into the executor.
4. Prefer metrics and traces for volume; keep logs focused on terminal or operationally important failures.
5. Use progress callbacks or `execute_stream_events()` for user-facing backend status.

## References

- [Production observability guide](./references/production-observability.md)
