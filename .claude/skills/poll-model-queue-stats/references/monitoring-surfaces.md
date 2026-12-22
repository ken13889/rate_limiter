# Monitoring Surfaces

## What each surface is for

- `estimate()`: exact queue position and ETA for one prospective request
- `stats()`: cheap snapshot-oriented monitoring read for one model
- `collect_model_queue_stats()`: one-shot multi-model monitoring aggregation
- `poll_model_queue_stats()`: repeated async iterator for dashboard loops
- `snapshot()`: low-level model clocks and counts

## Repo anchors

- Monitoring helpers: `src/essential_rate_limiter/monitoring.py`
- Queue monitoring types: `src/essential_rate_limiter/types.py`
- Monitoring examples: `README.md`
- Monitoring regression tests: `tests/test_monitoring.py`

## Guidance

- Prefer polling stats for UI dashboards; avoid exact `estimate()` in high-frequency loops.
- Use warning thresholds for queue length and ETA only when they affect visible status or paging.
- Keep polling intervals aligned with UX needs, not with curiosity.


## Throughput and adaptive visibility

`ModelSnapshot.admitted_total` is cumulative across idle expiry. Compare two snapshots for throughput. Counters reset only when the namespace is deleted.

`adaptive_window_constrained_successes` reports successes that waited for admission in the current adaptive window.
