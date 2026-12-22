---
name: poll-model-queue-stats
description: 'Use poll_model_queue_stats(), collect_model_queue_stats(), stats(), snapshot(), and estimate() to monitor queue health. Trigger this when building dashboards, UI polling loops, operator views, queue ETA displays, or warning thresholds for model queues.'
---

# Poll Model Queue Stats

## When to Use

- A UI needs queue length, ETA, running count, or next-free clocks.
- An operator dashboard needs periodic model health checks.
- You need to choose between exact dry-run admission and cheap monitoring reads.

## Procedure

1. Use `estimate()` for one-request exact dry-run admission.
2. Use `stats()` for a cheaper snapshot-based pair of estimate plus model snapshot. The estimate is approximate and ignores `tenant`.
3. Use `collect_model_queue_stats()` for one-shot monitoring across models.
4. Use `poll_model_queue_stats()` for repeated dashboard or UI polling.
5. Add warning thresholds only where an operator or frontend will act on them.

## References

- [Monitoring surfaces](./references/monitoring-surfaces.md)

## Throughput

`ModelSnapshot.admitted_total` is a monotonic per-model counter incremented inside
admission Lua. Compute throughput from two samples. Idle state expiry preserves
it; deleting the namespace resets it. `ModelQueueStats` and `ModelSnapshot` also
expose `adaptive_window_constrained_successes` for adaptive-mode visibility.
Waiter position updates are also available without extra reads through
`acquire(..., on_wait=callback)` and `slot`; `on_wait` fires only on wait polls
(not on immediate admission or busy refusal), and `run()` does not accept it.
