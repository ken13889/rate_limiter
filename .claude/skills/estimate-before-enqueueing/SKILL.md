---
name: estimate-before-enqueueing
description: 'Use DistributedRateLimiter.estimate() for exact dry-run admission without consuming capacity. Trigger this when preflighting one request, showing queue position and ETA before enqueue, or comparing estimate() with cheaper snapshot-based monitoring.'
---

# Estimate Before Enqueueing

## When to Use

- One request needs an exact preflight ETA.
- A caller wants queue depth and position before deciding to enqueue.
- You need a precise dry-run instead of approximate dashboard stats.

## Procedure

1. Use `estimate()` for one-request preflight checks.
2. Pass the same `model`, `limits`, `estimated_tokens`, `priority`, `tenant`, and `busy_threshold_seconds` inputs you would use for real admission. Fair-order position requires fixed limits; adaptive-mode `estimate()` ignores `tenant` and reports arrival order.
3. Read queue position, ETA, and lane depths from the estimate result.
4. Use polling stats instead when the use case is ongoing monitoring rather than one-request admission.

## References

- [Estimate guide](./references/estimate-guide.md)
