---
name: fair-queue-tenants
description: 'Use per-owner fair admission with tenant= on acquire, slot, run, and fixed-limit estimate. Use when one owner must not starve another, or when queue position and ETA must reflect fair order rather than arrival order. Note that stats() accepts tenant but returns an arrival-order approximation.'
---

# Fair Queue Tenants

## When to Use

- One owner can enqueue many jobs and must not block another owner.
- You need round-robin between owners while keeping FIFO within one owner.
- You are reading queue position or ETA and need the fair-order answer.

## Procedure

1. Pass a stable, non-secret `tenant` string to `acquire`, `slot`, `run`, and
   `estimate` (fixed limits). `stats()` accepts `tenant` but ignores it and returns an
   arrival-order approximation; adaptive-mode `estimate()` also ignores it.
   `poll_queue_estimates()` / `ModelQueueEstimateRequest` have no tenant field.
   Omit `tenant` for one shared default tenant (the empty string).
2. Tenant tags are start-time fair queuing: `tag = max(V, last_tag[tenant]) + 1`
   per lane, and the sorted-set score is `tag * 2^24 + (seq % 2^24)`.
3. Do not use sensitive raw identifiers as the tenant. Hash them in your application.
4. `retry_to_front=True` still jumps ahead of everything in its lane and carries no
   tenant tag.
5. Priority still outranks standard; fairness only orders jobs within one lane.
6. Fairness is by request count. Token, plan, and weighted shares are out of scope.
