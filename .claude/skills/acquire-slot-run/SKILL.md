---
name: acquire-slot-run
description: 'Choose between DistributedRateLimiter.acquire(), slot(), and run(). Use when wrapping one provider call, deciding who owns lease cleanup, or wiring estimated_tokens, priority, tenant, busy_threshold_seconds, timeout, and job_id for a single operation.'
---

# Acquire Slot Run

## When to Use

- A caller needs the right limiter primitive for one operation.
- The difference between manual lease control and helper-managed cleanup matters.
- You need to preserve provider errors while still releasing or completing leases correctly.

## Procedure

1. Inspect whether the call site needs direct access to a lease object.
2. Use `acquire()` if the caller must manage `complete()` or `release()` itself. Running leases are heartbeated automatically by the lease object; callers do not call `heartbeat()`.
3. Use `slot()` when `async with` ownership is the cleanest fit for one protected block.
4. Use `run()` when the whole task is a single awaited operation and helper-managed cleanup is sufficient.
5. Always confirm `estimated_tokens`, `priority`, `tenant`, and queue timing inputs are deliberate.
6. Pass a stable, non-secret `tenant` when multiple owners share a model queue so fair ordering is preserved.
7. Prefer reporting real completion feedback when the provider exposes actual token usage.

## References

- [Primitive selection guide](./references/primitive-selection.md)

## Queue wait callbacks

Pass `on_wait: Callable[[QueueEstimate], None]` to `acquire` or `slot` for live ETA,
position, and lane depths from existing wait polls. Keep callbacks synchronous and
short. Callback exceptions are logged by type and never interrupt admission.
