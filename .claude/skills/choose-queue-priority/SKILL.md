---
name: choose-queue-priority
description: 'Choose between standard, priority, and retry_to_front queue order. Use when urgent work needs faster admission, retries may requeue to the front, or fairness tradeoffs between callers must stay explicit.'
---

# Choose Queue Priority

## When to Use

- Some work should outrank normal traffic.
- Retry requeue order affects fairness or latency.
- You need to reason about `priority` versus `retry_to_front`.

## Procedure

1. Use `priority=True` only for truly urgent traffic.
2. Keep normal work on the standard lane by default.
3. Use `retry_to_front` only when retry ordering needs explicit bias.
4. Re-check whether provider rate-limit retries should use front-of-queue behavior or normal queue order.
5. Within a lane, ordering is per-tenant fair. Pass `tenant=` so one owner cannot
   fill the queue ahead of another; see `fair-queue-tenants`.

## References

- [Queue order guide](./references/queue-order-guide.md)
