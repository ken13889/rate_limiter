# Essential Rate Limiter Skills

This project-local skill pack lives under `.claude/skills/` and is designed as the complete current skill tree for this repository.

## Skill Tree

### Core limiter

- `configure-limiter-settings`
- `configure-model-limits`
- `acquire-slot-run`
- `report-completion-feedback`

### Queue admission

- `estimate-before-enqueueing`
- `reject-long-queues-early`
- `choose-queue-priority`
- `fair-queue-tenants`

### Lifecycle and safety

- `lease-lifecycle-and-resolution`
- `cleanup-and-shutdown`

### Adaptive mode

- `adaptive-policy-tuning`

### Queue introspection

- `poll-model-queue-stats`

### Rate-limit backoff

- `rate-limit-backoff-tuning`

### Retry wrapper

- `choose-retry-entrypoint`
- `retry-budget-tuning`
- `retry-exception-classification`

### Streaming retry

- `handle-stream-interruption`
- `stream-events-for-ui`

### Observability

- `observability-bundle-integration`

### Cookbook and operations

- `run-live-probes`

### Verification

- `verify-limiter-changes`

## Coverage Notes

- The pack is intentionally leaf-oriented so the model can load only the narrow procedure it needs.
- Reference files hold deeper repo anchors and operational notes so `SKILL.md` stays lightweight.
- If the repository grows new public features later, add new leaf skills instead of widening existing ones.


Queue wait callbacks (`on_wait`) and per-owner fair queueing (`tenant=`) are covered by
`acquire-slot-run` and `fair-queue-tenants`; cumulative admission throughput and
`adaptive_window_constrained_successes` are covered by `poll-model-queue-stats`.
