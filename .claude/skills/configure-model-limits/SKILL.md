---
name: configure-model-limits
description: 'Set fixed ModelLimits correctly. Use when choosing rpm, tpm, rpd, idle_ttl_seconds, calendar-day quota behavior, or deciding whether a model should stay fixed-limit instead of adaptive.'
---

# Configure Model Limits

## When to Use

- Vendor quotas are known and should be enforced directly.
- A model needs request, token, or day budgets.
- You need to decide whether the model belongs in fixed mode or adaptive mode.

## Procedure

1. Use fixed `ModelLimits` whenever the provider publishes stable quotas you trust.
2. Set `rpm`, `tpm`, and `rpd` only when they are real limits for that model.
3. Treat `rpd` as a calendar-day quota that resets at midnight UTC.
4. Keep `idle_ttl_seconds` long enough to preserve useful pacing state without keeping dead models forever.
5. Switch to adaptive mode only when published limits are absent or clearly unreliable. Adaptive mode is selected only when `rpm`, `tpm`, and `rpd` are all `None`; setting any one limit selects fixed mode.

## References

- [Fixed limit guide](./references/fixed-limit-guide.md)
