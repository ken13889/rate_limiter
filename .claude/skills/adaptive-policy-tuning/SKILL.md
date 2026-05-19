---
name: adaptive-policy-tuning
description: 'Tune AdaptivePolicySettings and adaptive limiter behavior. Use when ModelLimits() runs in adaptive mode, when throughput ramps too slowly or too aggressively, or when completion feedback and provider errors need to change learned pacing.'
---

# Adaptive Policy Tuning

## When to Use

- `ModelLimits()` is intentionally left empty for adaptive mode.
- The learned RPM is too conservative, too aggressive, or too sticky.
- Completion feedback quality is affecting queue ETA or pacing quality.

## Procedure

1. Confirm the model is truly adaptive and not misconfigured fixed limits.
2. Check whether real completion feedback is available and being passed consistently.
3. Tune `initial_rpm`, `min_rpm`, and `max_rpm` first.
4. Adjust window growth and slowdown factors only after confirming feedback quality.
5. Treat provider overload and caller errors differently when interpreting adaptive behavior.

## References

- [Feedback and tuning guide](./references/feedback-and-tuning.md)
