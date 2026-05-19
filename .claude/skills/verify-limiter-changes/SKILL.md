---
name: verify-limiter-changes
description: 'Run focused validation for limiter, retry, monitoring, and live-probe changes. Use when mapping edits to the narrowest relevant pytest target, py_compile check, or metadata validation step for this repository.'
---

# Verify Limiter Changes

## When to Use

- A code or skill change needs the narrowest relevant validation.
- You need a quick compile check before broader tests.
- Live-probe or metadata edits need targeted confirmation.

## Procedure

1. Choose the narrowest pytest target covering the edited surface.
2. Use `python -m py_compile` for touched Python files when a compile check is enough.
3. Re-run skill metadata validation after adding or renaming skills.
4. Use broader live tests only when the change actually touches billed or provider-specific behavior.

## References

- [Validation map](./references/validation-map.md)
