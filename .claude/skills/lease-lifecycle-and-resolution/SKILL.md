---
name: lease-lifecycle-and-resolution
description: 'Handle job_id, release(), complete(), and heartbeat-related resolution safely. Use when reusing job IDs, resolving jobs across models, debugging JobResolutionError or DuplicateJobError, or deciding when model= must be supplied for later lease operations.'
---

# Lease Lifecycle And Resolution

## When to Use

- Later cleanup calls need to find the correct job again.
- The same raw job ID may appear across models.
- Release, complete, or heartbeat behavior is ambiguous or failing closed.

## Procedure

1. Treat `job_id` as model-scoped unless you also preserve the model for later operations.
2. Supply `model=` on later release-style operations whenever ambiguity is possible.
3. Distinguish a genuinely missing job from a resolution ambiguity.
4. Keep duplicate-job handling explicit rather than silently overwriting state.

## References

- [Lease resolution guide](./references/lease-resolution-guide.md)
