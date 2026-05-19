---
name: report-completion-feedback
description: 'Report CompletionFeedback correctly after provider work. Use when reconciling reserved tokens against real usage, feeding adaptive service-time learning, or deciding between total_tokens, output_tokens, elapsed_seconds, and completion status.'
---

# Report Completion Feedback

## When to Use

- The provider exposes actual token usage or duration.
- Fixed TPM enforcement should reconcile reserved debt against real usage.
- Adaptive mode needs accurate completion signals.

## Procedure

1. Call `lease.complete()` when the provider returns successfully.
2. Pass `CompletionFeedback(total_tokens=...)` whenever actual total usage is available.
3. Let the lease infer elapsed time unless the integration already owns a better timing value.
4. Treat `output_tokens` as optional extra signal, not the primary throughput input.
5. Keep completion status aligned with the real provider outcome.

## References

- [Completion feedback guide](./references/completion-feedback-guide.md)
