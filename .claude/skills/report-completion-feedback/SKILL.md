---
name: report-completion-feedback
description: 'Report CompletionFeedback correctly after provider work. Use when reconciling reserved tokens against real usage, feeding adaptive service-time learning, or deciding between total_tokens, output_tokens, elapsed_seconds, completion status, and error_classification.'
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
4. Treat `output_tokens` as optional metadata; it does not drive adaptive learning or fixed TPM reconciliation.
5. Keep completion status aligned with the real provider outcome. On failure set `error_classification` (`ErrorClassification.PROVIDER_*` for provider-caused failures so adaptive RPM reacts); omit it on success.
6. On rate-limit failures, set `rate_limit_retry_after_seconds` when the provider supplies a retry-after hint so shared backoff can honor it.

## References

- [Completion feedback guide](./references/completion-feedback-guide.md)
