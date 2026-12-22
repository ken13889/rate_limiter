---
name: retry-exception-classification
description: 'Classify provider exceptions into RetryDecision outcomes. Use when adapting a provider SDK, debugging retryable versus non-retryable failures, mapping 429 or quota errors, or changing sanitized UserVisibleError behavior in the retry wrapper.'
---

# Retry Exception Classification

## When to Use

- A new provider SDK needs custom retry behavior.
- A 429, quota, network, or caller error is being classified incorrectly.
- Retryable behavior and user-facing error codes need to stay consistent.

## Procedure

1. Start from the observed exception type, status code, and response payload.
2. Check whether the failure is provider-transient, provider-overloaded, provider-permanent, caller, internal, or unknown/unclassified.
3. Confirm the resulting `RetryDecision` matches both retry behavior and sanitized user messaging.
4. Preserve provider retry-after hints when the provider exposes them.
5. Re-check queue order semantics after any classification change.

## References

- [Retry decision map](./references/decision-map.md)
