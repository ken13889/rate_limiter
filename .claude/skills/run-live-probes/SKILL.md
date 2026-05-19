---
name: run-live-probes
description: 'Run the cookbook live probes and bounded live tests safely. Use when validating real provider behavior with .env credentials, choosing which live probe fits OpenAI, Gemini, OpenRouter, or header burst scenarios, or collecting artifacts without widening scope.'
---

# Run Live Probes

## When to Use

- A real provider integration must be exercised end to end.
- You need a targeted cookbook probe instead of a broad billed test run.
- Artifact collection or scenario selection matters.

## Procedure

1. Prefer the narrowest cookbook probe that matches the provider and behavior under test.
2. Use the `cookbook` extra and `.env` inputs expected by the selected probe.
3. Keep artifact directories explicit when comparing runs.
4. Use opt-in live tests only when a pytest-shaped run is the right tool.

## References

- [Live probe guide](./references/live-probe-guide.md)
