---
name: handle-stream-interruption
description: 'Handle streaming retry boundaries and StreamInterruptedError correctly. Use when a provider fails after the first chunk, a client stops consuming early, or a stream must be closed promptly to release shared limiter capacity.'
---

# Handle Stream Interruption

## When to Use

- A streaming provider fails after output has already started.
- The client disconnects or stops reading early.
- Stream cleanup semantics matter for limiter slot release.

## Procedure

1. Expect retries only before the first emitted chunk.
2. Treat failures after first output as interrupted streams, not replayable retries.
3. Call `await stream.aclose()` when the consumer stops early.
4. Remember that creating and discarding an unstarted stream does not begin job accounting.

## References

- [Stream interruption guide](./references/stream-interruption-guide.md)
