# Queue Order Guide

## Main surfaces

- `priority` on limiter admission
- `retry_to_front` on `acquire()` and the retry wrapper (`slot()` and `run()` do not accept it)
- `RetryPolicy.rate_limit_retry_to_front`
- `RetryPolicy.rate_limit_retry_to_front_max_requeues`

## Repo anchors

- Limiter acquisition arguments: `src/essential_rate_limiter/limiter.py`
- Retry policy knobs: `src/essential_rate_limiter/retry.py`
- Requeue-order regression tests: `tests/test_retry_requeue_order.py`

## Practical guidance

- Priority lanes are for urgent business priority.
- Front-of-queue retry is a narrower tool for selected retry paths.
- Keep fairness explicit; do not silently upgrade routine work.
