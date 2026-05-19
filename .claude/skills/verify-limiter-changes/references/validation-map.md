# Validation Map

## Narrow test mapping

- limiter runtime and cleanup: `tests/test_limiter_runtime.py`
- monitoring and queue polling: `tests/test_monitoring.py`
- retry wrapper behavior: `tests/test_retry_executor.py`
- retry queue order: `tests/test_retry_requeue_order.py`
- public import surface: `tests/test_public_imports.py`
- Redis fixed and adaptive behavior: `tests/test_redis_limiter.py`
- queue-scale benchmark: `tests/test_queue_scale_benchmark.py`

## Other checks

- compile changed Python files with `python -m py_compile ...`
- re-run the skill frontmatter validator for `.claude/skills/*/SKILL.md`

## Rule

Prefer the smallest executable check that can falsify the current change.
