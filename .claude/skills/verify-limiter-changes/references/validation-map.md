# Validation Map

## Narrow test mapping

- limiter runtime and cleanup: `tests/test_limiter_runtime.py`
- monitoring and queue polling: `tests/test_monitoring.py`
- retry wrapper behavior: `tests/test_retry_executor.py`
- retry queue order: `tests/test_retry_requeue_order.py`
- fair queue / tenant admission: `tests/test_fair_queue.py`
- public import surface: `tests/test_public_imports.py`
- Redis fixed and adaptive behavior: `tests/test_redis_limiter.py`
- queue-scale benchmark (opt-in via `RUN_QUEUE_SCALE_BENCHMARK=1`): `tests/test_queue_scale_benchmark.py`

## Other checks

- compile changed Python files with `python -m py_compile ...`
- run `ruff check .` and `mypy` for changes under `src/essential_rate_limiter/`
- verify each `.claude/skills/*/SKILL.md` has frontmatter `name` matching its folder name and a non-empty `description`

## Rule

Prefer the smallest executable check that can falsify the current change.
