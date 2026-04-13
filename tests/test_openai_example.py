from __future__ import annotations

import importlib.util
import sys
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path
from types import ModuleType

import model_rate_semaphore.retry as retry_helpers


def _load_openai_example_module():
    module_path = Path(__file__).resolve().parents[1] / "examples" / "openai_parallel_shaped.py"
    module_name = "openai_parallel_shaped_test"
    if str(module_path.parent) not in sys.path:
        sys.path.insert(0, str(module_path.parent))

    stub_openai = ModuleType("openai")

    class AsyncOpenAI:  # pragma: no cover - import stub only
        pass

    stub_openai.AsyncOpenAI = AsyncOpenAI
    original_openai = sys.modules.get("openai")
    sys.modules["openai"] = stub_openai

    try:
        spec = importlib.util.spec_from_file_location(module_name, module_path)
        assert spec is not None
        assert spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        sys.modules.pop(module_name, None)
        if original_openai is None:
            sys.modules.pop("openai", None)
        else:
            sys.modules["openai"] = original_openai


class _FakeResponse:
    def __init__(self, headers: dict[str, str]) -> None:
        self.headers = headers


class _FakeOpenAIError(Exception):
    def __init__(
        self,
        *,
        headers: dict[str, str] | None = None,
        status_code: int | None = None,
    ) -> None:
        super().__init__("provider error")
        self.headers = headers
        self.response = None if headers is None else _FakeResponse(headers)
        self.status_code = status_code


def test_extract_retry_after_seconds_from_openai_retry_after_ms_header() -> None:
    module = _load_openai_example_module()
    exc = _FakeOpenAIError(headers={"retry-after-ms": "2500"})

    assert module._extract_retry_after_seconds(exc) == 2.5


def test_extract_retry_after_seconds_from_openai_reset_headers() -> None:
    module = _load_openai_example_module()
    exc = _FakeOpenAIError(
        headers={
            "x-ratelimit-reset-requests": "2.5s",
            "x-ratelimit-reset-tokens": "1500ms",
        }
    )

    assert module._extract_retry_after_seconds(exc) == 2.5


def test_extract_retry_after_seconds_from_openai_http_date_header(monkeypatch) -> None:
    module = _load_openai_example_module()
    now = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
    retry_at = now + timedelta(seconds=5)
    monkeypatch.setattr(retry_helpers, "_utcnow", lambda: now)
    exc = _FakeOpenAIError(headers={"retry-after": format_datetime(retry_at, usegmt=True)})

    assert module._extract_retry_after_seconds(exc) == 5.0


def test_openai_rate_limit_detection_uses_status_code() -> None:
    module = _load_openai_example_module()
    exc = _FakeOpenAIError(status_code=429)

    assert module._looks_rate_limited(exc) is True