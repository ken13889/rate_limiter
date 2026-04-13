from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from google.genai import errors


def _load_gemini_example_module():
    module_path = Path(__file__).resolve().parents[1] / "examples" / "gemini_parallel_shaped.py"
    sys.path.insert(0, str(module_path.parent))
    spec = importlib.util.spec_from_file_location("gemini_parallel_shaped", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_extract_retry_after_seconds_from_gemini_error_headers() -> None:
    module = _load_gemini_example_module()

    class FakeResponse:
        def __init__(self) -> None:
            self.headers = {"retry-after-ms": "2500"}

    exc = errors.APIError(
        429,
        {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "quota"}},
        FakeResponse(),
    )

    assert module._extract_retry_after_seconds(exc) == 2.5


def test_extract_retry_after_seconds_from_gemini_retry_info() -> None:
    module = _load_gemini_example_module()

    exc = errors.APIError(
        429,
        {
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "message": "quota",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": "19s",
                    }
                ],
            }
        },
    )

    assert module._extract_retry_after_seconds(exc) == 19.0


def test_extract_retry_after_seconds_from_gemini_message_fallback() -> None:
    module = _load_gemini_example_module()

    exc = errors.APIError(
        429,
        {
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "message": "Resource exhausted, please retry in 3.75s.",
            }
        },
    )

    assert module._extract_retry_after_seconds(exc) == 3.75
