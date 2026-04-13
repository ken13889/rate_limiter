from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_example_utils_module():
    module_path = Path(__file__).resolve().parents[1] / "examples" / "_example_utils.py"
    spec = importlib.util.spec_from_file_location("_example_utils", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_conservative_total_token_estimate_adds_headroom() -> None:
    module = _load_example_utils_module()

    estimate = module.conservative_total_token_estimate(
        prompt_tokens=120,
        max_output_tokens=400,
        fixed_overhead_tokens=64,
        prompt_token_multiplier=1.25,
    )

    assert estimate == 614


def test_estimate_text_tokens_never_returns_zero() -> None:
    module = _load_example_utils_module()

    assert module.estimate_text_tokens("") == 1
    assert module.estimate_gemini_prompt_tokens("hello world") >= 1


def test_openai_prompt_estimator_falls_back_without_tiktoken(monkeypatch) -> None:
    module = _load_example_utils_module()
    monkeypatch.setattr(module, "_load_tiktoken_module", lambda: None)

    estimate = module.estimate_openai_prompt_tokens("abcdefgh", model="gpt-5")

    assert estimate == 2