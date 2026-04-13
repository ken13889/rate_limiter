from __future__ import annotations

import math
import os
import sys
from functools import lru_cache
from pathlib import Path


def ensure_src_on_path() -> None:
    src_path = Path(__file__).resolve().parents[1] / "src"
    src_text = str(src_path)
    if src_text not in sys.path:
        sys.path.insert(0, src_text)


def load_dotenv_if_present() -> None:
    env_path = Path(__file__).resolve().parents[1] / ".env"
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        os.environ.setdefault(key, value)


def clamp_total_requests(value: int, *, upper_bound: int = 100) -> int:
    return max(1, min(upper_bound, value))


def strip_provider_prefix(model_name: str) -> str:
    prefix, separator, remainder = model_name.partition(":")
    if separator and prefix in {"openai", "google"}:
        return remainder
    return model_name


def estimate_text_tokens(text: str, *, chars_per_token: float = 4.0) -> int:
    if chars_per_token <= 0:
        raise ValueError("chars_per_token must be > 0")
    return max(1, math.ceil(len(text.strip() or " ") / chars_per_token))


@lru_cache(maxsize=1)
def _load_tiktoken_module() -> object | None:
    try:
        import tiktoken
    except ModuleNotFoundError:
        return None
    return tiktoken


def estimate_openai_prompt_tokens(prompt: str, *, model: str) -> int:
    tiktoken = _load_tiktoken_module()
    if tiktoken is None:
        return estimate_text_tokens(prompt, chars_per_token=4.0)

    try:
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        encoding = tiktoken.get_encoding("cl100k_base")
    return max(1, len(encoding.encode(prompt)))


def estimate_gemini_prompt_tokens(prompt: str) -> int:
    return estimate_text_tokens(prompt, chars_per_token=3.5)


def conservative_total_token_estimate(
    *,
    prompt_tokens: int,
    max_output_tokens: int,
    fixed_overhead_tokens: int,
    prompt_token_multiplier: float = 1.0,
) -> int:
    if prompt_tokens < 0:
        raise ValueError("prompt_tokens must be >= 0")
    if max_output_tokens < 0:
        raise ValueError("max_output_tokens must be >= 0")
    if fixed_overhead_tokens < 0:
        raise ValueError("fixed_overhead_tokens must be >= 0")
    if prompt_token_multiplier < 1.0:
        raise ValueError("prompt_token_multiplier must be >= 1.0")

    adjusted_prompt_tokens = math.ceil(prompt_tokens * prompt_token_multiplier)
    return max(1, adjusted_prompt_tokens + fixed_overhead_tokens + max_output_tokens)