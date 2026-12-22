# Live Probe Guide

## Main surfaces

- cookbook scripts under `cookbook/`
- opt-in live tests under `tests/`

## Repo anchors

- Cookbook overview: `README.md`
- OpenAI stream retry probe: `cookbook/live_openai_stream_retry_probe.py`
- Other provider probes: `cookbook/live_openai_retry_probe.py`, `cookbook/live_openai_gemini_retry_probe.py`, `cookbook/live_gemini_retry_probe.py`, `cookbook/live_header_burst_probe.py`, `cookbook/live_poem_burst_probe.py`
- Opt-in live tests: `tests/test_live_openai_rate_limiter.py`, `tests/test_live_openrouter_rate_limiter.py`, `tests/test_live_openai_google_retry_variants.py`

## Selection guide

- OpenAI streaming retry visibility: `live_openai_stream_retry_probe.py`
- OpenAI retry behavior: `live_openai_retry_probe.py`
- OpenAI plus Gemini retry comparison: `live_openai_gemini_retry_probe.py`
- Gemini-only retry behavior: `live_gemini_retry_probe.py`
- header burst diagnostics: `live_header_burst_probe.py`
- synthetic queue burst behavior (OpenAI or OpenRouter): `live_poem_burst_probe.py` (`--providers openai|openrouter`)

## Opt-in live tests

- `tests/test_live_openai_rate_limiter.py` requires `RUN_LIVE_OPENAI_LIMITER_TEST=1` and `OPENAI_API_KEY`
- `tests/test_live_openrouter_rate_limiter.py` requires `RUN_LIVE_OPENROUTER_LIMITER_TEST=1`, `OPENROUTER_API_KEY`, and `OPENROUTER_MODEL`
- `tests/test_live_openai_google_retry_variants.py` requires `RUN_LIVE_OPENAI_GOOGLE_RETRY_VARIANTS_TEST=1`, `OPENAI_API_KEY`, and `GOOGLE_API_KEY`
