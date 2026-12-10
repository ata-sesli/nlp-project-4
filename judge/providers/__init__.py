"""make_judge(provider, model, ...) returns a judge object. Each provider lives in its own file.

provider: gemini (Google AI Studio: Gemma 4 or Gemini, free key) | groq | cerebras | mistral | openrouter
          | openai | local | anthropic | jev | mock
"""
from __future__ import annotations

from .base import QuotaExhausted  # noqa: F401  (re-exported for the scripts)

OPENAI_COMPAT = ("gemini", "groq", "cerebras", "mistral", "openrouter", "openai", "local")


def make_judge(provider: str, model: str | None = None, **opts):
    if provider == "mock":
        from .mock_judge import MockJudge
        return MockJudge(model or "mock-1", bias=float(opts.get("bias") or 0.0), oracle=opts.get("oracle"))
    if provider in OPENAI_COMPAT:
        from .openai_compat_judge import OpenAICompatJudge
        return OpenAICompatJudge(preset=provider, model=model, base_url=opts.get("base_url"),
                                 api_key_env=opts.get("api_key_env"), temperature=opts.get("temperature"),
                                 reasoning_effort=opts.get("reasoning_effort"), max_tokens=opts.get("max_tokens"),
                                 json_mode=opts.get("json_mode") or "object",
                                 use_system=not opts.get("no_system_prompt"))
    if provider == "anthropic":
        from .anthropic_judge import AnthropicJudge
        return AnthropicJudge(model or "claude-opus-5-5", effort=opts.get("effort") or "medium",
                              use_fallbacks=not opts.get("no_fallback"))
    if provider == "jev":
        from .jev_judge import JevJudge
        return JevJudge(model or "jev-1.13.0", threshold=float(opts.get("jev_threshold") or 0.5))
    raise ValueError(f"unknown provider {provider}")


def default_rpm(provider: str, model: str | None) -> float:
    if provider in OPENAI_COMPAT:
        from .openai_compat_judge import PRESETS, default_rpm as _rpm
        return _rpm(provider, model or PRESETS[provider][2])
    if provider == "anthropic":
        return 30
    return 0
