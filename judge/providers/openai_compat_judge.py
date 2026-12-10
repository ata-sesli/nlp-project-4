"""Judge through any OpenAI-compatible chat API, with the `openai` Python package:
Google AI Studio (Gemma 4 and Gemini models, free key), Groq, Cerebras, Mistral, OpenRouter, OpenAI, or a
local server (vLLM, llama.cpp). The key is read from an environment variable (Kaggle: Add-ons > Secrets), never from code.

- Temperature is NOT sent unless you pass --temperature (Google recommends the default for Gemini 3 models).
- Every request is independent: a new conversation each time (round 2 is a fresh session by design).
- Some models (for example Gemma on the Gemini API) reject JSON mode or a system prompt. When the server
  refuses a request with "bad request", we switch JSON mode off and then merge the system prompt into the
  user message, and remember that for the rest of the run. The final settings are logged.
"""
from __future__ import annotations

import os

from .base import Answer, Judge, QuotaExhausted

PRESETS = {
    # name: (base_url, api-key environment variable, default model)
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY", "gemma-4-31b-it"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "openai/gpt-oss-120b"),
    "cerebras": ("https://api.cerebras.ai/v1", "CEREBRAS_API_KEY", "gpt-oss-120b"),
    "mistral": ("https://api.mistral.ai/v1", "MISTRAL_API_KEY", ""),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", ""),
    "openai": (None, "OPENAI_API_KEY", ""),
    "local": ("http://localhost:8000/v1", "LOCAL_API_KEY", ""),
}


def default_rpm(preset: str, model: str) -> float:
    """Safe requests per minute for free tiers (check the real limits of YOUR key; pass --rpm to change)."""
    m = (model or "").lower()
    if preset == "gemini":
        if m.startswith("gemma"):
            return 10      # 30 RPM but only ~16K input tokens per minute; one judge prompt is ~1.5K tokens
        if "flash-lite" in m:
            return 14      # 15 RPM, ~500 requests per day
        return 4           # Flash: 5 RPM and only ~20 requests per day on the free tier
    return {"groq": 20, "cerebras": 20, "mistral": 20, "openrouter": 15, "openai": 60, "local": 0}.get(preset, 0)


class OpenAICompatJudge(Judge):
    provider = "openai-compatible"

    def __init__(self, preset: str = "gemini", model: str | None = None, base_url: str | None = None,
                 api_key_env: str | None = None, temperature: float | None = None,
                 reasoning_effort: str | None = None, max_tokens: int | None = None,
                 json_mode: str = "object", use_system: bool = True, max_retries: int = 4,
                 timeout: float = 180.0):
        import openai  # imported here so the other providers work without it

        p_url, p_env, p_model = PRESETS[preset]
        super().__init__(model or p_model)
        if not self.model:
            raise ValueError(f"provider '{preset}' needs --model")
        self.preset = preset
        self.base_url = base_url or p_url
        self.api_key_env = api_key_env or p_env
        key = os.environ.get(self.api_key_env)
        if not key and preset == "local":
            key = "not-needed"
        if not key:
            raise RuntimeError(f"Set the {self.api_key_env} environment variable (on Kaggle: Add-ons > Secrets).")
        self._openai = openai
        self.client = openai.OpenAI(api_key=key, base_url=self.base_url, max_retries=max_retries, timeout=timeout)
        self.temperature = temperature
        self.reasoning_effort = reasoning_effort
        self.max_tokens = max_tokens
        self.json_mode = json_mode      # "object" -> response_format json_object; "none" -> JSON asked in the prompt only
        self.use_system = use_system    # False -> system prompt merged into the user message

    def settings(self) -> dict:
        return {"provider": self.provider, "preset": self.preset, "base_url": self.base_url, "model": self.model,
                "temperature": self.temperature if self.temperature is not None else "provider default",
                "reasoning_effort": self.reasoning_effort or "provider default",
                "max_tokens": self.max_tokens or "provider default", "json_mode": self.json_mode,
                "system_prompt": "system message" if self.use_system else "merged into user message"}

    def _kwargs(self, system: str, user: str) -> dict:
        if self.use_system:
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        else:
            messages = [{"role": "user", "content": system + "\n\n" + user}]
        kw: dict = {"model": self.model, "messages": messages}
        if self.temperature is not None:
            kw["temperature"] = self.temperature
        if self.reasoning_effort:
            kw["reasoning_effort"] = self.reasoning_effort
        if self.max_tokens:
            kw["max_tokens"] = self.max_tokens
        if self.json_mode == "object":
            kw["response_format"] = {"type": "json_object"}
        return kw

    def ask(self, system: str, user: str, schema: dict) -> Answer:
        o = self._openai
        while True:
            try:
                resp = self.client.chat.completions.create(**self._kwargs(system, user))
                break
            except o.RateLimitError as e:          # the SDK already waited and retried
                raise QuotaExhausted(str(e)) from e
            except o.BadRequestError as e:
                if self.json_mode == "object":
                    self.json_mode = "none"        # e.g. "JSON mode is not enabled for this model"
                    continue
                if self.use_system:
                    self.use_system = False        # e.g. "Developer instruction is not enabled"
                    continue
                return Answer(error=f"bad_request: {e}")
            except o.APIStatusError as e:
                return Answer(error=f"api_status_{e.status_code}: {e}")
            except o.APIConnectionError as e:
                return Answer(error=f"connection: {e}")
        choice = resp.choices[0]
        usage = getattr(resp, "usage", None)
        return Answer(text=choice.message.content or "", model_served=getattr(resp, "model", "") or self.model,
                      request_id=getattr(resp, "id", None),
                      usage=usage.model_dump() if usage is not None and hasattr(usage, "model_dump") else {},
                      stop_reason=getattr(choice, "finish_reason", None))
