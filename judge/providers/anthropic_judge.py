"""Judge with Claude through the official Anthropic Python SDK. Paid API: optional (council or comparison).

Credentials: `ant auth login` or the ANTHROPIC_API_KEY environment variable.
- Current Claude models do not accept temperature, so it is not sent; settings() logs "not supported".
- Thinking depth is set with output_config.effort; the answer is forced into the JSON schema with
  output_config.format.
- Server-side fallbacks are on by default: if Claude declines a request, the API re-runs it on another model.
  The model that answered is logged (model_served, fallback_used), so those items can be checked or re-run.
  Use --no-fallback for a strictly single-model run (a declined request then becomes "review").
"""
from __future__ import annotations

from .base import Answer, Judge, QuotaExhausted


class AnthropicJudge(Judge):
    provider = "anthropic"

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "medium", max_tokens: int = 16000,
                 use_fallbacks: bool = True):
        import anthropic

        super().__init__(model)
        self._anthropic = anthropic
        self.client = anthropic.Anthropic()
        self.effort = effort
        self.max_tokens = max_tokens
        self.use_fallbacks = use_fallbacks

    def settings(self) -> dict:
        return {"provider": self.provider, "model": self.model, "effort": self.effort,
                "max_tokens": self.max_tokens, "temperature": "not supported by the model",
                "fallbacks": "default" if self.use_fallbacks else "off", "structured_output": "json_schema"}

    def ask(self, system: str, user: str, schema: dict) -> Answer:
        anthropic = self._anthropic
        kwargs = dict(model=self.model, max_tokens=self.max_tokens, system=system,
                      messages=[{"role": "user", "content": user}],
                      output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": schema}})
        try:
            if self.use_fallbacks:
                resp = self.client.beta.messages.create(betas=["server-side-fallback-2026-07-01"],
                                                        fallbacks="default", **kwargs)
            else:
                resp = self.client.messages.create(**kwargs)
        except anthropic.AuthenticationError as e:
            raise RuntimeError("Anthropic credentials missing or invalid: run `ant auth login` "
                               "or set ANTHROPIC_API_KEY") from e
        except anthropic.RateLimitError as e:
            raise QuotaExhausted(str(e)) from e
        except anthropic.BadRequestError as e:
            return Answer(error=f"bad_request: {e.message}")
        except anthropic.APIStatusError as e:
            return Answer(error=f"api_status_{e.status_code}: {e.message}")
        except anthropic.APIConnectionError as e:
            return Answer(error=f"connection: {e}")

        usage = resp.usage.to_dict() if hasattr(resp.usage, "to_dict") else {}
        base = dict(model_served=resp.model, request_id=getattr(resp, "_request_id", None), usage=usage,
                    stop_reason=resp.stop_reason, fallback_used=(resp.model != self.model))
        if resp.stop_reason == "refusal":
            details = getattr(resp, "stop_details", None)
            return Answer(error=f"refusal: {getattr(details, 'category', None)}", **base)
        if resp.stop_reason == "max_tokens":
            return Answer(error="max_tokens", **base)
        text = next((b.text for b in resp.content if b.type == "text"), "")
        return Answer(text=text, **base)
