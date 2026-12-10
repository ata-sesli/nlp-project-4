"""What every judge provider takes and returns.

A provider only has to implement ask(system, user, schema) -> Answer (one API call, text back).
The shared judge() and extract_facts() below build the prompts, parse the JSON and retry once if the
answer was not valid JSON. Providers without text answers (Jev, mock) override judge() instead.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from ..prompts import (RETRY_NOTE, answer_schema, build_facts_prompt, build_prompt, facts_schema,
                       normalize_verdict)


class QuotaExhausted(RuntimeError):
    """The provider keeps refusing with 'too many requests' (for example the free daily limit is used up)."""


@dataclass
class JudgeRequest:
    pair_id: str
    round: int
    src_code: str
    tgt_code: str
    source: str
    a: str          # text shown in position A in THIS request
    b: str          # text shown in position B in THIS request
    reference: str | None = None   # only in round 3
    facts: dict | None = None      # predeclared facts of the source (None = inline mode)


@dataclass
class Answer:
    text: str = ""
    model_served: str = ""
    request_id: str | None = None
    usage: dict = field(default_factory=dict)
    stop_reason: str | None = None
    error: str | None = None
    fallback_used: bool = False


@dataclass
class JudgeResult:
    verdict: str                    # A | B | tie | review, in the positions of THIS request
    parsed: dict | None = None
    raw_text: str = ""
    model_served: str = ""
    request_id: str | None = None
    usage: dict = field(default_factory=dict)
    stop_reason: str | None = None
    error: str | None = None        # set when the call failed; the verdict is then "review"
    confidence: float | None = None
    probabilities: dict | None = None
    fallback_used: bool = False
    attempts: int = 1


@dataclass
class FactsResult:
    facts: dict | None              # {"facts": [...], "relations": [...]} or None if it failed
    raw_text: str = ""
    model_served: str = ""
    request_id: str | None = None
    usage: dict = field(default_factory=dict)
    stop_reason: str | None = None
    error: str | None = None
    attempts: int = 1


def find_json_object(text: str, required_key: str) -> dict | None:
    """Return the LAST JSON object in `text` that has `required_key`.
    Works with code fences, text before or after the JSON, and 'thinking' text with braces in it."""
    if not text:
        return None
    dec = json.JSONDecoder()
    found = None
    i = text.find("{")
    while i != -1:
        try:
            obj, end = dec.raw_decode(text, i)
        except ValueError:
            i = text.find("{", i + 1)
            continue
        if isinstance(obj, dict) and required_key in obj:
            found = obj
            i = text.find("{", end)
        else:
            i = text.find("{", i + 1)
    return found


def parse_json_answer(text: str) -> tuple[dict | None, str | None]:
    """Return (parsed_json, verdict) for a judge answer."""
    obj = find_json_object(text, "winner")
    if obj is None:
        return None, None
    return obj, normalize_verdict(obj.get("winner"))


class Judge:
    """Subclasses set provider and implement ask(); or override judge() completely."""
    provider = "base"
    can_extract_facts = True

    def __init__(self, model: str):
        self.model = model

    def settings(self) -> dict:
        return {"provider": self.provider, "model": self.model}

    def ask(self, system: str, user: str, schema: dict) -> Answer:  # pragma: no cover
        raise NotImplementedError

    def judge(self, req: JudgeRequest) -> JudgeResult:
        system, user = build_prompt(req.src_code, req.tgt_code, req.source, req.a, req.b, req.reference, req.facts)
        schema = answer_schema(req.reference is not None, req.facts is not None)
        ans = Answer()
        for attempt in (1, 2):
            ans = self.ask(system, user if attempt == 1 else user + RETRY_NOTE, schema)
            if ans.error:
                return JudgeResult(verdict="review", raw_text=ans.text, model_served=ans.model_served,
                                   request_id=ans.request_id, usage=ans.usage, stop_reason=ans.stop_reason,
                                   error=ans.error, fallback_used=ans.fallback_used, attempts=attempt)
            parsed, verdict = parse_json_answer(ans.text)
            if verdict:
                return JudgeResult(verdict=verdict, parsed=parsed, raw_text=ans.text, model_served=ans.model_served,
                                   request_id=ans.request_id, usage=ans.usage, stop_reason=ans.stop_reason,
                                   fallback_used=ans.fallback_used, attempts=attempt)
        return JudgeResult(verdict="review", raw_text=ans.text, model_served=ans.model_served,
                           request_id=ans.request_id, usage=ans.usage, stop_reason=ans.stop_reason,
                           error="invalid_json", fallback_used=ans.fallback_used, attempts=2)

    def extract_facts(self, src_code: str, source: str) -> FactsResult:
        system, user = build_facts_prompt(src_code, source)
        ans = Answer()
        for attempt in (1, 2):
            ans = self.ask(system, user if attempt == 1 else user + RETRY_NOTE, facts_schema())
            if ans.error:
                return FactsResult(None, ans.text, ans.model_served, ans.request_id, ans.usage, ans.stop_reason,
                                   ans.error, attempt)
            obj = find_json_object(ans.text, "facts")
            if obj is not None and isinstance(obj.get("facts"), list):
                obj.setdefault("relations", [])
                return FactsResult(obj, ans.text, ans.model_served, ans.request_id, ans.usage, ans.stop_reason,
                                   None, attempt)
        return FactsResult(None, ans.text, ans.model_served, ans.request_id, ans.usage, ans.stop_reason,
                           "invalid_json", 2)
