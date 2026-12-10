"""Deterministic fake judge for testing the whole pipeline without any API or key.

It prefers the translation with more words in common with the reference (it cheats: tests only),
says tie for identical texts, and can simulate position bias: with probability `bias`, decided by a
hash of the request, it answers "A" whatever the texts are.
"""
from __future__ import annotations

import hashlib

from .base import FactsResult, Judge, JudgeRequest, JudgeResult


def _overlap(a: str, b: str) -> float:
    sa, sb = set(a.lower().split()), set(b.lower().split())
    return len(sa & sb) / max(1, len(sa | sb))


class MockJudge(Judge):
    provider = "mock"

    def __init__(self, model: str = "mock-1", bias: float = 0.0, oracle: dict | None = None):
        super().__init__(model)
        self.bias = bias
        self.oracle = oracle or {}   # pair_id -> reference text, used when the request has no reference

    def settings(self) -> dict:
        return {"provider": self.provider, "model": self.model, "bias": self.bias}

    def extract_facts(self, src_code: str, source: str) -> FactsResult:
        words = [w.strip(".,;:!?\"'()") for w in source.split()]
        facts = [{"id": f"f{i + 1}", "kind": "number" if w.isdigit() else "entity", "source_span": w,
                  "description": w, "critical": w.isdigit() or w[:1].isupper()}
                 for i, w in enumerate(words[:6]) if w]
        return FactsResult({"facts": facts, "relations": []}, raw_text="mock", model_served=self.model)

    def judge(self, req: JudgeRequest) -> JudgeResult:
        h = int(hashlib.sha256(f"{req.pair_id}|{req.round}".encode()).hexdigest(), 16) % 1000 / 1000
        if req.a.strip() == req.b.strip():
            v = "tie"
        elif h < self.bias:
            v = "A"
        else:
            ref = req.reference or self.oracle.get(req.pair_id, "")
            sa, sb = _overlap(req.a, ref), _overlap(req.b, ref)
            v = "tie" if abs(sa - sb) < 1e-9 else ("A" if sa > sb else "B")
        empty = {"kept": [], "changed": [], "missing": [], "errors": []}
        loser = {"A": "candidate_B", "B": "candidate_A"}.get(v)
        parsed = {"candidate_A": dict(empty), "candidate_B": dict(empty), "winner": v, "reason": "mock"}
        if loser and req.facts and req.facts.get("facts"):
            first = req.facts["facts"][0]["id"]
            parsed[loser] = {"kept": [], "changed": [first], "missing": [],
                             "errors": [{"span": "x", "type": "mistranslation", "severity": "critical", "fact_id": first}]}
        if req.reference is not None:
            parsed["reference_consistent_with_source"] = "yes"
            parsed["reference_note"] = ""
        return JudgeResult(verdict=v, parsed=parsed, raw_text="mock", model_served=self.model)
