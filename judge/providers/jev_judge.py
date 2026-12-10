"""Jev (TypeSafe AI) as a judge: a decision-only model. It returns a choice with probabilities, no text.

pip install typesafe-sdk ; key in the TYPESAFE_API_KEY environment variable (paid, very cheap; optional).
Jev answers one typed Choice question (A / B / tie / review). If its confidence is below the threshold,
the answer becomes "review" (the professor: Jev says review when it is unsure).
Pick the threshold on ~100 labelled FLORES dev items (for example the probes), never on the test items.
"""
from __future__ import annotations

from .base import Judge, JudgeRequest, JudgeResult
from ..common import LANG_NAMES
from ..prompts import render_facts

CRITERIA = {
    "A": "Translation A keeps the meaning of the source better than translation B (facts, roles, numbers, negation, tense).",
    "B": "Translation B keeps the meaning of the source better than translation A (facts, roles, numbers, negation, tense).",
    "tie": "Both translations keep the same meaning equally well (also when they are identical or differ only in wording).",
    "review": "The source is ambiguous or the difference cannot be decided without more context; a bilingual person should look.",
}


class JevJudge(Judge):
    provider = "typesafe-jev"
    can_extract_facts = False   # it can still be shown the facts

    def __init__(self, model: str = "jev-1.13.0", threshold: float = 0.5):
        from typesafe_sdk import TypeSafeClient  # reads TYPESAFE_API_KEY
        super().__init__(model)
        self.threshold = threshold
        self._client = TypeSafeClient(model=model)

    def settings(self) -> dict:
        return {"provider": self.provider, "model": self.model, "review_below_confidence": self.threshold}

    def judge(self, req: JudgeRequest) -> JudgeResult:
        from typesafe_sdk import Choice

        state = {
            "task": "Compare two translations of the same source sentence. Meaning comes first; fluency only breaks ties.",
            "source_language": LANG_NAMES[req.src_code],
            "target_language": LANG_NAMES[req.tgt_code],
            "source": req.source,
            "translation_A": req.a,
            "translation_B": req.b,
        }
        if req.facts is not None:
            state["facts_of_the_source"] = render_facts(req.facts)
        if req.reference is not None:
            state["reference_translation"] = req.reference
            state["note"] = "The reference is extra evidence and can be wrong; the source decides."
        try:
            resp = self._client.system_one(
                state=state,
                questions={"winner": Choice(instructions="Which translation keeps the source meaning better?",
                                            criteria=CRITERIA)},
            )
        except Exception as e:  # the SDK's error classes are not documented; keep the message
            return JudgeResult(verdict="review", error=f"jev_error: {e}")
        ans = resp.answers["winner"]
        choice = getattr(ans, "choice", None)
        conf = getattr(ans, "confidence", None)
        probs = getattr(ans, "probabilities", None)
        verdict = choice if choice in CRITERIA else "review"
        if conf is not None and conf < self.threshold:
            verdict = "review"
        return JudgeResult(verdict=verdict, parsed={"winner": verdict, "jev_choice": choice},
                           model_served=getattr(resp, "model", None) or self.model,
                           confidence=conf, probabilities=dict(probs) if probs else None, raw_text=str(choice))
