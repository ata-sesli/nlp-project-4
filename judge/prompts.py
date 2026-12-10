"""Judge prompts and the JSON answer formats.

Two kinds of request:
  facts : before any translation is seen, the judge writes the facts of the source sentence as a small graph
          (facts + relations between them) and marks the critical ones. This is done once per item and
          direction and reused in every round and comparison ("predeclared critical facts", Week 12 s32-37).
  judge : round 1 = source + facts + translations A and B, names hidden.
          round 2 = a new request with A and B swapped.
          round 3 = like round 1, plus the FLORES reference translation.
If no facts are given, the judge writes the facts itself inside the same answer (inline mode).
PROMPT_VERSION changes whenever any text below changes; it is logged with every answer.
"""
from __future__ import annotations

import hashlib
import json

from .common import LANG_NAMES

ERROR_TYPES = ["mistranslation", "omission", "addition", "untranslated", "wrong_language", "named_entity",
               "number", "negation", "grammar", "fluency", "terminology", "other"]
FACT_KINDS = ["entity", "event", "relation", "number", "time", "place", "negation", "modality",
              "politeness", "ambiguity", "other"]
VERDICTS = ["A", "B", "tie", "review"]

# ---------------------------------------------------------------- facts (source only)
FACTS_SYSTEM = ("You are a careful reader of {src}. You write down what a sentence says, fact by fact, so that "
                "translations of it can be checked later.")

FACTS_TASK = """Source ({src}):
<source>{source}</source>

Write the facts of this sentence as a small graph.
- A fact is an entity, an event, or a property: who, what, to whom, where, when, how many, and also negation, tense, mood, evidentiality (for example reported past), politeness and grammatical number.
- Give each fact an id (f1, f2, ...), its kind, the exact source span it comes from, and a short English description.
- Mark a fact "critical": true when a translation that loses or changes it would say something different: names, numbers, dates, places, who did what to whom, negation. Style is never critical.
- Put the links between facts in "relations" (subject id, predicate, object id), for example {{"subject": "f2", "predicate": "agent", "object": "f1"}}.
- At most 12 facts. If a part of the sentence can be read in two ways, add a fact of kind "ambiguity" that says so.
Answer with one JSON object only, in exactly this format: {format_hint}"""

# ---------------------------------------------------------------- judge
JUDGE_SYSTEM = (
    "You are a careful bilingual {src} and {tgt} translation reviewer. "
    "You compare two candidate {tgt} translations of the same {src} source sentence. "
    "Meaning comes first: who did what to whom, numbers, dates, places, names, negation, tense, "
    "mood and evidentiality (e.g. reported past), politeness (formal or informal 'you'), and kinship terms. "
    "Grammar and fluency in {tgt} matter only when the meaning is equally well kept."
)

JUDGE_TASK = """Source ({src}):
<source>{source}</source>
{facts_block}
Translation A ({tgt}):
<translation_a>{a}</translation_a>

Translation B ({tgt}):
<translation_b>{b}</translation_b>
{reference_block}
Steps:
{facts_step}{n1}. For each translation, list which fact ids are kept, changed, or missing. List every error with the exact span from that translation, an error type, a severity, and the fact id it touches (empty string if none). Severity: "critical" = a fact is lost, reversed or invented; "major" = a fact is distorted or the sentence is hard to understand; "minor" = small grammar, spelling or style problem.
{n2}. Decide the winner:
   - "A" or "B": that translation keeps the source meaning better (fewer or less severe meaning errors). Use fluency only to break a tie in meaning.
   - "tie": both keep the same meaning equally well, including when they are identical or differ only in wording.
   - "review": the source itself is ambiguous and the choice depends on context you do not have, or you are not confident.
   Do not prefer a translation because of its position, its length, or how close it is to English word order.
{reference_step}Answer with one JSON object only, in exactly this format: {format_hint}"""

FACTS_GIVEN_BLOCK = """
Facts of the source, written down before any translation was seen ("critical" facts change the meaning if lost):
<facts>
{facts}
</facts>
"""

FACTS_INLINE_STEP = ("1. Write the facts of the source as a small graph. Facts are entities and events with their roles "
                     "(who, what, to whom, where, when, how many) and properties (negation, tense, mood, evidentiality, "
                     "politeness, number). Give each fact an id (f1, f2, ...), its kind, the exact source span, a short "
                     "description, and whether it is critical. At most 12 facts. Put the links between facts in "
                     "\"relations\" (subject id, predicate, object id).\n")

REFERENCE_BLOCK = """
Reference translation ({tgt}), written by a professional translator:
<reference>{reference}</reference>
"""

REFERENCE_STEP = (
    "{n}. The reference is extra evidence, not the answer: the source decides. A reference can choose one of several "
    "valid readings, and it can be wrong. Say whether the reference is consistent with the source "
    "(\"yes\", \"no\" or \"unsure\") and, if not, why in \"reference_note\".\n"
)

RETRY_NOTE = "\n\nYour previous answer was not one valid JSON object. Reply with the JSON object only."


# ---------------------------------------------------------------- JSON schemas
def _fact_schema() -> dict:
    return {"type": "object",
            "properties": {"id": {"type": "string"}, "kind": {"type": "string", "enum": FACT_KINDS},
                           "source_span": {"type": "string"}, "description": {"type": "string"},
                           "critical": {"type": "boolean"}},
            "required": ["id", "kind", "source_span", "description", "critical"], "additionalProperties": False}


def _relation_schema() -> dict:
    return {"type": "object",
            "properties": {"subject": {"type": "string"}, "predicate": {"type": "string"}, "object": {"type": "string"}},
            "required": ["subject", "predicate", "object"], "additionalProperties": False}


def _candidate_schema() -> dict:
    err = {"type": "object",
           "properties": {"span": {"type": "string"}, "type": {"type": "string", "enum": ERROR_TYPES},
                          "severity": {"type": "string", "enum": ["critical", "major", "minor"]},
                          "fact_id": {"type": "string"}},
           "required": ["span", "type", "severity", "fact_id"], "additionalProperties": False}
    return {"type": "object",
            "properties": {"kept": {"type": "array", "items": {"type": "string"}},
                           "changed": {"type": "array", "items": {"type": "string"}},
                           "missing": {"type": "array", "items": {"type": "string"}},
                           "errors": {"type": "array", "items": err}},
            "required": ["kept", "changed", "missing", "errors"], "additionalProperties": False}


def facts_schema() -> dict:
    props = {"facts": {"type": "array", "items": _fact_schema()},
             "relations": {"type": "array", "items": _relation_schema()}}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def answer_schema(with_reference: bool, facts_given: bool) -> dict:
    """Judge answer. Field order = writing order: facts (inline mode) first, winner last."""
    props: dict = {}
    if not facts_given:
        props["facts"] = {"type": "array", "items": _fact_schema()}
        props["relations"] = {"type": "array", "items": _relation_schema()}
    props["candidate_A"] = _candidate_schema()
    props["candidate_B"] = _candidate_schema()
    if with_reference:
        props["reference_consistent_with_source"] = {"type": "string", "enum": ["yes", "no", "unsure"]}
        props["reference_note"] = {"type": "string"}
    props["winner"] = {"type": "string", "enum": VERDICTS}
    props["reason"] = {"type": "string"}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


_FACT_HINT = ('{"id": "f1", "kind": "' + "|".join(FACT_KINDS) + '", "source_span": "...", '
              '"description": "...", "critical": true}')
_CAND_HINT = ('{"kept": ["f1"], "changed": [], "missing": [], "errors": [{"span": "...", "type": "'
              + "|".join(ERROR_TYPES) + '", "severity": "critical|major|minor", "fact_id": "f1"}]}')


def facts_format_hint() -> str:
    return '{"facts": [' + _FACT_HINT + '], "relations": [{"subject": "f2", "predicate": "agent", "object": "f1"}]}'


def judge_format_hint(with_reference: bool, facts_given: bool) -> str:
    parts = []
    if not facts_given:
        parts.append('"facts": [' + _FACT_HINT + ']')
        parts.append('"relations": [{"subject": "f2", "predicate": "agent", "object": "f1"}]')
    parts.append('"candidate_A": ' + _CAND_HINT)
    parts.append('"candidate_B": {"kept": [], "changed": [], "missing": [], "errors": []}')
    if with_reference:
        parts.append('"reference_consistent_with_source": "yes|no|unsure"')
        parts.append('"reference_note": "..."')
    parts.append('"winner": "A|B|tie|review"')
    parts.append('"reason": "one or two sentences"')
    return "{" + ", ".join(parts) + "}"


# ---------------------------------------------------------------- builders
def render_facts(facts_obj: dict) -> str:
    """Facts JSON -> short text lines for the judge prompt."""
    lines = []
    for f in facts_obj.get("facts", []) or []:
        crit = ", critical" if f.get("critical") else ""
        lines.append(f'{f.get("id")} [{f.get("kind")}{crit}] "{f.get("source_span", "")}": {f.get("description", "")}')
    for r in facts_obj.get("relations", []) or []:
        lines.append(f'{r.get("subject")} --{r.get("predicate")}--> {r.get("object")}')
    return "\n".join(lines) if lines else "(no facts listed)"


def build_facts_prompt(src_code: str, source: str) -> tuple[str, str]:
    src = LANG_NAMES[src_code]
    return (FACTS_SYSTEM.format(src=src),
            FACTS_TASK.format(src=src, source=source, format_hint=facts_format_hint()))


def build_prompt(src_code: str, tgt_code: str, source: str, a: str, b: str,
                 reference: str | None = None, facts: dict | None = None) -> tuple[str, str]:
    src, tgt = LANG_NAMES[src_code], LANG_NAMES[tgt_code]
    with_ref, facts_given = reference is not None, facts is not None
    first = 1 if facts_given else 2
    user = JUDGE_TASK.format(
        src=src, tgt=tgt, source=source, a=a, b=b,
        facts_block=FACTS_GIVEN_BLOCK.format(facts=render_facts(facts)) if facts_given else "",
        facts_step="" if facts_given else FACTS_INLINE_STEP,
        n1=first, n2=first + 1,
        reference_block=REFERENCE_BLOCK.format(tgt=tgt, reference=reference) if with_ref else "",
        reference_step=REFERENCE_STEP.format(n=first + 2) if with_ref else "",
        format_hint=judge_format_hint(with_ref, facts_given),
    )
    return JUDGE_SYSTEM.format(src=src, tgt=tgt), user


def _version() -> str:
    text = "\n".join([FACTS_SYSTEM, FACTS_TASK, JUDGE_SYSTEM, JUDGE_TASK, FACTS_GIVEN_BLOCK, FACTS_INLINE_STEP,
                      REFERENCE_BLOCK, REFERENCE_STEP, RETRY_NOTE, json.dumps([ERROR_TYPES, FACT_KINDS, VERDICTS])])
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


PROMPT_VERSION = _version()


def normalize_verdict(value) -> str | None:
    """Accept 'A', 'b', 'Tie', 'REVIEW', 'needs review' ...; return A/B/tie/review or None."""
    if not isinstance(value, str):
        return None
    v = value.strip().strip('"').strip().lower()
    if v in ("a", "translation a", "candidate a"):
        return "A"
    if v in ("b", "translation b", "candidate b"):
        return "B"
    if v in ("tie", "draw", "equal", "both"):
        return "tie"
    if v in ("review", "needs review", "needs human review", "unsure", "uncertain"):
        return "review"
    return None


def swap_verdict(v: str | None) -> str | None:
    """Verdict seen with A and B swapped -> verdict in the original positions."""
    return {"A": "B", "B": "A"}.get(v, v)
