"""Combine the three rounds of one judge into one verdict per pair (in the original A/B positions).

  rounds 1 and 2 disagree            -> review  (order_inconsistent; position_bias if the judge picked
                                                 the text shown first both times)
  rounds 1 and 2 both say review     -> review  (judge_unsure)
  rounds 1 and 2 agree, round 3 too  -> that verdict (A, B or tie)
  rounds 1 and 2 agree, round 3 not  -> review  (reference_conflict: goes to the human review queue)
  round 3 says the reference does not match the source -> reference_inconsistent (flag only)
  a round that failed (error)        -> judge_error, and the pair is review
If round 3 was not run, rounds 1 and 2 decide alone.
"""
from __future__ import annotations

from pathlib import Path

from .common import latest_records

DECIDED = ("A", "B", "tie")


def load_rounds(log_dir: str | Path, rounds=(1, 2, 3)) -> dict[str, dict[int, dict]]:
    """pair_id -> {round: record}"""
    out: dict[str, dict[int, dict]] = {}
    for r in rounds:
        for (pid, rnd), rec in latest_records(Path(log_dir) / f"round{r}.jsonl").items():
            out.setdefault(pid, {})[rnd] = rec
    return out


def combine(recs: dict[int, dict]) -> tuple[str, list[str]]:
    """recs = {round: record} of one pair -> (final verdict, flags)."""
    flags = []
    r1, r2, r3 = recs.get(1), recs.get(2), recs.get(3)
    for rec in (r1, r2, r3):
        if rec is not None and rec.get("error"):
            flags.append("judge_error")
            break
    if r1 is None or r2 is None:
        return "review", flags + ["missing_round"]
    v1, v2 = r1["verdict"], r2["verdict"]
    if r3 is not None and r3.get("reference_consistent_with_source") == "no":
        flags.append("reference_inconsistent")
    if v1 != v2:
        flags.append("order_inconsistent")
        if r1.get("verdict_shown") == "A" and r2.get("verdict_shown") == "A":
            flags.append("position_bias_first")
        if r1.get("verdict_shown") == "B" and r2.get("verdict_shown") == "B":
            flags.append("position_bias_second")
        return "review", flags
    if v1 == "review":
        return "review", flags + ["judge_unsure"]
    if r3 is None:
        return v1, flags
    if r3["verdict"] != v1:
        return "review", flags + ["reference_conflict"]
    return v1, flags


def combined_verdicts(log_dir: str | Path, rounds=(1, 2, 3)) -> dict[str, dict]:
    """pair_id -> {"final", "flags", "r1", "r2", "r3", "records"} for every pair with any answer."""
    out = {}
    for pid, recs in load_rounds(log_dir, rounds).items():
        final, flags = combine(recs)
        out[pid] = {"final": final, "flags": flags, "records": recs,
                    **{f"r{r}": (recs[r]["verdict"] if r in recs else "") for r in (1, 2, 3)}}
    return out
