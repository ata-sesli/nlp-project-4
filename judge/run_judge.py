"""Run the judge rounds on the pairs (or on the probes) and log every answer.

  python judge/run_judge.py --pairs pairs/pairs.jsonl --facts facts/gemma-4-31b-it.jsonl \
      --provider gemini --model gemma-4-31b-it --rounds 1,2,3

Round 1: source (+ facts) + translations A and B, system names hidden.
Round 2: a new request with A and B swapped (the verdict is turned back to the original positions).
Round 3: like round 1, plus the FLORES reference.
Pairs whose two translations are identical are logged as "tie" without a call (unless --judge-identical
or the pair is a probe).

The script never reads the sealed A/B key. Every answer is written to logs/<model>/round<r>.jsonl at once;
if the run stops (daily free limit, Ctrl+C, Kaggle timeout), run the same command again: finished
(pair, round) answers are skipped and failed network calls are retried.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run as `python judge/<script>.py`
from judge.cli import add_provider_args, judge_from_args, rpm_from_args, safe_name
from judge.common import (append_jsonl, environment_record, facts_key, latest_records, now_utc, read_json,
                          read_jsonl, sha256_file, write_json)
from judge.prompts import PROMPT_VERSION, swap_verdict
from judge.providers.base import JudgeRequest
from judge.runner import is_transient, run_jobs


def select_pairs(args) -> list[dict]:
    pairs = list(read_jsonl(args.pairs))
    if args.directions:
        keep = set(args.directions.split(","))
        pairs = [p for p in pairs if p["direction"] in keep]
    if args.comparisons:
        keep = {c.replace(":", "~") for c in args.comparisons.split(",")}
        pairs = [p for p in pairs if p["comparison"] in keep]
    if args.only_human:
        pairs = [p for p in pairs if p.get("human")]
    if args.limit:
        pairs = pairs[: args.limit]
    return pairs


def round_texts(pair: dict, rnd: int) -> tuple[str, str, str | None]:
    """(text in position A, text in position B, reference) as shown in this round."""
    if rnd == 2:
        return pair["B"], pair["A"], None
    return pair["A"], pair["B"], pair["reference"] if rnd == 3 else None


def canonical_analysis(parsed: dict | None, rnd: int) -> tuple[dict | None, dict | None]:
    """The judge's notes on each translation, in the ORIGINAL A/B positions."""
    if not parsed:
        return None, None
    a, b = parsed.get("candidate_A"), parsed.get("candidate_B")
    return (b, a) if rnd == 2 else (a, b)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", default="pairs/pairs.jsonl")
    ap.add_argument("--out", default=None, help="log folder; default logs/<model> (probes: logs/probes_<model>)")
    ap.add_argument("--rounds", default="1,2,3")
    ap.add_argument("--facts", default=None, help="facts file from extract_facts.py (recommended)")
    ap.add_argument("--directions", default=None, help="e.g. uz-tr")
    ap.add_argument("--comparisons", default=None, help="e.g. D1:P1")
    ap.add_argument("--only-human", action="store_true", help="only the items held out for human votes")
    ap.add_argument("--limit", type=int, default=None, help="only the first N pairs (a pilot run)")
    ap.add_argument("--judge-identical", action="store_true", help="also send identical pairs to the judge")
    ap.add_argument("--retry-errors", action="store_true", help="also retry invalid or refused answers")
    ap.add_argument("--allow-mixed", action="store_true", help="allow a log folder made with another prompt/model")
    add_provider_args(ap)
    args = ap.parse_args(argv)

    pairs = select_pairs(args)
    if not pairs:
        sys.exit("no pairs selected")
    oracle = {p["pair_id"]: p["reference"] for p in pairs} if args.provider == "mock" else None
    judge = judge_from_args(args, oracle=oracle)
    is_probe = all(p["pair_id"].startswith("probe|") for p in pairs)
    out = Path(args.out or f"logs/{'probes_' if is_probe else ''}{safe_name(judge.model)}")
    rounds = [int(r) for r in args.rounds.split(",")]

    facts_map, waiting = None, set()
    if args.facts:
        facts_map = {k[0]: r["facts"] for k, r in latest_records(args.facts, ("key",)).items() if r.get("facts")}
        missing = [p["pair_id"] for p in pairs if facts_key(p["src_code"], p["source"]) not in facts_map]
        if len(missing) == len(pairs):
            sys.exit(f"no pair has facts in {args.facts}: run extract_facts.py first")
        if missing:   # judged in a later run, so every judged pair saw its facts; the status stays "incomplete"
            waiting = set(missing)
            print(f"WARNING: {len(missing)} pairs have no facts yet (first: {missing[0]}); they wait. Run "
                  f"extract_facts.py again (with --retry-errors it also retries bad answers), then this script.")

    man_path = out / "manifest.json"
    if man_path.exists() and not args.allow_mixed:
        old = read_json(man_path)
        if (old.get("prompt_version") != PROMPT_VERSION or old.get("model") != judge.model
                or old.get("facts_mode") != ("given" if args.facts else "inline")):
            sys.exit(f"{out} was made with another prompt, model or facts mode. Use a new --out folder "
                     f"(or --allow-mixed if you know why).")

    done = {}
    for r in rounds:
        done.update(latest_records(out / f"round{r}.jsonl"))
    jobs, free = [], []
    for p in pairs:
        for r in rounds:
            rec = done.get((p["pair_id"], r))
            if rec and not (rec.get("error") and (is_transient(rec["error"]) or args.retry_errors)):
                continue
            if p.get("identical") and not (p.get("force_judge") or args.judge_identical):
                free.append((p, r))
            elif p["pair_id"] not in waiting:
                jobs.append((p, r))

    started = now_utc()
    manifest = {"model": judge.model, "judge": judge.settings(), "prompt_version": PROMPT_VERSION,
                "facts_mode": "given" if args.facts else "inline", "facts_file": args.facts,
                "facts_file_sha256": sha256_file(args.facts) if args.facts else None,
                "pairs_file": args.pairs, "pairs_sha256": sha256_file(args.pairs), "rounds": rounds,
                "filters": {"directions": args.directions, "comparisons": args.comparisons,
                            "only_human": args.only_human, "limit": args.limit},
                "started_utc": started, "environment": environment_record()}
    write_json(man_path, {**manifest, "status": "running"})

    def record(p, r, res, note=None):
        a_an, b_an = canonical_analysis(res.parsed if res else None, r)
        verdict_shown = res.verdict if res else "tie"
        return {
            "pair_id": p["pair_id"], "round": r, "shown_order": "BA" if r == 2 else "AB",
            "verdict_shown": verdict_shown, "verdict": swap_verdict(verdict_shown) if r == 2 else verdict_shown,
            "error": res.error if res else None, "note": note,
            "analysis_A": a_an, "analysis_B": b_an,
            "reference_consistent_with_source": (res.parsed or {}).get("reference_consistent_with_source") if res else None,
            "reference_note": (res.parsed or {}).get("reference_note") if res else None,
            "reason": (res.parsed or {}).get("reason") if res else note,
            "raw_text": res.raw_text if res and (res.error or not res.parsed) else "",
            "model_served": res.model_served if res else None, "request_id": res.request_id if res else None,
            "usage": res.usage if res else {}, "stop_reason": res.stop_reason if res else None,
            "fallback_used": res.fallback_used if res else False,
            "confidence": res.confidence if res else None, "probabilities": res.probabilities if res else None,
            "raw_choice": (res.parsed or {}).get("jev_choice") if res else None,
            "inline_facts": (res.parsed or {}).get("facts") if res and facts_map is None else None,
            "attempts": res.attempts if res else 0, "A_sha": p["A_sha"], "B_sha": p["B_sha"],
            "judge": judge.model, "prompt_version": PROMPT_VERSION, "facts_used": facts_map is not None,
            "time_utc": now_utc(),
        }

    for p, r in free:
        append_jsonl(out / f"round{r}.jsonl", record(p, r, None, note="identical texts: tie without a call"))
    print(f"{len(pairs)} pairs, rounds {rounds}: {len(jobs)} calls to make, {len(free)} identical (no call) "
          f"-> {out}")

    def work(job):
        p, r = job
        a, b, ref = round_texts(p, r)
        facts = facts_map.get(facts_key(p["src_code"], p["source"])) if facts_map else None
        return judge.judge(JudgeRequest(p["pair_id"], r, p["src_code"], p["tgt_code"], p["source"], a, b, ref, facts))

    def on_result(job, res):
        p, r = job
        append_jsonl(out / f"round{r}.jsonl", record(p, r, res))

    n, reason = run_jobs(jobs, work, on_result, rpm=rpm_from_args(args, judge), workers=args.workers,
                         max_calls=args.max_calls)

    final, errors = Counter(), Counter()
    for r in rounds:
        recs = latest_records(out / f"round{r}.jsonl")
        final[r] = sum(1 for p in pairs if (p["pair_id"], r) in recs)
        errors[r] = sum(1 for p in pairs if recs.get((p["pair_id"], r), {}).get("error"))
    remaining = sum(len(pairs) - final[r] for r in rounds)
    write_json(man_path, {**manifest, "judge": judge.settings(), "finished_utc": now_utc(),
                          "status": "complete" if remaining == 0 else "incomplete",
                          "answers_per_round": {str(r): final[r] for r in rounds},
                          "errors_per_round": {str(r): errors[r] for r in rounds},
                          "missing_answers": remaining, "stop_reason": reason})
    print(f"{n} calls done in this run. Answers per round: {dict(final)}; with errors: {dict(errors)}; "
          f"missing: {remaining}")
    if reason:
        print(f"STOPPED: {reason}\nRun the same command again later; it continues where it stopped.")


if __name__ == "__main__":
    main()
