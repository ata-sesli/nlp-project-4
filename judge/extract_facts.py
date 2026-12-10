"""Write the facts of every judged source sentence BEFORE the judge sees any translation.

  python judge/extract_facts.py --items frozen/items.json --flores-dir data/flores --model gemma-4-31b-it
  python judge/extract_facts.py --pairs probes/probes.jsonl --model gemma-4-31b-it

One answer per source sentence and direction (key = source language + hash of the source text), appended
to facts/<model>.jsonl. Then run_judge.py --facts facts/<model>.jsonl shows the same facts in every round
and comparison, and the report can count "critical facts kept" per system (Week 12 slides 32-37).
Run it again to continue after a stop; finished sentences are skipped.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run as `python judge/<script>.py`
from judge.cli import add_provider_args, judge_from_args, rpm_from_args, safe_name
from judge.common import (append_jsonl, direction_codes, environment_record, facts_key, latest_records,
                          load_flores, now_utc, read_json, read_jsonl, write_json)
from judge.prompts import PROMPT_VERSION
from judge.runner import is_transient, run_jobs


def collect_sources(args) -> list[tuple[str, str, str]]:
    """(key, src_code, source) for every sentence to describe."""
    seen, out = set(), []
    if args.pairs:
        for p in read_jsonl(args.pairs):
            if args.only_human and not p.get("human"):
                continue
            k = facts_key(p["src_code"], p["source"])
            if k not in seen:
                seen.add(k)
                out.append((k, p["src_code"], p["source"]))
        return out
    items = read_json(args.items)
    flores = load_flores(args.flores_dir, items["split"])
    for direction in args.directions.split(","):
        src_code, _ = direction_codes(direction)
        for item_id in (items["human_items"] if args.only_human else items["judge_items"]):
            source = flores[item_id][src_code]
            k = facts_key(src_code, source)
            if k not in seen:
                seen.add(k)
                out.append((k, src_code, source))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", default="frozen/items.json")
    ap.add_argument("--flores-dir", default="data/flores")
    ap.add_argument("--directions", default="uz-tr,tr-uz")
    ap.add_argument("--pairs", default=None, help="take the sources from a pairs file instead (e.g. probes)")
    ap.add_argument("--out", default=None, help="default facts/<model>.jsonl")
    ap.add_argument("--retry-errors", action="store_true")
    ap.add_argument("--only-human", action="store_true", help="only the items held out for human votes")
    add_provider_args(ap)
    args = ap.parse_args(argv)

    judge = judge_from_args(args)
    if not judge.can_extract_facts:
        sys.exit(f"provider {args.provider} cannot write facts; use an LLM provider")
    out = Path(args.out or f"facts/{safe_name(judge.model)}.jsonl")
    done = latest_records(out, ("key",))
    jobs = []
    for k, src_code, source in collect_sources(args):
        rec = done.get((k,))
        if rec and (rec.get("facts") is not None or not (is_transient(rec.get("error")) or args.retry_errors)):
            continue
        jobs.append((k, src_code, source))
    print(f"{len(jobs)} sentences to describe with {judge.model}")

    def work(job):
        return judge.extract_facts(job[1], job[2])

    def on_result(job, res):
        append_jsonl(out, {"key": job[0], "src_code": job[1], "source": job[2], "facts": res.facts,
                           "error": res.error, "raw_text": res.raw_text if res.facts is None else "",
                           "model_served": res.model_served, "request_id": res.request_id, "usage": res.usage,
                           "stop_reason": res.stop_reason, "attempts": res.attempts,
                           "prompt_version": PROMPT_VERSION, "time_utc": now_utc()})

    n, reason = run_jobs(jobs, work, on_result, rpm=rpm_from_args(args, judge), workers=args.workers,
                         max_calls=args.max_calls)
    final = latest_records(out, ("key",))
    ok = sum(1 for r in final.values() if r.get("facts") is not None)
    write_json(out.with_suffix(".manifest.json"), {"judge": judge.settings(), "prompt_version": PROMPT_VERSION,
                                                  "sentences_with_facts": ok, "failed": len(final) - ok,
                                                  "updated_utc": now_utc(), "environment": environment_record()})
    print(f"{n} done in this run; {ok} sentences have facts in {out}")
    if reason:
        print(f"STOPPED: {reason}\nRun the same command again later; it continues where it stopped.")


if __name__ == "__main__":
    main()
