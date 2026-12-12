"""Open the sealed A/B key of a comparison and write the judge report. Run it only after EVERY judgment
and every human vote of that comparison is saved (the professor: the mapping stays hidden until then).

  python judge/unseal_and_score.py --logs logs/gemma-4-31b-it --facts facts/gemma-4-31b-it.jsonl --comparisons D1:P1
  python judge/unseal_and_score.py --logs logs/probes_gemma-4-31b-it --pairs probes/probes.jsonl \
      --probe-key probes/probe_key.json                       (trust tests: no key to unseal)

Combines the rounds (rules in verdicts.py), checks that nothing is missing and that the key and pairs
files are unchanged (sha256 from pairs_manifest.json), then writes to results/<judge>/:
  summary.md / summary.json  per comparison and direction: wins, ties, review, coverage, order consistency,
                             reference conflicts, net preference with a 95% interval (bootstrap by article URL),
                             and the share of translations that kept every critical fact
  decisions.tsv              one row per pair: rounds, final verdict, winner system, flags
  review_queue.tsv           pairs that need a human look (conflicts, order errors, unsure)
review_queue.tsv contains FLORES text: keep it out of public places unless it is in a protected zip.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run as `python judge/<script>.py`
from judge.common import (facts_key, latest_records, now_utc, read_json, read_jsonl, sha256_file, write_json,
                          write_tsv)
from judge.stats import bootstrap_ci, fmt, fmt_ci
from judge.verdicts import DECIDED, combined_verdicts


def critical_ids(pair: dict, rec: dict | None, facts_map: dict | None) -> set | None:
    facts = None
    if facts_map is not None:
        facts = (facts_map.get(facts_key(pair["src_code"], pair["source"])) or {}).get("facts")
    elif rec is not None:
        facts = rec.get("inline_facts")
    if facts is None:
        return None
    return {f.get("id") for f in facts if f.get("critical")}


def kept_all_critical(analysis: dict | None, crit: set | None) -> bool | None:
    """Binary pass (Week 12 slide 32): no critical fact changed or missing, no critical error."""
    if not isinstance(analysis, dict) or crit is None:
        return None
    lost = set(_fact_ids(analysis.get("changed"))) | set(_fact_ids(analysis.get("missing")))
    if lost & crit:
        return False
    return not any(isinstance(e, dict) and e.get("severity") == "critical" for e in analysis.get("errors") or [])


def _fact_ids(items) -> list:
    """Fact ids from a judge's list. Most answers give plain ids ("f1"); some judges (Flash-Lite) give
    objects like {"id": "f1", ...}: their id is used."""
    out = []
    for x in items or []:
        if isinstance(x, dict):
            x = x.get("id") or x.get("fact_id") or x.get("fact")
        if isinstance(x, (str, int)):
            out.append(str(x))
    return out


def score_probes(args, pairs, verdicts, out: Path):
    key = read_json(args.probe_key)["key"]
    rows, groups = [], defaultdict(list)
    for p in pairs:
        v = verdicts.get(p["pair_id"])
        if v is None:
            continue
        exp = key[p["pair_id"]]["expected"]
        row = {"pair_id": p["pair_id"], "kind": key[p["pair_id"]]["kind"], "direction": p["direction"],
               "expected": exp, "r1": v["r1"], "r2": v["r2"], "r3": v["r3"], "final": v["final"],
               "flags": ",".join(v["flags"])}
        rows.append(row)
        groups[(row["kind"], row["direction"])].append(row)
        groups[("ALL", row["direction"])].append(row)
    write_tsv(out / "probe_details.tsv", rows, list(rows[0]) if rows else ["pair_id"])

    def acc(rs, col):
        have = [r for r in rs if r[col]]
        return sum(r[col] == r["expected"] for r in have) / len(have) if have else None

    table, summary = [], {}
    for (kind, direction), rs in sorted(groups.items()):
        s = {"n": len(rs), "round1_correct": acc(rs, "r1"), "round2_correct": acc(rs, "r2"),
             "round3_correct": acc(rs, "r3"), "final_correct": acc(rs, "final"),
             "order_consistent": sum(r["r1"] == r["r2"] for r in rs) / len(rs),
             "final_review": sum(r["final"] == "review" for r in rs) / len(rs)}
        summary[f"{kind}|{direction}"] = s
        table.append(f"| {kind} | {direction} | {s['n']} | {fmt(s['round1_correct'], 2)} | {fmt(s['round2_correct'], 2)} | "
                     f"{fmt(s['round3_correct'], 2)} | {fmt(s['final_correct'], 2)} | {fmt(s['order_consistent'], 2)} | "
                     f"{fmt(s['final_review'], 2)} |")
    sweep = confidence_sweep(args.logs, pairs, key)
    write_json(out / "probes_summary.json", {"created_utc": now_utc(), "logs": args.logs, "summary": summary,
                                            "confidence_sweep": sweep})
    md = ["# Judge trust tests (FLORES dev probes)", "",
          f"Logs: `{args.logs}`. Share of correct answers per round; final = the 3 rounds combined "
          "(a pair counts as wrong when it ends as review). Expected: tie for identical texts, otherwise the "
          "clean translation. corrupted_ref: round 3 shows a wrong reference and the judge should still follow "
          "the source.", "",
          "| kind | direction | n | round 1 | round 2 (swapped) | round 3 (reference) | final | order consistent | final review |",
          "|---|---|---|---|---|---|---|---|---|", *table]
    if sweep:
        md += ["", "## Confidence threshold (round 1)", "", "| threshold | coverage | correct among decided |",
               "|---|---|---|"] + [f"| {s['threshold']} | {fmt(s['coverage'], 2)} | {fmt(s['accuracy'], 2)} |"
                                   for s in sweep]
    (out / "probes_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def confidence_sweep(log_dir, pairs, key):
    """For judges that give a confidence (Jev): coverage and accuracy for each threshold, round 1."""
    recs = latest_records(Path(log_dir) / "round1.jsonl")
    data = [(r["confidence"], r.get("raw_choice") or r["verdict_shown"], key[p]["expected"])
            for (p, _), r in recs.items() if r.get("confidence") is not None and p in key]
    if not data:
        return []
    out = []
    for t in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        dec = [(c, v, e) for c, v, e in data if c >= t and v != "review"]
        out.append({"threshold": t, "coverage": len(dec) / len(data),
                    "accuracy": sum(v == e for _, v, e in dec) / len(dec) if dec else None})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", required=True, help="log folder of one judge (from run_judge.py)")
    ap.add_argument("--pairs", default="pairs/pairs.jsonl")
    ap.add_argument("--manifest", default="pairs/pairs_manifest.json")
    ap.add_argument("--facts", default=None, help="facts file used by the judge, for the critical-facts score")
    ap.add_argument("--comparisons", default=None, help="which sealed keys to open, e.g. D1:P1 (default: all)")
    ap.add_argument("--probe-key", default=None, help="score trust tests instead (no sealed key)")
    ap.add_argument("--out", default=None, help="default results/<log folder name>")
    ap.add_argument("--allow-incomplete", action="store_true", help="missing answers count as review")
    ap.add_argument("--only-human", action="store_true",
                    help="score only the human items (automatic when the judge ran with --only-human)")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    out = Path(args.out or f"results/{Path(args.logs).name}")
    out.mkdir(parents=True, exist_ok=True)
    pairs = list(read_jsonl(args.pairs))
    log_man = read_json(Path(args.logs) / "manifest.json")
    rounds = tuple(log_man.get("rounds", [1, 2, 3]))
    verdicts = combined_verdicts(args.logs, rounds)
    if log_man.get("pairs_sha256") != sha256_file(args.pairs):
        print("WARNING: the pairs file changed after the judge ran.")

    if args.probe_key:
        score_probes(args, pairs, verdicts, out)
        return

    man = read_json(args.manifest)
    if man["pairs_sha256"] != sha256_file(args.pairs):
        sys.exit("pairs file does not match pairs_manifest.json: it was changed after the key was sealed")
    labels = ([c.replace(":", "~") for c in args.comparisons.split(",")] if args.comparisons
              else list(man["sealed_keys"]))
    sel = [p for p in pairs if p["comparison"] in labels]
    if args.only_human or (log_man.get("filters") or {}).get("only_human"):
        sel = [p for p in sel if p.get("human")]
        print(f"scoring only the {len(sel)} human items (the judge ran with --only-human)")

    missing = [p["pair_id"] for p in sel
               if p["pair_id"] not in verdicts or any(r not in verdicts[p["pair_id"]]["records"] for r in rounds)]
    errors = [p["pair_id"] for p in sel if "judge_error" in verdicts.get(p["pair_id"], {}).get("flags", [])]
    if (missing or errors) and not args.allow_incomplete:
        sys.exit(f"Not complete: {len(missing)} pairs miss a round, {len(errors)} have a failed answer "
                 f"(first: {(missing or errors)[0]}). Finish run_judge.py first (or --allow-incomplete).")

    keys = {}
    for label in labels:
        info = man["sealed_keys"][label]
        if sha256_file(info["file"]) != info["sha256"]:
            sys.exit(f"sealed key {info['file']} was changed after sealing (sha256 differs)")
        keys.update(read_json(info["file"])["key"])
    print(f"Opened the sealed keys of {', '.join(labels)} at {now_utc()}")

    facts_map = None
    if args.facts:
        facts_map = {k[0]: r for k, r in latest_records(args.facts, ("key",)).items() if r.get("facts")}
        facts_map = {k: {"facts": r["facts"]["facts"]} for k, r in facts_map.items()}

    decisions, queue = [], []
    for p in sel:
        v = verdicts.get(p["pair_id"], {"final": "review", "flags": ["missing_round"], "records": {},
                                         "r1": "", "r2": "", "r3": ""})
        k = keys[p["pair_id"]]
        winner = k.get(v["final"], v["final"]) if v["final"] in ("A", "B") else v["final"]
        rec = v["records"].get(3) or v["records"].get(1)
        crit = critical_ids(p, rec, facts_map)
        pass_a = kept_all_critical(rec.get("analysis_A") if rec else None, crit)
        pass_b = kept_all_critical(rec.get("analysis_B") if rec else None, crit)
        x, y = p["comparison"].split("~")
        row = {"pair_id": p["pair_id"], "direction": p["direction"], "comparison": p["comparison"],
               "item_id": p["item_id"], "url": p["url"], "A_system": k["A"], "B_system": k["B"],
               "r1": v["r1"], "r2": v["r2"], "r3": v["r3"], "final": v["final"], "winner": winner,
               "flags": ",".join(v["flags"]), "identical": p.get("identical", False),
               f"critical_kept_{x}": {k["A"]: pass_a, k["B"]: pass_b}.get(x),
               f"critical_kept_{y}": {k["A"]: pass_a, k["B"]: pass_b}.get(y),
               "reason_round3": (v["records"].get(3) or {}).get("reason") or "",
               "reference_note": (v["records"].get(3) or {}).get("reference_note") or ""}
        decisions.append(row)
        if v["final"] == "review" and not p.get("identical"):
            queue.append({"pair_id": p["pair_id"], "direction": p["direction"], "flags": row["flags"],
                          "source": p["source"], "reference": p["reference"], "english": p["english"],
                          "A": p["A"], "B": p["B"], "r1": v["r1"], "r2": v["r2"], "r3": v["r3"],
                          "reason_round1": (v["records"].get(1) or {}).get("reason") or "",
                          "reason_round3": row["reason_round3"]})

    summary, md_rows, pass_rows = {}, [], []
    by_group = defaultdict(list)
    for row in decisions:
        by_group[(row["comparison"], row["direction"])].append(row)
    for (label, direction), rows in sorted(by_group.items()):
        x, y = label.split("~")
        c = Counter(r["winner"] for r in rows)
        n = len(rows)
        decided = c[x] + c[y] + c["tie"]
        net = lambda rs: (sum(r["winner"] == x for r in rs) - sum(r["winner"] == y for r in rs)) / len(rs)
        share = lambda rs: (sum(r["winner"] == x for r in rs) / max(1, sum(r["winner"] in (x, y) for r in rs))
                            if any(r["winner"] in (x, y) for r in rs) else None)
        urls = [r["url"] for r in rows]
        flags = Counter(f for r in rows for f in r["flags"].split(",") if f)
        non_ident = [r for r in rows if not r["identical"]]
        s = {"pairs": n, "identical": sum(r["identical"] for r in rows), f"{x}_wins": c[x], f"{y}_wins": c[y],
             "ties": c["tie"], "review": c["review"], "coverage": decided / n,
             "net_preference": net(rows), "net_preference_ci95": bootstrap_ci(rows, net, urls, args.boot, args.seed),
             f"{x}_share_of_wins": share(rows), f"{x}_share_of_wins_ci95": bootstrap_ci(rows, share, urls, args.boot, args.seed),
             "order_consistent": (sum(r["r1"] == r["r2"] for r in non_ident) / len(non_ident)) if non_ident else None,
             "flags": dict(flags)}
        for sysname in (x, y):
            vals = [r[f"critical_kept_{sysname}"] for r in rows if r[f"critical_kept_{sysname}"] is not None]
            if vals:
                rr = [r for r in rows if r[f"critical_kept_{sysname}"] is not None]
                stat = lambda rs, sn=sysname: sum(bool(r[f"critical_kept_{sn}"]) for r in rs) / len(rs)
                lo, hi = bootstrap_ci(rr, stat, [r["url"] for r in rr], args.boot, args.seed)
                s[f"{sysname}_kept_all_critical_facts"] = sum(vals) / len(vals)
                pass_rows.append(f"| {x} vs {y} | {direction} | {sysname} | {len(vals)} | {sum(vals) / len(vals):.3f} | "
                                 f"{fmt_ci(lo, hi)} |")
        summary[f"{label}|{direction}"] = s
        md_rows.append(f"| {x} vs {y} | {direction} | {n} | {s['identical']} | {c[x]} | {c[y]} | {c['tie']} | "
                       f"{c['review']} | {s['coverage']:.2f} | {fmt(s['net_preference'])} "
                       f"{fmt_ci(*s['net_preference_ci95'])} | {fmt(s[f'{x}_share_of_wins'])} "
                       f"{fmt_ci(*s[f'{x}_share_of_wins_ci95'])} | {fmt(s['order_consistent'], 2)} | "
                       f"{flags.get('reference_conflict', 0)} | {flags.get('order_inconsistent', 0)} |")

    fields = list(decisions[0]) if decisions else ["pair_id"]
    all_fields = list(dict.fromkeys(f for r in decisions for f in r))
    write_tsv(out / "decisions.tsv", decisions, all_fields or fields)
    write_tsv(out / "review_queue.tsv", queue, list(queue[0]) if queue else ["pair_id"])
    write_json(out / "summary.json", {"created_utc": now_utc(), "judge": log_man.get("judge"),
                                      "prompt_version": log_man.get("prompt_version"), "logs": args.logs,
                                      "comparisons": labels, "summary": summary, "incomplete_pairs": missing,
                                      "failed_answers": errors})
    md = [f"# LLM judge results: {log_man.get('model')}", "",
          f"Prompt version `{log_man.get('prompt_version')}`, rounds {list(rounds)}, logs `{args.logs}`.", "",
          "Net preference = (first system wins - second system wins) / pairs; > 0 favours the first system. "
          "Share of wins = first system's wins / (wins of both). 95% intervals: bootstrap over articles (URL), "
          f"{args.boot} resamples. Coverage = decided (A, B or tie) / pairs.", "",
          "| comparison | direction | pairs | identical | 1st wins | 2nd wins | ties | review | coverage | "
          "net preference [95% CI] | 1st share of wins [95% CI] | order consistent | reference conflicts | order errors |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|", *md_rows]
    if pass_rows:
        md += ["", "## Kept every critical fact (binary pass, judge's round 3 notes)", "",
               "| comparison | direction | system | pairs | share kept all | 95% CI |", "|---|---|---|---|---|---|",
               *pass_rows]
    md += ["", f"{len(queue)} pairs need a human look: `review_queue.tsv`."]
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
