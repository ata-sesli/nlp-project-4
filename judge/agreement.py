"""Agreement between raters, each direction separately (Week 12 slide 41).

  python judge/agreement.py --pairs pairs/pairs.jsonl --comparison D1:P1 \
      --human enes=human/enes_D1-vs-P1_votes.jsonl --human serhat=human/serhat_D1-vs-P1_votes.jsonl \
      --judge gemma4=logs/gemma-4-31b-it --judge flashlite=logs/gemini-3.5-flash-lite

Raters are humans (their votes) and judges (final verdict = the 3 rounds combined; --judge-round 1 uses
round 1 only). Everything is compared in the original A/B positions, so no sealed key is opened.
Identical pairs are left out (they are ties for everyone and would make agreement look better).
For every two raters and each direction: items in common, raw agreement, Cohen's kappa on the four labels
(A, B, tie, review), and kappa on the items both decided (A, B, tie), with 95% intervals (bootstrap by
article URL). With a human as the reference, for each judge:
  coverage       = judge decided / items the human decided
  agrees/decided = judge equal to the human / items both decided
  correct/all    = judge equal to the human / items the human decided
With 3 or more judges, a majority-vote judge ("majority") is added; no majority -> review.
Writes results/agreement/<comparison>/agreement.md + .json and disagreements_<a>_vs_<b>.md: every item
where two raters differ, with the texts, both answers and the judge's reasons. Read them all.
These files hold FLORES text: keep them private (or in a protected zip).
"""
from __future__ import annotations

import argparse
import itertools
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run as `python judge/<script>.py`
from judge.common import now_utc, read_jsonl, write_json
from judge.stats import bootstrap_ci, cohen_kappa, confusion, fmt, fmt_ci
from judge.verdicts import DECIDED, combined_verdicts

LABELS = ["A", "B", "tie", "review"]


def parse_named(values: list[str], kind: str) -> list[tuple[str, str]]:
    out = []
    for v in values or []:
        if "=" not in v:
            sys.exit(f"--{kind} needs NAME=PATH, got {v}")
        name, path = v.split("=", 1)
        out.append((name, path))
    return out


def kappa_stats(items, la, lb, urls, boot, seed, decided_only=False):
    sel = [i for i in items if not decided_only or (la[i] in DECIDED and lb[i] in DECIDED)]
    if not sel:
        return {"items": 0}
    k = lambda s: cohen_kappa([la[i] for i in s], [lb[i] for i in s], None if decided_only else LABELS)
    agree = lambda s: sum(la[i] == lb[i] for i in s) / len(s)
    return {"items": len(sel), "agreement": agree(sel), "kappa": k(sel),
            "kappa_ci95": bootstrap_ci(sel, k, [urls[i] for i in sel], boot, seed),
            "agreement_ci95": bootstrap_ci(sel, agree, [urls[i] for i in sel], boot, seed)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", default="pairs/pairs.jsonl")
    ap.add_argument("--comparison", default="D1:P1")
    ap.add_argument("--human", action="append", default=[], help="NAME=votes.jsonl (repeat)")
    ap.add_argument("--judge", action="append", default=[], help="NAME=log folder (repeat)")
    ap.add_argument("--judge-round", type=int, default=None, help="use one round instead of the combined verdict")
    ap.add_argument("--all-items", action="store_true",
                    help="judge-vs-judge on every pair of the comparison, not only the human items")
    ap.add_argument("--out", default=None)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    label = args.comparison.replace(":", "~")
    pairs = {p["pair_id"]: p for p in read_jsonl(args.pairs) if p["comparison"] == label and not p.get("identical")}
    if not args.all_items:
        pairs = {k: p for k, p in pairs.items() if p.get("human")}
    raters, kinds, extra = {}, {}, {}
    for name, path in parse_named(args.human, "human"):
        raters[name] = {v["pair_id"]: v["vote"] for v in read_jsonl(path) if v["pair_id"] in pairs}
        extra[name] = {v["pair_id"]: v.get("note", "") for v in read_jsonl(path)}
        kinds[name] = "human"
    judges = []
    for name, path in parse_named(args.judge, "judge"):
        cv = combined_verdicts(path)
        if args.judge_round:
            raters[name] = {pid: v[f"r{args.judge_round}"] for pid, v in cv.items() if pid in pairs and v[f"r{args.judge_round}"]}
        else:
            raters[name] = {pid: v["final"] for pid, v in cv.items() if pid in pairs}
        extra[name] = cv
        kinds[name] = "judge"
        judges.append(name)
    if len(judges) >= 3:
        maj = {}
        for pid in pairs:
            votes = [raters[j][pid] for j in judges if pid in raters[j]]
            if len(votes) == len(judges):
                top, cnt = Counter(votes).most_common(1)[0]
                maj[pid] = top if cnt > len(judges) / 2 else "review"
        raters["majority"], kinds["majority"] = maj, "judge"
    if len(raters) < 2:
        sys.exit("need at least two raters (--human and/or --judge)")

    out = Path(args.out or f"results/agreement/{label.replace('~', '-vs-')}")
    out.mkdir(parents=True, exist_ok=True)
    urls = {pid: p["url"] for pid, p in pairs.items()}
    directions = sorted({p["direction"] for p in pairs.values()}, key=lambda d: (d != "uz-tr", d))
    result = {"created_utc": now_utc(), "comparison": label, "raters": kinds, "directions": {}}
    md = [f"# Agreement: {label.replace('~', ' vs ')}", "",
          "Identical pairs left out. Kappa (4 labels) uses A, B, tie and review; kappa (decided) only items both "
          f"raters decided. 95% intervals: bootstrap over articles, {args.boot} resamples.", ""]
    for direction in directions:
        ids = [pid for pid, p in pairs.items() if p["direction"] == direction]
        dres = {"pairs": [], "human_reference": []}
        md += [f"## {direction}", "", "| rater 1 | rater 2 | items | agreement | kappa (4 labels) [95% CI] | "
               "items both decided | kappa (decided) [95% CI] |", "|---|---|---|---|---|---|---|"]
        for a, b in itertools.combinations(raters, 2):
            common = [i for i in ids if i in raters[a] and i in raters[b]]
            s4 = kappa_stats(common, raters[a], raters[b], urls, args.boot, args.seed)
            s3 = kappa_stats(common, raters[a], raters[b], urls, args.boot, args.seed, decided_only=True)
            dres["pairs"].append({"rater_1": a, "rater_2": b, "all_labels": s4, "decided_only": s3,
                                  "confusion": confusion([raters[a][i] for i in common],
                                                         [raters[b][i] for i in common], LABELS)})
            md.append(f"| {a} | {b} | {s4.get('items', 0)} | {fmt(s4.get('agreement'), 2)} | "
                      f"{fmt(s4.get('kappa'))} {fmt_ci(*s4.get('kappa_ci95', (None, None)))} | {s3.get('items', 0)} | "
                      f"{fmt(s3.get('kappa'))} {fmt_ci(*s3.get('kappa_ci95', (None, None)))} |")
            if a != b and s4.get("items"):
                write_disagreements(out, direction, a, b, common, raters, kinds, extra, pairs)
        md += ["", "With the human as the reference:", "",
               "| human | judge | items the human decided | coverage | agrees/decided | correct/all |",
               "|---|---|---|---|---|---|"]
        for h in [r for r in raters if kinds[r] == "human"]:
            for j in [r for r in raters if kinds[r] == "judge"]:
                gold = [i for i in ids if raters[h].get(i) in DECIDED and i in raters[j]]
                if not gold:
                    continue
                decided = [i for i in gold if raters[j][i] in DECIDED]
                agree = [i for i in decided if raters[j][i] == raters[h][i]]
                row = {"human": h, "judge": j, "human_decided": len(gold), "coverage": len(decided) / len(gold),
                       "agrees_over_decided": len(agree) / len(decided) if decided else None,
                       "correct_over_all": len(agree) / len(gold)}
                dres["human_reference"].append(row)
                md.append(f"| {h} | {j} | {len(gold)} | {row['coverage']:.2f} | "
                          f"{fmt(row['agrees_over_decided'], 2)} | {row['correct_over_all']:.2f} |")
        md += ["", "Confusion matrices (rows = rater 1, columns = rater 2, order A, B, tie, review):", ""]
        for pr in dres["pairs"]:
            md.append(f"- {pr['rater_1']} vs {pr['rater_2']}: {pr['confusion']}")
        md.append("")
        result["directions"][direction] = dres
    write_json(out / "agreement.json", result)
    (out / "agreement.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"-> {out}")


def write_disagreements(out, direction, a, b, common, raters, kinds, extra, pairs):
    diff = [i for i in common if raters[a][i] != raters[b][i]]
    path = out / f"disagreements_{a}_vs_{b}_{direction}.md"
    lines = [f"# {a} vs {b}, {direction}: {len(diff)} of {len(common)} items differ", "",
             "Positions A and B are the original ones (the same for both raters).", ""]
    for i in diff:
        p = pairs[i]
        lines += [f"## {i}", "", f"- source: {p['source']}", f"- reference: {p['reference']}",
                  f"- English: {p['english']}", f"- A: {p['A']}", f"- B: {p['B']}"]
        for r in (a, b):
            if kinds[r] == "human":
                note = extra.get(r, {}).get(i, "")
                lines.append(f"- **{r}** (human): {raters[r][i]}" + (f" (note: {note})" if note else ""))
            elif r in extra:
                v = extra[r].get(i, {})
                recs = v.get("records", {})
                lines.append(f"- **{r}** (judge): final {v.get('final')} (rounds {v.get('r1')}/{v.get('r2')}/"
                             f"{v.get('r3')}; flags {','.join(v.get('flags', [])) or '-'})")
                for rnd in (1, 3):
                    reason = (recs.get(rnd) or {}).get("reason")
                    if reason:
                        lines.append(f"  - round {rnd} reason: {reason}")
            else:
                lines.append(f"- **{r}**: {raters[r][i]}")
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
