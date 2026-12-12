"""Pick the sentences for the P1 vs D1 error analysis and summarize the hand labels.

    python evaluation/error_sample.py sample      # writes runs/error_analysis/error_analysis_full.tsv (uz -> tr)
    python evaluation/error_sample.py summarize   # checks labels in full table, writes summary & public TSV

Labeling: fill the error_P1 and error_D1 columns by hand in the full table
(runs/error_analysis/error_analysis_full.tsv). Leave a cell empty when the translation is correct, otherwise
write one or more of these labels, separated by ';':

    negation  gender  siz/sen  suffix  omission  hallucination  wrong_language  proper_noun  other

Write what you observed in the notes column.
"""

import argparse
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.common import DEVTEST_SIZE, OUTPUTS, RESULTS, load_pair, normalize_output, read_lines  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FULL_TABLE = ROOT / "runs" / "error_analysis" / "error_analysis_full.tsv"  # FLORES text, gitignored
TABLE = RESULTS / "error_analysis.tsv"                                     # without FLORES text, committed
SUMMARY = RESULTS / "error_analysis_summary.md"

FLORES_COLUMNS = {"source_uz", "reference_tr"}
LABELS = [
    "negation",
    "gender",
    "siz/sen",
    "suffix",
    "omission",
    "hallucination",
    "wrong_language",
    "proper_noun",
    "other",
]
COLUMNS = [
    "id",
    "line",
    "reason",
    "source_uz",
    "reference_tr",
    "english_pivot",
    "P1",
    "D1",
    "chrf_P1",
    "chrf_D1",
    "error_P1",
    "error_D1",
    "notes",
]
PUBLIC_COLUMNS = [c for c in COLUMNS if c not in FLORES_COLUMNS]


def sentence_chrf(hyp: str, ref: str) -> float:
    from sacrebleu.metrics import CHRF
    return CHRF().sentence_score(hyp, [ref]).score


def pick(scores: list[tuple[int, float, float]], n_pivot: int, n_direct: int, n_both: int, flagged: set[int]):
    """scores: (line, chrf_P1, chrf_D1). Returns {line: [reasons]} in line order."""
    chosen: dict[int, list[str]] = {}

    def add(lines, reason):
        for line in lines:
            chosen.setdefault(line, []).append(reason)

    by_gap = sorted(scores, key=lambda t: t[2] - t[1], reverse=True)
    add([t[0] for t in by_gap[:n_pivot] if t[2] > t[1]], "pivot_worse")
    add([t[0] for t in by_gap[::-1][:n_direct] if t[1] > t[2]], "direct_worse")
    by_low = sorted(scores, key=lambda t: t[1] + t[2])
    add([t[0] for t in by_low if t[0] not in chosen][:n_both], "both_bad")
    add(sorted(flagged), "flagged")
    return dict(sorted(chosen.items()))


def flagged_lines() -> set[int]:
    path = RESULTS / "lang_check_lines.tsv"
    if not path.exists():
        return set()
    with open(path, encoding="utf-8", newline="") as f:
        return {
            int(r["line"])
            for r in csv.DictReader(f, delimiter="\t")
            if r["system"] in ("P1", "D1") and r["direction"] == "uz-tr"
        }


def write_tsv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t", quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({col: r.get(col, "") for col in fieldnames})


def sample(args) -> None:
    if FULL_TABLE.exists() and not args.force:
        sys.exit(f"{FULL_TABLE} exists (it may hold your labels). Use --force to overwrite it.")
    sources, refs = load_pair("uz", "tr")
    hyp = {s: [normalize_output(h, "tr") for h in read_lines(OUTPUTS / f"{s}_uz-tr.txt")] for s in ("P1", "D1")}
    english = read_lines(OUTPUTS / "P1_uz-tr.en.txt")
    for name, lines in [("P1", hyp["P1"]), ("D1", hyp["D1"]), ("English", english)]:
        if len(lines) != DEVTEST_SIZE:
            sys.exit(f"{name}: {len(lines)} lines, expected {DEVTEST_SIZE}")
    scores = [
        (i + 1, sentence_chrf(hyp["P1"][i], refs[i]), sentence_chrf(hyp["D1"][i], refs[i]))
        for i in range(DEVTEST_SIZE)
    ]
    chosen = pick(scores, args.n_pivot, args.n_direct, args.n_both, flagged_lines())
    rng = random.Random(args.seed)
    rows = []
    for line, reasons in chosen.items():
        i = line - 1
        rows.append({
            "id": f"e{len(rows) + 1:02d}",
            "line": str(line),
            "reason": "+".join(reasons),
            "source_uz": sources[i],
            "reference_tr": refs[i],
            "english_pivot": english[i],
            "P1": hyp["P1"][i],
            "D1": hyp["D1"][i],
            "chrf_P1": f"{scores[i][1]:.1f}",
            "chrf_D1": f"{scores[i][2]:.1f}",
            "error_P1": "",
            "error_D1": "",
            "notes": "",
        })
    rng.shuffle(rows)
    for k, row in enumerate(rows, 1):
        row["id"] = f"e{k:02d}"
    write_tsv(FULL_TABLE, COLUMNS, rows)
    print(f"wrote {FULL_TABLE.relative_to(ROOT)}: {len(rows)} sentences. Fill error_P1 / error_D1 / notes.")


def parse_labels(cell: str) -> list[str]:
    return [x.strip() for x in cell.split(";") if x.strip()]


def summarize(_args) -> None:
    if not FULL_TABLE.exists():
        sys.exit(f"{FULL_TABLE} not found. Run `sample` first or restore your full table there.")
    with open(FULL_TABLE, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))

    bad = [
        (r["id"], c)
        for r in rows
        for col in ("error_P1", "error_D1")
        for c in parse_labels(r.get(col, ""))
        if c not in LABELS
    ]
    if bad:
        sys.exit("Unknown labels (allowed: " + ", ".join(LABELS) + "): " + ", ".join(f"{i}:{c}" for i, c in bad))

    unlabeled = [
        r["id"]
        for r in rows
        if not r.get("error_P1", "").strip() and not r.get("error_D1", "").strip() and not r.get("notes", "").strip()
    ]
    if unlabeled:
        print(
            f"Note: {len(unlabeled)} rows have no label and no note (fine if both translations are correct): "
            + ", ".join(unlabeled)
        )

    # Write public TSV without FLORES source/reference columns
    write_tsv(TABLE, PUBLIC_COLUMNS, rows)

    md = [
        f"Error analysis: {len(rows)} FLORES-200 devtest sentences, uz → tr (hand labels, `results/error_analysis.tsv`)",
        "",
        "| Error type | P1 (pivot) | D1 (direct) |",
        "|---|---:|---:|",
    ]
    for label in LABELS:
        p1 = sum(label in parse_labels(r.get("error_P1", "")) for r in rows)
        d1 = sum(label in parse_labels(r.get("error_D1", "")) for r in rows)
        md.append(f"| {label} | {p1} | {d1} |")
    md.append(
        f"| sentences with at least one error | {sum(bool(parse_labels(r.get('error_P1', ''))) for r in rows)} "
        f"| {sum(bool(parse_labels(r.get('error_D1', ''))) for r in rows)} |"
    )
    md += [
        "",
        "The sentences were chosen by the sentence-level chrF gap between P1 and D1, by low chrF and by the "
        "language check, so the counts show which errors occur in these sentences, not how often they occur "
        "in the test set.",
    ]
    SUMMARY.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--n-pivot", type=int, default=12)
    s.add_argument("--n-direct", type=int, default=12)
    s.add_argument("--n-both", type=int, default=10)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=sample)
    sub.add_parser("summarize").set_defaults(func=summarize)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
