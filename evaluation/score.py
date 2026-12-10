"""BLEU and chrF (sacreBLEU) for every system output in outputs/.

    python evaluation/score.py

Reads outputs/<system>_<src>-<tgt>.txt, compares with FLORES-200 devtest and writes
    results/scores.csv        all numbers, raw and normalized
    results/scores.md         table for the report and slides
    results/signatures.txt    sacreBLEU signatures (report them)

The reference is never changed. The system output is scored in two ways:
  raw         exactly as the system wrote it
  normalized  apostrophes and whitespace written like the FLORES text (data/normalize.py);
              this is the main score, so a look-alike apostrophe does not count as an error.
Both are the same for every system.
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.common import DEVTEST_SIZE, RESULTS, find_outputs, load_pair, normalize_output, read_lines  # noqa: E402


def score_one(hyps: list[str], refs: list[str]):
    from sacrebleu.metrics import BLEU, CHRF

    bleu, chrf = BLEU(), CHRF()
    return bleu.corpus_score(hyps, [refs]), chrf.corpus_score(hyps, [refs]), bleu.get_signature(), chrf.get_signature()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--outputs", type=Path, default=None, help="folder with system outputs (default: outputs/)")
    args = p.parse_args()

    kwargs = {"outputs": args.outputs} if args.outputs else {}
    files = find_outputs(**kwargs)
    if not files:
        sys.exit("No outputs/<system>_<src>-<tgt>.txt files found.")

    rows, signatures = [], set()
    for system, src, tgt, path in files:
        hyps = read_lines(path)
        if len(hyps) != DEVTEST_SIZE:
            print(f"SKIP {path.name}: {len(hyps)} lines, expected {DEVTEST_SIZE}")
            continue
        _, refs = load_pair(src, tgt)
        norm = [normalize_output(h, tgt) for h in hyps]
        bleu_n, chrf_n, sig_b, sig_c = score_one(norm, refs)
        bleu_r, chrf_r, _, _ = score_one(hyps, refs)
        signatures.update([str(sig_b), str(sig_c)])
        rows.append({
            "system": system, "direction": f"{src}-{tgt}",
            "bleu": round(bleu_n.score, 2), "chrf": round(chrf_n.score, 2),
            "bleu_raw": round(bleu_r.score, 2), "chrf_raw": round(chrf_r.score, 2),
            "changed_by_normalization": sum(a != b for a, b in zip(hyps, norm)),
        })
        print(f"{system:10s} {src}-{tgt}  BLEU {bleu_n.score:6.2f}  chrF {chrf_n.score:6.2f}"
              f"  (raw {bleu_r.score:.2f} / {chrf_r.score:.2f})")

    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "scores.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    md = []
    for direction in sorted({r["direction"] for r in rows}):
        md += [f"### {direction.replace('-', ' → ')} (FLORES-200 devtest, 1,012 sentences)", "",
               "| System | BLEU | chrF | lines changed by normalization |", "|---|---:|---:|---:|"]
        for r in sorted((r for r in rows if r["direction"] == direction), key=lambda r: -r["chrf"]):
            md.append(f"| {r['system']} | {r['bleu']:.2f} | {r['chrf']:.2f} | {r['changed_by_normalization']} |")
        md.append("")
    (RESULTS / "scores.md").write_text("\n".join(md), encoding="utf-8")
    (RESULTS / "signatures.txt").write_text("\n".join(sorted(signatures)) + "\n", encoding="utf-8")
    print("wrote results/scores.csv, results/scores.md, results/signatures.txt")


if __name__ == "__main__":
    main()
