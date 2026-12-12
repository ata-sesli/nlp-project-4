"""Paired bootstrap significance tests (sacreBLEU, 1,000 resamples, seed 12345) between systems.

    python evaluation/significance.py

For every pair below and every direction where both outputs exist in outputs/, the second system is
compared with the first on FLORES-200 devtest (output normalized as in score.py). Writes results/significance.md.
A p-value below 0.05 means the difference in the metric is unlikely to come from the choice of test sentences alone.
It says nothing about whether the difference matters in practice.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.common import DEVTEST_SIZE, OUTPUTS, RESULTS, load_pair, normalize_output, read_lines  # noqa: E402

# (baseline, tested system): pivot vs direct for each model family first (pivot = baseline), then the pairs the judge compares.
PAIRS = [("P1", "D1"), ("P1", "P2"), ("L1-P", "L1-D"), ("M2M-P", "M2M-D"),
         ("D1", "D2"), ("D2", "D3"), ("D2", "M"), ("D1", "M"), ("P1", "D2"), ("D2", "L1-D")]
DIRECTIONS = [("uz", "tr"), ("tr", "uz")]
N_SAMPLES = 1000


def main() -> None:
    from sacrebleu.metrics import BLEU, CHRF
    from sacrebleu.significance import PairedTest

    rows = []
    for src, tgt in DIRECTIONS:
        _, refs = load_pair(src, tgt)
        for a, b in PAIRS:
            paths = [OUTPUTS / f"{s}_{src}-{tgt}.txt" for s in (a, b)]
            if not all(p.exists() for p in paths):
                continue
            hyps = [[normalize_output(h, tgt) for h in read_lines(p)] for p in paths]
            if any(len(h) != DEVTEST_SIZE for h in hyps):
                print(f"SKIP {a} vs {b} {src}-{tgt}: wrong line count")
                continue
            test = PairedTest([(a, hyps[0]), (b, hyps[1])], {"BLEU": BLEU(), "chrF": CHRF()}, [refs],
                              test_type="bs", n_samples=N_SAMPLES)
            _, scores = test()
            for metric, (base, res) in ((m, scores[m]) for m in scores if m != "System"):
                rows.append((f"{src} → {tgt}", f"{a} vs {b}", "BLEU" if metric == "BLEU" else "chrF",
                             base.score, res.score, res.score - base.score, res.p_value))
                print(f"{src}-{tgt} {a} vs {b} {metric}: {base.score:.2f} -> {res.score:.2f}  p={res.p_value:.3f}")

    if not rows:
        sys.exit("No system pairs found in outputs/.")
    md = [f"Paired bootstrap resampling ({N_SAMPLES} samples, seed 12345), FLORES-200 devtest. "
          "Δ = second system minus first. p < 0.05 is marked with *.", "",
          "| Direction | Comparison | Metric | First | Second | Δ | p |", "|---|---|---|---:|---:|---:|---:|"]
    for direction, pair, metric, s1, s2, delta, p in rows:
        md.append(f"| {direction} | {pair} | {metric} | {s1:.2f} | {s2:.2f} | {delta:+.2f} | {p:.3f}{'*' if p < 0.05 else ''} |")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "significance.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("wrote results/significance.md")


if __name__ == "__main__":
    main()
