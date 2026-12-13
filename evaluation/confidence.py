"""95% confidence intervals for BLEU and chrF, by bootstrap over FLORES articles.

    python evaluation/confidence.py

Writes:
    results/confidence_intervals.csv  every system's BLEU and chrF with its 95% interval
    results/paired_intervals.csv      95% interval of the difference for the pairs in significance.py
    results/confidence_intervals.md   both tables

Method: the 1,012 devtest sentences come from 281 articles, and sentences of one article are not
independent, so whole articles are resampled (as the judge does, judge/stats.py). Each of the 10,000
resamples draws 281 articles with replacement and scores the corpus again from sacreBLEU's per-sentence
statistics; the interval is the 2.5th to 97.5th percentile. excludes_zero is decided before rounding
(an upper bound printed as -0.00 can still be below 0). The same resamples are used for both systems
of a pair, so a difference interval that excludes 0 means the gap holds across article samples.
results/significance.md keeps sacreBLEU's own paired test, which resamples single sentences; its p-values
are not recomputed here. Article URLs come from metadata_devtest.tsv in data/raw/flores200_dataset.tar.gz
(python data/get_raw.py downloads it).
"""

import csv
import sys
import tarfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.common import (DEVTEST_SIZE, RESULTS, ROOT, find_outputs, load_pair,  # noqa: E402
                               normalize_output, read_lines)
from evaluation.significance import PAIRS  # noqa: E402
from judge.flores import _metadata  # noqa: E402

N_RESAMPLES = 10_000
SEED = 12345
FLORES_TAR = ROOT / "data" / "raw" / "flores200_dataset.tar.gz"


def article_ids(tar_path: Path = FLORES_TAR, n: int = DEVTEST_SIZE) -> list[str]:
    """Article URL of every devtest sentence, in file order."""
    with tarfile.open(tar_path) as tar:
        names = {m.name.lstrip("./"): m for m in tar.getmembers() if m.isfile()}
        meta, problem = _metadata(tar, names, "devtest", n)
    if problem:
        sys.exit(f"{tar_path}: {problem}")
    return [m["url"] for m in meta]


def article_stats(metric, hyps: list[str], refs: list[str], groups: list[str]) -> np.ndarray:
    """sacreBLEU sufficient statistics summed per article: one row per article, in order of first appearance."""
    sent = np.asarray(metric._extract_corpus_statistics(hyps, [refs]))
    order = list(dict.fromkeys(groups))
    index = {g: i for i, g in enumerate(order)}
    out = np.zeros((len(order), sent.shape[1]), dtype=sent.dtype)
    np.add.at(out, [index[g] for g in groups], sent)
    return out


def resample_counts(n_articles: int, n_resamples: int = N_RESAMPLES, seed: int = SEED) -> np.ndarray:
    """How often each article is drawn in each resample (n_resamples x n_articles)."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_articles, np.full(n_articles, 1 / n_articles), size=n_resamples)


def resampled_scores(metric, stats: np.ndarray, counts: np.ndarray) -> np.ndarray:
    return np.array([metric._compute_score_from_stats(row).score for row in counts @ stats])


def interval(values: np.ndarray) -> tuple[float, float]:
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def main() -> None:
    from sacrebleu.metrics import BLEU, CHRF

    groups = article_ids()
    n_articles = len(set(groups))
    counts = resample_counts(n_articles)
    metrics = {"BLEU": BLEU(), "chrF": CHRF()}

    estimate, boot = {}, {}
    for system, src, tgt, path in find_outputs():
        hyps = [normalize_output(h, tgt) for h in read_lines(path)]
        if len(hyps) != DEVTEST_SIZE:
            print(f"SKIP {path.name}: {len(hyps)} lines")
            continue
        _, refs = load_pair(src, tgt)
        for name, metric in metrics.items():
            key = (system, f"{src}-{tgt}", name)
            estimate[key] = metric.corpus_score(hyps, [refs]).score
            boot[key] = resampled_scores(metric, article_stats(metric, hyps, refs, groups), counts)
            low, high = interval(boot[key])
            print(f"{src}-{tgt} {system} {name}: {estimate[key]:.2f} [{low:.2f}, {high:.2f}]", flush=True)
    if not estimate:
        sys.exit("No system outputs found in outputs/.")

    systems = []
    for (system, direction, name), est in estimate.items():
        systems.append((system, direction, name, est, *interval(boot[system, direction, name])))
    pairs = []
    for direction in ("uz-tr", "tr-uz"):
        for a, b in PAIRS:
            for name in metrics:
                if (a, direction, name) in boot and (b, direction, name) in boot:
                    diff = estimate[b, direction, name] - estimate[a, direction, name]
                    low, high = interval(boot[b, direction, name] - boot[a, direction, name])
                    pairs.append((direction, a, b, name, diff, low, high))

    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "confidence_intervals.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["system", "direction", "metric", "n_sentences", "n_articles", "estimate", "ci_low", "ci_high",
                    "resamples"])
        for system, direction, name, est, low, high in systems:
            w.writerow([system, direction, name, DEVTEST_SIZE, n_articles, f"{est:.2f}", f"{low:.2f}", f"{high:.2f}",
                        N_RESAMPLES])
    with open(RESULTS / "paired_intervals.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["direction", "baseline", "system", "metric", "difference", "ci_low", "ci_high", "excludes_zero",
                    "resamples"])
        for direction, a, b, name, diff, low, high in pairs:
            w.writerow([direction, a, b, name, f"{diff:+.2f}", f"{low:+.2f}", f"{high:+.2f}", int(low > 0 or high < 0),
                        N_RESAMPLES])

    arrow = {"uz-tr": "uz → tr", "tr-uz": "tr → uz"}
    md = [f"95% confidence intervals, bootstrap over the {n_articles} FLORES-200 devtest articles "
          f"({N_RESAMPLES:,} resamples, seed {SEED}); written by evaluation/confidence.py.", "",
          "## Systems", "", "| Direction | System | BLEU [95% CI] | chrF [95% CI] |", "|---|---|---:|---:|"]
    for direction in ("uz-tr", "tr-uz"):
        names = sorted({s for s, d, _ in estimate if d == direction},
                       key=lambda s: -estimate[s, direction, "chrF"])
        for s in names:
            cells = []
            for name in metrics:
                low, high = interval(boot[s, direction, name])
                cells.append(f"{estimate[s, direction, name]:.2f} [{low:.2f}, {high:.2f}]")
            md.append(f"| {arrow[direction]} | {s} | {cells[0]} | {cells[1]} |")
    md += ["", "## Differences (second system minus first; * = interval excludes 0)", "",
           "| Direction | Comparison | Metric | Δ [95% CI] |", "|---|---|---|---:|"]
    for direction, a, b, name, diff, low, high in pairs:
        star = "*" if low > 0 or high < 0 else ""
        md.append(f"| {arrow[direction]} | {a} vs {b} | {name} | {diff:+.2f} [{low:+.2f}, {high:+.2f}]{star} |")
    (RESULTS / "confidence_intervals.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("wrote results/confidence_intervals.csv, results/paired_intervals.csv, results/confidence_intervals.md")


if __name__ == "__main__":
    main()
