"""Check that every output is in the target language and does not just copy the source.

    python evaluation/lang_check.py

Uses OpenLID (data/raw/lid/lid201-model.ftz, downloaded by data/get_raw.py).
Every line gets one status:
  ok            OpenLID says the target language (or the line has no letters at all)
  copy          output equals the source sentence (after normalization)
  wrong_lang    OpenLID says another language with probability >= --min-prob
  empty         nothing was written
Writes results/lang_check.md (counts per system) and results/lang_check_lines.tsv
(every line that is not ok, for the error analysis).
"""

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.get_raw import LID_PATH  # noqa: E402
from data.normalize import match_key  # noqa: E402
from evaluation.common import DEVTEST_SIZE, LANG, RESULTS, find_outputs, load_pair, read_lines  # noqa: E402

# Same accepted labels as data/clean.py: OpenLID often calls Turkish Crimean Tatar.
ACCEPT = {"tr": {"tur_Latn", "crh_Latn"}, "uz": {"uzn_Latn"}}


def classify(hyp: str, src: str, label: str, prob: float, tgt: str, min_prob: float) -> str:
    """Status of one output line; label and prob come from OpenLID."""
    if not hyp.strip():
        return "empty"
    if match_key(hyp) == match_key(src):
        return "copy"
    if label not in ACCEPT[tgt] and prob >= min_prob:
        return "wrong_lang"
    return "ok"


def openlid_predict(model_path: Path = LID_PATH):
    import fasttext  # fasttext-predict

    model = fasttext.load_model(str(model_path))

    def predict(text: str) -> tuple[str, float]:
        (label,), (prob,) = model.predict(text.replace("\n", " "))
        return label.removeprefix("__label__"), min(float(prob), 1.0)
    return predict


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--min-prob", type=float, default=0.5, help="OpenLID probability needed to call a line wrong_lang")
    p.add_argument("--outputs", type=Path, default=None)
    args = p.parse_args()

    if not LID_PATH.exists():
        sys.exit(f"{LID_PATH} not found. Run: python data/get_raw.py")
    predict = openlid_predict()
    files = find_outputs(**({"outputs": args.outputs} if args.outputs else {}))
    if not files:
        sys.exit("No outputs/<system>_<src>-<tgt>.txt files found.")

    summary, flagged = [], []
    for system, src, tgt, path in files:
        hyps = read_lines(path)
        if len(hyps) != DEVTEST_SIZE:
            print(f"SKIP {path.name}: {len(hyps)} lines, expected {DEVTEST_SIZE}")
            continue
        sources, _ = load_pair(src, tgt)
        status, labels = Counter(), Counter()
        for i, (h, s) in enumerate(zip(hyps, sources), 1):
            label, prob = predict(h) if h.strip() else ("", 0.0)
            st = classify(h, s, label, prob, tgt, args.min_prob)
            status[st] += 1
            if st == "wrong_lang":
                labels[label] += 1
            if st != "ok":
                flagged.append([system, f"{src}-{tgt}", i, st, label, f"{prob:.2f}", h])
        top = ", ".join(f"{k} {v}" for k, v in labels.most_common(3)) or "-"
        summary.append((system, f"{src}-{tgt}", status, top))
        print(f"{system:10s} {src}-{tgt}  ok {status['ok']}  copy {status['copy']}  "
              f"wrong_lang {status['wrong_lang']}  empty {status['empty']}")

    RESULTS.mkdir(exist_ok=True)
    md = ["| System | Direction | ok | copy of source | wrong language | empty | most common wrong labels |",
          "|---|---|---:|---:|---:|---:|---|"]
    for system, direction, st, top in summary:
        md.append(f"| {system} | {direction} | {st['ok']} | {st['copy']} | {st['wrong_lang']} | {st['empty']} | {top} |")
    (RESULTS / "lang_check.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    with open(RESULTS / "lang_check_lines.tsv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["system", "direction", "line", "status", "openlid_label", "prob", "output"])
        w.writerows(flagged)
    print("wrote results/lang_check.md, results/lang_check_lines.tsv")


if __name__ == "__main__":
    main()
