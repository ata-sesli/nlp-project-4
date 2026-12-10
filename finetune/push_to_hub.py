"""Upload a fine-tuned model to the Hugging Face Hub with a model card.

Uses the token of an earlier `huggingface-cli login` / `notebook_login()`; no token is written in code.
The card is built from finetune/logs/<run_name>.{json,csv} (written by train.py); FLORES-200 devtest
scores are added with --devtest once they exist.

Usage (from the repository root):
    python finetune/push_to_hub.py --run_name D2_uz-tr --repo_id akifkulll/nllb-600m-uz-tr-opus --private
    # later, card only (no weights), with the devtest scores:
    python finetune/push_to_hub.py --run_name D2_uz-tr --repo_id akifkulll/nllb-600m-uz-tr-opus \
        --devtest uz-tr:21.4:52.3 --bleu_signature "nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0" \
        --card-only
    python finetune/push_to_hub.py --run_name D2_uz-tr --repo_id akifkulll/nllb-600m-uz-tr-opus --print-card
"""

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from finetune.common import LANG, LOGS_DIR, RUNS_DIR, eval_directions  # noqa: E402

REPO_URL = "https://github.com/ata-sesli/nlp-project-4"
LANG_NAME = {"uz": "Uzbek (Latin)", "tr": "Turkish"}
# data/clean/train.tsv, pairs per corpus (README.md, data/clean/stats.md)
TRAIN_CORPORA = {
    "TED2020": 5_209, "QED": 1_241, "Tatoeba": 330, "wikimedia": 26_706,
    "Tanzil": 60_739, "tldr-pages": 317, "GNOME": 3_365, "KDE4": 10_901,
}


def parse_devtest(values: list[str]) -> dict[str, dict[str, float]]:
    """['uz-tr:21.4:52.3'] -> {'uz-tr': {'bleu': 21.4, 'chrf': 52.3}}"""
    out = {}
    for value in values:
        parts = value.split(":")
        if len(parts) != 3 or parts[0] not in ("uz-tr", "tr-uz"):
            raise ValueError(f"--devtest expects direction:BLEU:chrF, e.g. uz-tr:21.4:52.3, got {value!r}")
        out[parts[0]] = {"bleu": float(parts[1]), "chrf": float(parts[2])}
    return out


def read_log(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _fmt(value) -> str:
    return "–" if value in (None, "") else f"{float(value):.1f}"


def render_card(repo_id: str, summary: dict, log_rows: list[dict], devtest: dict | None = None,
                bleu_signature: str = "") -> str:
    """The README.md of the model repository."""
    devtest = devtest or {}
    direction = summary["direction"]
    directions = eval_directions(direction)
    s, data, best = summary["settings"], summary["data"], summary["best"]
    excluded = data.get("excluded_corpora") or []
    corpora = {c: n for c, n in TRAIN_CORPORA.items() if c not in excluded}
    total = sum(corpora.values())
    tanzil_share = corpora.get("Tanzil", 0) / total if total else 0.0
    step0 = next((r for r in log_rows if str(r.get("step")) == "0"), {})

    if direction == "both":
        title = "NLLB-200 600M fine-tuned for Uzbek ↔ Turkish (one model, both directions)"
        what = ("one model for both directions: every training pair is used twice, once Uzbek → Turkish and once "
                "Turkish → Uzbek, and the target language tag (`tur_Latn` / `uzn_Latn`) selects the direction")
    else:
        src, tgt = direction.split("-")
        title = f"NLLB-200 600M fine-tuned for {LANG_NAME[src]} → {LANG_NAME[tgt]}"
        what = f"{LANG_NAME[src]} (`{LANG[src]}`) → {LANG_NAME[tgt]} (`{LANG[tgt]}`) only"
    src0, tgt0 = directions[0].split("-")
    example_src = {"uz": "Men bugun maktabga bormadim.", "tr": "Bugün okula gitmedim."}[src0]

    lines = [
        "---",
        "language:", "- uz", "- tr",
        "license: cc-by-nc-4.0",
        "base_model: facebook/nllb-200-distilled-600M",
        "pipeline_tag: translation",
        "tags:", "- translation", "- nllb", "- uzbek", "- turkish",
        "metrics:", "- chrf", "- bleu",
        "---",
        "",
        f"# {title}",
        "",
        f"[facebook/nllb-200-distilled-600M](https://huggingface.co/facebook/nllb-200-distilled-600M) fine-tuned on "
        f"the cleaned OPUS Uzbek–Turkish data of our course project ([COE025 Project 4]({REPO_URL})): {what}. "
        "System code in the project: " + ("**M**." if direction == "both" else "**D2**."),
        "",
        "## Usage",
        "",
        "```python",
        "from transformers import AutoModelForSeq2SeqLM, AutoTokenizer",
        "",
        f'tokenizer = AutoTokenizer.from_pretrained("{repo_id}", src_lang="{LANG[src0]}")',
        f'model = AutoModelForSeq2SeqLM.from_pretrained("{repo_id}")',
        f'inputs = tokenizer(["{example_src}"], return_tensors="pt")',
        "out = model.generate(**inputs, num_beams=4, max_new_tokens=256,",
        f'                     forced_bos_token_id=tokenizer.convert_tokens_to_ids("{LANG[tgt0]}"))',
        "print(tokenizer.batch_decode(out, skip_special_tokens=True))",
        "```",
        "",
        "With transformers 4.x the translation pipeline works too (transformers 5 removed it):",
        "",
        "```python",
        "from transformers import pipeline",
        "",
        f'translator = pipeline("translation", model="{repo_id}", src_lang="{LANG[src0]}", tgt_lang="{LANG[tgt0]}")',
        f'print(translator("{example_src}", num_beams=4, max_new_tokens=256))',
        "```",
        "",
    ]
    if direction == "both":
        lines += ["For Turkish → Uzbek, use `src_lang=\"tur_Latn\"` and force `uzn_Latn`.", ""]

    lines += [
        "## Training data",
        "",
        f"`data/clean/train.tsv` of the project: Uzbek–Turkish corpora from [OPUS](https://opus.nlpl.eu), "
        "cleaned (Cyrillic Uzbek transliterated to Latin, apostrophes written as in FLORES-200, duplicates, "
        "wrong-language and misaligned pairs removed, no overlap with FLORES-200 dev/devtest). "
        f"See the [data README]({REPO_URL}/blob/main/data/README.md).",
        "",
        "| Corpus | Pairs | Domain |",
        "|---|---:|---|",
    ]
    domains = {
        "TED2020": "TED talk subtitles", "QED": "educational video subtitles", "Tatoeba": "short sentences",
        "wikimedia": "Wikipedia translations", "Tanzil": "Quran translations", "tldr-pages": "command-line help",
        "GNOME": "software interface", "KDE4": "software interface",
    }
    lines += [f"| {c} | {n:,} | {domains[c]} |" for c, n in corpora.items()]
    lines += [f"| **total** | **{total:,}** | |", ""]
    if excluded:
        lines += [f"Left out for this model: {', '.join(excluded)}.", ""]
    lines += [
        f"Tanzil (Quran translations) is {tanzil_share:.0%} of the training pairs. "
        f"{data['train_dropped']:,} examples with a side longer than {s['max_len']} tokens were dropped, "
        f"leaving {data['train_examples']:,} training examples"
        + (" (each pair in both directions)." if direction == "both" else "."),
        "",
        "## Training",
        "",
        "| Setting | Value |",
        "|---|---|",
        f"| optimizer | AdamW, learning rate {s['lr']:g}, linear decay after {s['warmup_steps']} warmup steps |",
        f"| weight decay | {s['weight_decay']} |",
        f"| label smoothing | {s['label_smoothing']} |",
        f"| effective batch | {s['effective_batch']} ({s['batch_size']} × {s['grad_accum']} accumulation) |",
        f"| epochs | at most {s['epochs']:g}; stopped at step {summary['steps_done']:,} "
        f"({summary['steps_per_epoch']:,} steps per epoch)"
        + (", early stopping" if summary.get("stopped_early") else "") + " |",
        f"| checkpoint selection | chrF on FLORES-200 dev (997 sentences, greedy decoding), every "
        f"{s['eval_steps']} steps, patience {s['patience']} evaluations |",
        f"| precision | {'bf16 mixed precision' if s['bf16'] else 'float32'} |",
        f"| seed | {s['seed']} |",
        f"| hardware | {summary.get('hardware', '–')}, {summary.get('train_minutes', '–')} minutes |",
        "",
        "## Results",
        "",
        "FLORES-200 **dev** chrF (greedy decoding), used to choose the checkpoint:",
        "",
        "| Direction | Before fine-tuning (step 0) | Kept checkpoint (step " + f"{best['step']:,}) |",
        "|---|---:|---:|",
    ]
    for d in directions:
        lines.append(f"| {d} | {_fmt(step0.get(f'chrf_{d}'))} | {_fmt(best.get(f'chrf_{d}'))} |")
    lines += [
        "",
        f"chrF signature: `{summary.get('chrf_signature', '')}`",
        "",
        "FLORES-200 **devtest** (1,012 sentences, beam 4), run once after the settings were fixed:",
        "",
        "| Direction | BLEU | chrF |",
        "|---|---:|---:|",
    ]
    for d in directions:
        r = devtest.get(d)
        lines.append(f"| {d} | {_fmt(r['bleu'])} | {_fmt(r['chrf'])} |" if r else f"| {d} | to be added | to be added |")
    if bleu_signature:
        lines += ["", f"BLEU signature: `{bleu_signature}`"]
    lines += [
        "",
        "## Limitations",
        "",
        f"- **Religious text.** {tanzil_share:.0%} of the training pairs are Quran translations, so the model may "
        "drift toward a religious, archaic register (e.g. *Allah*, *Rab*, *kul*, vocative *Ey …*) on everyday text."
        if tanzil_share else "- **Domain.** The training data is Wikipedia, subtitles and software strings.",
        "- **Software strings.** GNOME/KDE4 pairs are short interface labels, not sentences.",
        "- **Benchmark advantage.** FLORES-200 is the benchmark NLLB-200 was developed on, so NLLB-based systems "
        "(this one included) may score better on it than on other text.",
        "- **Small data.** About 109k sentence pairs; rare words, names and long sentences are weak spots.",
        "- **Non-commercial.** The NLLB-200 weights are CC-BY-NC-4.0, Tanzil is non-commercial and QED research-only; "
        "use this model for research and teaching only.",
        "",
        "## Citation",
        "",
        "```bibtex",
        "@article{nllb2022,",
        "  title={No Language Left Behind: Scaling Human-Centered Machine Translation},",
        "  author={{NLLB Team} and Costa-juss{\\`a}, Marta R. and others},",
        "  journal={arXiv preprint arXiv:2207.04672},",
        "  year={2022}",
        "}",
        "@inproceedings{tiedemann2012opus,",
        "  title={Parallel Data, Tools and Interfaces in OPUS},",
        "  author={Tiedemann, J{\\\"o}rg},",
        "  booktitle={Proceedings of LREC 2012},",
        "  pages={2214--2218},",
        "  year={2012}",
        "}",
        "```",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_name", required=True, help="e.g. D2_uz-tr, D2_tr-uz, M_both")
    p.add_argument("--repo_id", required=True, help="e.g. akifkulll/nllb-600m-uz-tr-opus")
    p.add_argument("--model_dir", type=Path, help="default: finetune/runs/<run_name>/best")
    p.add_argument("--logs_dir", type=Path, default=LOGS_DIR)
    p.add_argument("--devtest", action="append", default=[], help="direction:BLEU:chrF (repeatable)")
    p.add_argument("--bleu_signature", default="")
    p.add_argument("--private", action="store_true", help="create the repository as private")
    p.add_argument("--card-only", dest="card_only", action="store_true", help="update README.md only, no weights")
    p.add_argument("--print-card", dest="print_card", action="store_true", help="print the card, upload nothing")
    args = p.parse_args()

    summary = json.loads((args.logs_dir / f"{args.run_name}.json").read_text(encoding="utf-8"))
    log_rows = read_log(args.logs_dir / f"{args.run_name}.csv")
    card = render_card(args.repo_id, summary, log_rows, parse_devtest(args.devtest), args.bleu_signature)
    if args.print_card:
        print(card)
        return

    from huggingface_hub import HfApi  # imported here so the tests need no Hub client

    api = HfApi()
    api.create_repo(args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    if args.card_only:
        api.upload_file(path_or_fileobj=card.encode("utf-8"), path_in_repo="README.md", repo_id=args.repo_id,
                        commit_message="Update model card")
        print(f"updated https://huggingface.co/{args.repo_id} (model card only)")
        return
    model_dir = args.model_dir or RUNS_DIR / args.run_name / "best"
    if not (model_dir / "config.json").exists():
        sys.exit(f"{model_dir} has no model; train first or pass --model_dir")
    (model_dir / "README.md").write_text(card, encoding="utf-8")
    api.upload_folder(folder_path=str(model_dir), repo_id=args.repo_id,
                      commit_message=f"Upload {args.run_name} (best FLORES-200 dev checkpoint)")
    print(f"uploaded {model_dir} -> https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
