"""NLLB-200 translation for the baselines P1 (pivot) and D1 (direct).

    P1: source -> English -> target   (English step saved, not scored)
    D1: source -> target

Both systems use the same model, the same generation settings and the same
code path, so the only difference between them is the route.

Usage (from the repository root):

    # choose settings on FLORES dev (scores are printed, nothing goes to outputs/)
    python systems/nllb_translate.py --system D1 --direction uz-tr --split dev --num-beams 4
    python systems/nllb_translate.py --system P1 --direction uz-tr --split dev --num-beams 4

    # final run on devtest, once per system and direction
    python systems/nllb_translate.py --system D1 --direction uz-tr --split devtest --num-beams 4

    # contrast tests (40 Uzbek sentences, uz-tr only), same settings as devtest
    python systems/nllb_translate.py --system D1 --direction uz-tr --split contrast --num-beams 4

Files written:
    devtest -> outputs/<S>_<direction>.txt  (+ outputs/<S>_<direction>.en.txt for P1)
    contrast -> contrast/outputs/<S>.txt  (+ contrast/outputs/<S>.en.txt for P1)
    dev     -> results/dev/<S>_<direction>_b<beams>.txt  (+ .en.txt for P1)
    run record (model, settings, GPU):
        contrast     -> contrast/outputs/<S>.json
        dev, devtest -> results/meta/<S>_<direction>_<split>_b<beams>.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

LANG = {"uz": "uzn_Latn", "tr": "tur_Latn", "en": "eng_Latn"}
DEFAULT_MODEL = "facebook/nllb-200-distilled-600M"
MAX_LEN = 256


def translate(texts, model, tokenizer, src, tgt, num_beams, batch_size, device):
    """Translate texts from src to tgt (FLORES codes). Output order = input order."""
    import torch

    tokenizer.src_lang = src
    forced_bos = tokenizer.convert_tokens_to_ids(tgt)
    if forced_bos is None or forced_bos == tokenizer.unk_token_id:
        sys.exit(f"Unknown target language token: {tgt}")

    # Longest sentences first: less padding, and an out-of-memory error shows up at once.
    order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
    result = [""] * len(texts)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        batch = [texts[i] for i in idx]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=MAX_LEN).to(device)
        with torch.inference_mode():
            out = model.generate(
                **enc,
                forced_bos_token_id=forced_bos,
                num_beams=num_beams,
                max_new_tokens=MAX_LEN,
            )
        for i, text in zip(idx, tokenizer.batch_decode(out, skip_special_tokens=True)):
            result[i] = " ".join(text.split())  # one line per sentence, no stray newlines
        print(f"  {src} -> {tgt}: {min(start + batch_size, len(order))}/{len(order)}", end="\r", flush=True)
    print()
    return result


def write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--system", choices=["P1", "D1"], required=True)
    p.add_argument("--direction", choices=["uz-tr", "tr-uz"], required=True)
    p.add_argument("--split", choices=["dev", "devtest", "contrast"], required=True)
    p.add_argument("--num-beams", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    p.add_argument("--force", action="store_true", help="overwrite an existing devtest output")
    args = p.parse_args()

    import torch
    import transformers
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    src_short, tgt_short = args.direction.split("-")
    src, tgt, eng = LANG[src_short], LANG[tgt_short], LANG["en"]
    name = f"{args.system}_{args.direction}"

    if args.split == "contrast" and args.direction != "uz-tr":
        sys.exit("The contrast tests are Uzbek -> Turkish only (use --direction uz-tr).")
    if args.split == "devtest":
        out_path = ROOT / "outputs" / f"{name}.txt"
    elif args.split == "contrast":
        out_path = ROOT / "contrast" / "outputs" / f"{args.system}.txt"
    else:
        out_path = ROOT / "results" / "dev" / f"{name}_b{args.num_beams}.txt"
    if args.split != "dev" and out_path.exists() and not args.force:
        sys.exit(f"{out_path} exists. {args.split} runs once per system; use --force only for a real rerun.")
    en_path = out_path.with_suffix(".en.txt")

    if args.split == "contrast":
        src_path = ROOT / "contrast" / f"source.{src}"
    else:
        src_path = ROOT / "data" / "flores" / f"{args.split}.{src}"
    if not src_path.exists():
        sys.exit(f"{src_path} not found. Run: python data/get_raw.py (contrast: python contrast/contrast.py source)")
    sources = src_path.read_text(encoding="utf-8").split("\n")
    if sources and sources[-1] == "":
        sources.pop()
    print(f"{name} on {args.split}: {len(sources)} sentences, beams={args.num_beams}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: no GPU found, this will be slow (Colab: Runtime > Change runtime type > GPU).")
    dtype = getattr(torch, args.dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model, dtype=dtype).to(device).eval()

    t0 = time.time()
    if args.system == "D1":
        hyp = translate(sources, model, tokenizer, src, tgt, args.num_beams, args.batch_size, device)
        english = None
    else:
        english = translate(sources, model, tokenizer, src, eng, args.num_beams, args.batch_size, device)
        hyp = translate(english, model, tokenizer, eng, tgt, args.num_beams, args.batch_size, device)
    seconds = time.time() - t0

    assert len(hyp) == len(sources), "line count changed"
    write_lines(out_path, hyp)
    if english is not None:
        write_lines(en_path, english)
    print(f"wrote {out_path.relative_to(ROOT)} ({seconds:.0f} s)")

    meta = {
        "system": args.system, "direction": args.direction, "split": args.split,
        "model": args.model, "num_beams": args.num_beams, "dtype": args.dtype,
        "batch_size": args.batch_size, "max_length": MAX_LEN,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "torch": torch.__version__, "transformers": transformers.__version__,
        "seconds": round(seconds), "sentences": len(sources),
    }
    if args.split == "contrast":
        meta_path = out_path.with_suffix(".json")  # next to the output, like the other systems
    else:
        meta_path = ROOT / "results" / "meta" / f"{name}_{args.split}_b{args.num_beams}.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    # Quick checks that help to choose settings (dev) and to catch problems early.
    from data.normalize import APOSTROPHES
    odd = sum(any(c in APOSTROPHES and c != "'" for c in line) for line in hyp)
    empty = sum(not line for line in hyp)
    same = sum(h == s for h, s in zip(hyp, sources))
    print(f"empty lines: {empty}, copies of the source: {same}, lines with a non-ASCII apostrophe: {odd}")

    if args.split == "dev":
        try:
            import sacrebleu
        except ImportError:
            print("pip install sacrebleu to see dev scores")
            return
        ref_path = ROOT / "data" / "flores" / f"dev.{tgt}"
        refs = ref_path.read_text(encoding="utf-8").split("\n")[:len(hyp)]
        print(f"dev BLEU {sacrebleu.corpus_bleu(hyp, [refs]).score:.2f}   "
              f"chrF {sacrebleu.corpus_chrf(hyp, [refs]).score:.2f}")


if __name__ == "__main__":
    main()
