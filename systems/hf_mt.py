"""Shared code of the Hugging Face translation systems M2M-D, M2M-P (m2m_translate.py) and P2 (opus_translate.py).

The settings and file layout follow systems/nllb_translate.py (D1/P1), so the scorer picks the outputs up
with no change: beam search, no sampling, max_new_tokens 256, inputs truncated at 256 tokens, batch 16,
float32, longest sentences first, one line per sentence.
"""

import datetime
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FLORES = {"uz": "uzn_Latn", "tr": "tur_Latn", "en": "eng_Latn"}
MAX_LEN = 256
SEED_NOTE = "beam search without sampling is deterministic; no seed was set and none is needed"


def translate(texts, model, tokenizer, device, *, num_beams, batch_size, forced_bos=None, prefix="", label=""):
    """Translate texts with one seq2seq model. Output order = input order.

    forced_bos: target-language token id forced as the first generated token (NLLB, M2M100); None for Marian.
    prefix: text put before every input (opus-mt multi-target models need ">>uzb_Latn<< ").
    """
    import torch

    order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
    result = [""] * len(texts)
    extra = {"forced_bos_token_id": forced_bos} if forced_bos is not None else {}
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        batch = [prefix + texts[i] for i in idx]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=MAX_LEN).to(device)
        with torch.inference_mode():
            out = model.generate(**enc, num_beams=num_beams, do_sample=False, max_new_tokens=MAX_LEN, **extra)
        for i, text in zip(idx, tokenizer.batch_decode(out, skip_special_tokens=True)):
            result[i] = " ".join(text.split())
        print(f"  {label}: {min(start + batch_size, len(order))}/{len(order)}", end="\r", flush=True)
    print()
    return result


def read_lines(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def output_name(system: str, direction: str, split: str) -> str:
    """File name stem: <system>_<direction> for FLORES, <system> for the contrast tests (uz-tr only)."""
    if split == "contrast":
        if direction != "uz-tr":
            sys.exit("the contrast tests are Uzbek -> Turkish only: use --direction uz-tr")
        return system
    return f"{system}_{direction}"


def output_paths(name: str, split: str, num_beams: int, limit: int | None, force: bool) -> tuple[Path, Path, Path]:
    """(output, English step, run record). devtest and contrast are written once: an existing output needs --force.

    contrast -> contrast/outputs/<system>.txt (+ .en.txt) and contrast/outputs/<system>.json, the layout of
    contrast/README.md; contrast/contrast.py scores the .txt files and skips .en.txt.
    """
    if split in ("devtest", "contrast"):
        if limit:
            sys.exit(f"--limit is only for dev pilots, not for {split}")
        if split == "devtest":
            out = ROOT / "outputs" / f"{name}.txt"
            meta = ROOT / "results" / "meta" / f"{name}_devtest_b{num_beams}.json"
        else:
            out = ROOT / "contrast" / "outputs" / f"{name}.txt"
            meta = out.with_suffix(".json")
        if out.exists() and not force:
            sys.exit(f"{out} exists. {split} runs once per system; use --force only for a real rerun.")
    else:
        tag = f"_first{limit}" if limit else ""
        out = ROOT / "results" / "dev" / f"{name}_b{num_beams}{tag}.txt"
        meta = out.with_suffix(".json")
    return out, out.with_suffix(".en.txt"), meta


def load_sources(split: str, src: str, limit: int | None) -> list[str]:
    if split == "contrast":
        path = ROOT / "contrast" / f"source.{FLORES[src]}"
        if not path.exists():
            sys.exit(f"{path} not found. Run: python contrast/contrast.py source")
        return read_lines(path)
    path = ROOT / "data" / "flores" / f"{split}.{FLORES[src]}"
    if not path.exists():
        sys.exit(f"{path} not found. Run: python data/get_raw.py")
    lines = read_lines(path)
    return lines[:limit] if limit else lines


def load_model(model_id: str, dtype_name: str, device: str):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id, dtype=getattr(torch, dtype_name)).to(device).eval()
    return model, tokenizer


def revision(model_id: str) -> str | None:
    """The Hub commit hash of the local copy the model was loaded from (the snapshot folder's name)."""
    from huggingface_hub import snapshot_download

    try:
        return Path(snapshot_download(model_id, local_files_only=True)).name
    except Exception:  # noqa: BLE001 - a missing revision must not lose a finished translation
        return None


def device_and_warning() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    print("WARNING: no GPU found, this will be slow (Colab: Runtime > Change runtime type > GPU).")
    return "cpu"


def run_record(*, system, direction, split, models, revisions, args, device, seconds, sentences) -> dict:
    """The keys of Elif's records (results/meta/D1_*), plus the model revisions and the date."""
    import torch
    import transformers

    return {
        "system": system, "direction": direction, "split": split,
        "model": models[0] if len(models) == 1 else models,
        "model_revision": revisions[0] if len(revisions) == 1 else revisions,
        "num_beams": args.num_beams, "do_sample": False, "dtype": args.dtype, "batch_size": args.batch_size,
        "max_length": MAX_LEN,
        "seed": None, "seed_note": SEED_NOTE,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "torch": torch.__version__, "transformers": transformers.__version__,
        "seconds": round(seconds), "sentences": sentences,
        "date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def finish(hyp, english, sources, out_path, en_path, meta_path, meta, split, tgt) -> None:
    """Write the outputs and the run record, print quick checks (and dev scores)."""
    assert len(hyp) == len(sources), "line count changed"
    write_lines(out_path, hyp)
    if english is not None:
        write_lines(en_path, english)
    write_json(meta_path, meta)
    print(f"wrote {out_path.relative_to(ROOT)} and {meta_path.relative_to(ROOT)} ({meta['seconds']} s)")
    empty = sum(not line for line in hyp)
    same = sum(h == s for h, s in zip(hyp, sources))
    print(f"empty lines: {empty}, copies of the source: {same}")
    if split == "dev":
        import sacrebleu

        refs = read_lines(ROOT / "data" / "flores" / f"dev.{FLORES[tgt]}")[:len(hyp)]
        print(f"dev BLEU {sacrebleu.corpus_bleu(hyp, [refs]).score:.2f}   "
              f"chrF {sacrebleu.corpus_chrf(hyp, [refs]).score:.2f}")


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
