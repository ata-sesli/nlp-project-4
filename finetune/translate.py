"""Translate a file line by line with an NLLB model (a local folder or a Hugging Face id).

The output follows outputs/README.md: exactly one line per input line, UTF-8, in the same order.
Final outputs use beam search (4 beams); train.py uses the same code with greedy decoding for
choosing checkpoints on FLORES-200 dev.

Usage (from the repository root):
    python finetune/translate.py --model finetune/runs/D2_uz-tr/best --direction uz-tr \
        --input contrast/source.uzn_Latn --output contrast/outputs/D2.txt
    python finetune/translate.py --model akifkulll/nllb-600m-uz-tr-opus --direction uz-tr \
        --input data/flores/devtest.uzn_Latn --output outputs/D2_uz-tr.txt --devtest

FLORES-200 devtest is the test set: every system translates it once, after its settings are
fixed on dev. The script refuses a devtest input unless --devtest is given.
"""

import argparse
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from finetune.common import LANG, read_lines, translate_in_length_order, write_lines  # noqa: E402


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load(model_name: str, device: torch.device):
    """Tokenizer and model in eval mode on device (weights stay in float32)."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
    model.eval()
    return tokenizer, model


@torch.no_grad()
def translate_batch(
    model,
    tokenizer,
    sentences: list[str],
    src_lang: str,
    tgt_lang: str,
    num_beams: int = 4,
    max_new_tokens: int = 256,
    bf16: bool = False,
    max_input_len: int = 512,
) -> list[str]:
    """Translate one batch; src_lang/tgt_lang are NLLB codes (uzn_Latn, tur_Latn).
    The first generated token is forced to the target language tag."""
    tokenizer.src_lang = src_lang
    device = next(model.parameters()).device
    enc = tokenizer(sentences, return_tensors="pt", padding=True, truncation=True, max_length=max_input_len)
    enc = {k: v.to(device) for k, v in enc.items()}
    use_bf16 = bf16 and device.type == "cuda"
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        out = model.generate(
            **enc,
            forced_bos_token_id=tokenizer.convert_tokens_to_ids(tgt_lang),
            num_beams=num_beams,
            do_sample=False,
            max_new_tokens=max_new_tokens,
        )
    return tokenizer.batch_decode(out, skip_special_tokens=True)


def translate_lines(model, tokenizer, lines, src_lang, tgt_lang, batch_size=32, **gen) -> list[str]:
    """Translate a list of sentences, batched by length, in the original order."""
    return translate_in_length_order(
        lines, lambda batch: translate_batch(model, tokenizer, batch, src_lang, tgt_lang, **gen), batch_size
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="local folder (e.g. finetune/runs/D2_uz-tr/best) or HF id")
    p.add_argument("--direction", required=True, choices=["uz-tr", "tr-uz"])
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--beams", type=int, default=4)
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--bf16", action="store_true", help="bf16 autocast on GPU (final outputs: leave off)")
    p.add_argument("--device", default="auto")
    p.add_argument("--devtest", action="store_true", help="allow FLORES-200 devtest input (the one final run)")
    args = p.parse_args()

    if "devtest" in args.input.name and not args.devtest:
        sys.exit("FLORES-200 devtest is the test set: run it once, after the settings are final, with --devtest.")

    src, tgt = args.direction.split("-")
    lines = read_lines(args.input)
    device = pick_device(args.device)
    tokenizer, model = load(args.model, device)
    print(f"translating {len(lines)} lines {LANG[src]} -> {LANG[tgt]} with {args.model} on {device}")
    start = time.time()
    hyps = translate_lines(
        model, tokenizer, lines, LANG[src], LANG[tgt], batch_size=args.batch_size,
        num_beams=args.beams, max_new_tokens=args.max_new_tokens, bf16=args.bf16,
    )
    write_lines(args.output, hyps, expected=len(lines))
    print(f"wrote {args.output} ({len(hyps)} lines, {time.time() - start:.0f} s)")


if __name__ == "__main__":
    main()
