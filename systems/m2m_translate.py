"""M2M100-418M translation, direct (M2M-D) and pivot through English (M2M-P).

    M2M-D: source -> target
    M2M-P: source -> English -> target   (English step saved, not scored)

One model and the same settings for both routes, as D1/P1 with NLLB, so the only difference is the route.
Settings are D1/P1's: beam 4, no sampling, max_new_tokens 256, inputs truncated at 256 tokens, batch 16, float32.

Usage (from the repository root, on a GPU):

    # sanity check on FLORES dev (nothing goes to outputs/; results/dev/ is not committed)
    python systems/m2m_translate.py --system M2M-D --direction uz-tr --split dev
    python systems/m2m_translate.py --system M2M-P --direction uz-tr --split dev --limit 50

    # final run on devtest, once per system and direction
    python systems/m2m_translate.py --system M2M-D --direction uz-tr --split devtest

    # contrast tests (contrast/README.md): 40 Uzbek sentences, uz-tr only, same settings
    python systems/m2m_translate.py --system M2M-D --direction uz-tr --split contrast

Files written:
    devtest -> outputs/<S>_<direction>.txt  (+ outputs/<S>_<direction>.en.txt for M2M-P)
               results/meta/<S>_<direction>_devtest_b<beams>.json  (model, revision, settings, GPU, date)
    dev     -> results/dev/<S>_<direction>_b<beams>[_first<N>].txt  (+ .en.txt, .json)
    contrast -> contrast/outputs/<S>.txt  (+ <S>.en.txt for M2M-P, <S>.json run record)
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hf_mt  # noqa: E402

DEFAULT_MODEL = "facebook/m2m100_418M"
LANG = {"uz": "uz", "tr": "tr", "en": "en"}   # M2M100 language codes


def lang_id(tokenizer, code: str) -> int:
    """Id of the M2M100 language token (__uz__ etc.), checked so a wrong code fails at once."""
    tid = tokenizer.convert_tokens_to_ids(f"__{code}__")
    if tid is None or tid == tokenizer.unk_token_id:
        sys.exit(f"M2M100 has no language token for '{code}'")
    return tid


def step(texts, model, tokenizer, device, args, src, tgt):
    tokenizer.src_lang = LANG[src]
    return hf_mt.translate(texts, model, tokenizer, device, num_beams=args.num_beams, batch_size=args.batch_size,
                           forced_bos=lang_id(tokenizer, LANG[tgt]), label=f"{src} -> {tgt}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--system", choices=["M2M-D", "M2M-P"], required=True)
    p.add_argument("--direction", choices=["uz-tr", "tr-uz"], required=True)
    p.add_argument("--split", choices=["dev", "devtest", "contrast"], required=True)
    p.add_argument("--num-beams", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    p.add_argument("--limit", type=int, default=None, help="first N dev lines only (a quick check)")
    p.add_argument("--force", action="store_true", help="overwrite an existing devtest output")
    args = p.parse_args(argv)

    src, tgt = args.direction.split("-")
    name = hf_mt.output_name(args.system, args.direction, args.split)
    out_path, en_path, meta_path = hf_mt.output_paths(name, args.split, args.num_beams, args.limit, args.force)
    sources = hf_mt.load_sources(args.split, src, args.limit)
    print(f"{name} on {args.split}: {len(sources)} sentences, beams={args.num_beams}")

    device = hf_mt.device_and_warning()
    model, tokenizer = hf_mt.load_model(args.model, args.dtype, device)

    t0 = time.time()
    if args.system == "M2M-D":
        english = None
        hyp = step(sources, model, tokenizer, device, args, src, tgt)
    else:
        english = step(sources, model, tokenizer, device, args, src, "en")
        hyp = step(english, model, tokenizer, device, args, "en", tgt)
    seconds = time.time() - t0

    meta = hf_mt.run_record(system=args.system, direction=args.direction, split=args.split, models=[args.model],
                            revisions=[hf_mt.revision(args.model)], args=args, device=device, seconds=seconds,
                            sentences=len(sources))
    hf_mt.finish(hyp, english, sources, out_path, en_path, meta_path, meta, args.split, tgt)


if __name__ == "__main__":
    main()
