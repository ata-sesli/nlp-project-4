"""P2: a second pivot through English, built from Helsinki-NLP opus-mt (MarianMT) models.

    uz-tr: opus-mt-trk-en (Turkic -> English)  then  opus-mt-tc-big-en-tr (English -> Turkish)
    tr-uz: opus-mt-tr-en (Turkish -> English)  then  opus-mt-en-trk with ">>uzb_Latn<<" (English -> Uzbek)

It tests the pivot route with another model family than NLLB. The English step is saved, not scored.
opus-mt-en-trk writes 24 Turkic languages and needs the target token at the start of every input.
Settings are D1/P1's: beam 4, no sampling, max_new_tokens 256, inputs truncated at 256 tokens, batch 16, float32.

Usage (from the repository root, on a GPU):

    python systems/opus_translate.py --direction uz-tr --split dev
    python systems/opus_translate.py --direction uz-tr --split devtest
    python systems/opus_translate.py --direction uz-tr --split contrast   # contrast tests, uz-tr only

Files written:
    devtest -> outputs/P2_<direction>.txt + outputs/P2_<direction>.en.txt
               results/meta/P2_<direction>_devtest_b<beams>.json  (both models and revisions, settings, GPU, date)
    dev     -> results/dev/P2_<direction>_b<beams>[_first<N>].txt  (+ .en.txt, .json)
    contrast -> contrast/outputs/P2.txt + P2.en.txt + P2.json
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hf_mt  # noqa: E402

SYSTEM = "P2"
# direction -> ((step 1 model, input prefix), (step 2 model, input prefix))
MODELS = {
    "uz-tr": (("Helsinki-NLP/opus-mt-trk-en", ""), ("Helsinki-NLP/opus-mt-tc-big-en-tr", "")),
    "tr-uz": (("Helsinki-NLP/opus-mt-tr-en", ""), ("Helsinki-NLP/opus-mt-en-trk", ">>uzb_Latn<< ")),
}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--direction", choices=["uz-tr", "tr-uz"], required=True)
    p.add_argument("--split", choices=["dev", "devtest", "contrast"], required=True)
    p.add_argument("--num-beams", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    p.add_argument("--limit", type=int, default=None, help="first N dev lines only (a quick check)")
    p.add_argument("--force", action="store_true", help="overwrite an existing devtest output")
    args = p.parse_args(argv)

    src, tgt = args.direction.split("-")
    name = hf_mt.output_name(SYSTEM, args.direction, args.split)
    out_path, en_path, meta_path = hf_mt.output_paths(name, args.split, args.num_beams, args.limit, args.force)
    sources = hf_mt.load_sources(args.split, src, args.limit)
    print(f"{name} on {args.split}: {len(sources)} sentences, beams={args.num_beams}")

    device = hf_mt.device_and_warning()
    models, revisions, texts, english = [], [], sources, None
    t0 = time.time()
    for (model_id, prefix), (a, b) in zip(MODELS[args.direction], [(src, "en"), ("en", tgt)]):
        model, tokenizer = hf_mt.load_model(model_id, args.dtype, device)
        texts = hf_mt.translate(texts, model, tokenizer, device, num_beams=args.num_beams,
                                batch_size=args.batch_size, prefix=prefix, label=f"{a} -> {b}")
        models.append(model_id)
        revisions.append(hf_mt.revision(model_id))
        if b == "en":
            english = texts
        del model
    seconds = time.time() - t0

    meta = hf_mt.run_record(system=SYSTEM, direction=args.direction, split=args.split, models=models,
                            revisions=revisions, args=args, device=device, seconds=seconds, sentences=len(sources))
    meta["input_prefix"] = {m: pre for (m, pre) in MODELS[args.direction] if pre}
    hf_mt.finish(texts, english, sources, out_path, en_path, meta_path, meta, args.split, tgt)


if __name__ == "__main__":
    main()
