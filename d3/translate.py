"""D3 step 3: translate FLORES with beam search (beam 4, the same as the NLLB baselines).

  python d3/translate.py --ckpt runs/d3/best.pt --spm data/d3/spm.model --flores-dir data/flores --out outputs

1. Chooses the length penalty alpha on FLORES dev (never on devtest): the alpha with the best average chrF.
2. Translates every FLORES devtest sentence in both directions -> outputs/D3_uz-tr.txt, outputs/D3_tr-uz.txt
   (line i = row i of data/flores/devtest.tsv, the order all systems use), and dev -> outputs/dev/.
3. Writes outputs/D3_run_record.json: checkpoint and tokenizer hashes, settings, dev scores per alpha, how
   many outputs hit the length limit, GPU, library versions and date.
4. Saves a weights-only copy (runs/d3/d3_model.pt) for Hugging Face.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from batches import encode_sources, load_spm  # noqa: E402
from model import Seq2Seq  # noqa: E402
from prepare_data import read_tsv, write_lines  # noqa: E402

LANG = {"uz": "uzn_Latn", "tr": "tur_Latn"}
DIRS = {"uz-tr": ("uz", "tr"), "tr-uz": ("tr", "uz")}


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def translate_all(model, sp, lines: list[str], tgt: str, beam: int, alpha: float, device) -> tuple[list[str], int]:
    srcs = encode_sources(sp, lines, tgt)
    out, hit = [], 0
    t0 = time.time()
    for k, ids in enumerate(srcs, start=1):
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            toks, at_limit = model.beam_search(ids, sp.bos_id(), sp.eos_id(), beam=beam,
                                               max_len=min(250, 2 * len(ids) + 10), alpha=alpha)
        hit += int(at_limit)
        out.append(sp.decode(toks))
        if k % 200 == 0:
            print(f"    {k}/{len(srcs)} ({(time.time() - t0) / k:.2f} s per sentence)", flush=True)
    return out, hit


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="runs/d3/best.pt")
    ap.add_argument("--spm", default="data/d3/spm.model")
    ap.add_argument("--flores-dir", default="data/flores")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--system", default="D3")
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--alphas", default="0.0,0.6,1.0")
    ap.add_argument("--tune-sents", type=int, default=300, help="dev sentences per direction for choosing alpha")
    ap.add_argument("--limit", type=int, default=None, help="only N sentences (smoke tests)")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args(argv)
    import sacrebleu

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = Seq2Seq(**ck["config"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    sp = load_spm(args.spm)
    dev = read_tsv(Path(args.flores_dir) / "dev.tsv")
    test = read_tsv(Path(args.flores_dir) / "devtest.tsv")
    if args.limit:
        dev, test = dev[: args.limit], test[: args.limit]

    tuning = {}
    for alpha in [float(a) for a in args.alphas.split(",")]:
        scores = {}
        for d, (s, t) in DIRS.items():
            rows = dev[: args.tune_sents]
            hyps, _ = translate_all(model, sp, [r[LANG[s]] for r in rows], t, args.beam, alpha, device)
            scores[d] = sacrebleu.corpus_chrf(hyps, [[r[LANG[t]] for r in rows]]).score
        scores["avg"] = (scores["uz-tr"] + scores["tr-uz"]) / 2
        tuning[str(alpha)] = scores
        print(f"alpha {alpha}: dev chrF {scores}", flush=True)
    best_alpha = float(max(tuning, key=lambda a: tuning[a]["avg"]))
    print(f"chosen alpha {best_alpha}")

    out = Path(args.out)
    record = {"system": args.system, "model": "LSTM encoder-decoder + Bahdanau attention (from scratch), "
              "one model for both directions with target tags", "checkpoint": args.ckpt,
              "checkpoint_sha256": sha256(args.ckpt), "checkpoint_epoch": ck["state"].get("epoch"),
              "spm": args.spm, "spm_sha256": sha256(args.spm), "decoding": {"beam": args.beam, "alpha": best_alpha,
              "do_sample": False, "max_len_rule": "min(250, 2 * source subwords + 10)"},
              "alpha_tuning_on_dev": tuning, "dev": {}, "devtest": {}, "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
              time.gmtime()), "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
              "torch": torch.__version__, "sacrebleu": sacrebleu.__version__, "python": platform.python_version(),
              "train_args": ck.get("args")}
    rec_path = Path(args.flores_dir) / "flores_record.json"
    if rec_path.exists():
        record["flores_revision"] = json.loads(rec_path.read_text(encoding="utf-8")).get("revision")
    for split, rows, folder in (("dev", dev, out / "dev"), ("devtest", test, out)):
        for d, (s, t) in DIRS.items():
            print(f"{split} {d}: {len(rows)} sentences", flush=True)
            hyps, hit = translate_all(model, sp, [r[LANG[s]] for r in rows], t, args.beam, best_alpha, device)
            path = folder / f"{args.system}_{d}.txt"
            write_lines(path, hyps)
            entry = {"file": str(path), "lines": len(hyps), "hit_length_limit": hit, "empty": sum(not h for h in hyps),
                     "sha256": sha256(path)}
            if split == "dev":
                refs = [r[LANG[t]] for r in rows]
                entry["chrf"] = sacrebleu.corpus_chrf(hyps, [refs]).score
                entry["bleu"] = sacrebleu.corpus_bleu(hyps, [refs]).score
            record[split][d] = entry
    with open(out / f"{args.system}_run_record.json", "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
    export = Path(args.ckpt).with_name("d3_model.pt")
    torch.save({"model": model.state_dict(), "config": model.config, "decoding": record["decoding"]}, export)
    print(f"outputs in {out}; record {out / (args.system + '_run_record.json')}; weights-only copy {export}")


if __name__ == "__main__":
    main()
