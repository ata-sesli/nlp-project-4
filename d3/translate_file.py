"""D3: translate any text file with the finished model (for example Ata's contrast test).

Same decoding as the FLORES-200 devtest run (d3/translate.py): beam 4, no sampling, the length penalty
alpha chosen on FLORES dev (stored in the model file), length limit min(250, 2 * source subwords + 10).

    # the published model from Hugging Face (downloaded to runs/d3_hf/, gitignored)
    python d3/translate_file.py --hf-repo Waxech/d3-lstm-bahdanau-uz-tr --direction uz-tr \
        --input contrast/source.uzn_Latn --output contrast/outputs/D3.txt

    # or local files: the weights-only export (runs/d3/d3_model.pt) or a training checkpoint (runs/d3/best.pt)
    python d3/translate_file.py --model runs/d3/d3_model.pt --spm data/d3/spm.model --direction uz-tr \
        --input contrast/source.uzn_Latn --output contrast/outputs/D3.txt

Writes the translations (line i = line i of the input) and a run record next to them (<output>.json):
model and tokenizer hashes, Hugging Face revision, decoding settings, device, library versions, date.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from batches import load_spm  # noqa: E402
from model import Seq2Seq  # noqa: E402
from prepare_data import write_lines  # noqa: E402
from translate import DIRS, sha256, translate_all  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUN_RECORD = Path(__file__).resolve().parent / "results" / "D3_run_record.json"


def download(repo: str, folder: Path) -> tuple[Path, Path, str]:
    """d3_model.pt and spm.model from Hugging Face, pinned to the repository's current commit."""
    from huggingface_hub import HfApi, hf_hub_download
    revision = HfApi().model_info(repo).sha
    files = [Path(hf_hub_download(repo, name, revision=revision, local_dir=str(folder)))
             for name in ("d3_model.pt", "spm.model")]
    return files[0], files[1], revision


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--hf-repo", help="download d3_model.pt + spm.model from this Hugging Face repository")
    src.add_argument("--model", help="local d3_model.pt (weights-only export) or best.pt (checkpoint)")
    ap.add_argument("--spm", help="local spm.model (needed with --model)")
    ap.add_argument("--direction", choices=sorted(DIRS), required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--system", default="D3")
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=None,
                    help="length penalty; default = the one chosen on FLORES dev (stored with the model)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing output")
    args = ap.parse_args(argv)

    out_path, in_path = Path(args.output), Path(args.input)
    if out_path.exists() and not args.force:
        sys.exit(f"{out_path} exists; use --force only for a real rerun.")
    if not in_path.exists():
        sys.exit(f"{in_path} not found")

    revision = None
    if args.hf_repo:
        model_path, spm_path, revision = download(args.hf_repo, ROOT / "runs" / "d3_hf")
    else:
        if not args.spm:
            sys.exit("--model needs --spm")
        model_path, spm_path = Path(args.model), Path(args.spm)

    device = torch.device("cpu")   # a few hundred sentences at most: CPU is enough, and float32 everywhere
    ck = torch.load(model_path, map_location=device, weights_only=False)
    model = Seq2Seq(**ck["config"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    sp = load_spm(str(spm_path))

    alpha = args.alpha
    if alpha is None:
        alpha = (ck.get("decoding") or {}).get("alpha")
    if alpha is None and RUN_RECORD.exists():
        alpha = json.loads(RUN_RECORD.read_text(encoding="utf-8"))["decoding"]["alpha"]
    if alpha is None:
        sys.exit("no alpha stored with the model; pass --alpha")

    lines = in_path.read_text(encoding="utf-8").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    _, tgt = DIRS[args.direction]
    print(f"{args.system} {args.direction}: {len(lines)} sentences from {in_path}, beam {args.beam}, alpha {alpha}")
    t0 = time.time()
    hyps, hit = translate_all(model, sp, lines, tgt, args.beam, alpha, device)
    seconds = time.time() - t0
    assert len(hyps) == len(lines), "line count changed"
    write_lines(out_path, hyps)

    def rel(p: Path) -> str:
        try:
            return Path(p).resolve().relative_to(ROOT).as_posix()
        except ValueError:
            return Path(p).as_posix()

    record = {
        "system": args.system, "direction": args.direction,
        "model": "LSTM encoder-decoder + Bahdanau attention (from scratch), one model for both directions",
        "hf_repo": args.hf_repo, "hf_revision": revision,
        "model_file": rel(model_path), "model_sha256": sha256(model_path),
        "spm": rel(spm_path), "spm_sha256": sha256(spm_path),
        "input": rel(in_path), "input_sha256": sha256(in_path), "output": rel(out_path),
        "decoding": {"beam": args.beam, "alpha": alpha, "do_sample": False,
                     "max_len_rule": "min(250, 2 * source subwords + 10)", "dtype": "float32"},
        "lines": len(hyps), "empty": sum(not h for h in hyps), "hit_length_limit": hit,
        "device": "cpu", "torch": torch.__version__, "python": platform.python_version(),
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seconds": round(seconds, 1),
    }
    rec_path = out_path.with_suffix(".json")
    rec_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_path} and {rec_path.name} ({seconds:.0f} s); empty lines: {record['empty']}, "
          f"hit the length limit: {hit}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
