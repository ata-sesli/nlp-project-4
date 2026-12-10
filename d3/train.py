"""D3 step 2: train the LSTM + Bahdanau attention model on clean TIL, both directions at once.

  python d3/train.py --data data/d3 --out runs/d3

Teacher forcing, label smoothing 0.1, Adam, gradient clipping, mixed precision on GPU, token-based batches.
After every epoch the model translates FLORES dev in both directions (greedy, fast) and the checkpoint
with the best average chrF is kept as best.pt; the learning rate is halved when dev chrF stops improving,
and training stops after --patience epochs without improvement. FLORES dev is only used to choose the
checkpoint, never for training. Logs: train_log.jsonl (every 100 steps), dev_scores.jsonl (every epoch).
If the run stops (Kaggle time limit), run it again with --resume to continue from last.pt.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from batches import build_examples, collate, encode_sources, load_spm, token_batches  # noqa: E402
from model import Seq2Seq, count_parameters  # noqa: E402
from prepare_data import read_lines  # noqa: E402


def log_jsonl(path: Path, rec: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def evaluate(model, sp, data_dir: Path, device, max_sents: int | None, batch: int = 64) -> dict:
    import sacrebleu
    model.eval()
    res = {}
    text = {l: read_lines(data_dir / f"flores_dev.{l}") for l in ("uz", "tr")}
    for direction, (s, t) in {"uz-tr": ("uz", "tr"), "tr-uz": ("tr", "uz")}.items():
        src_lines, refs = text[s][:max_sents], text[t][:max_sents]
        srcs = encode_sources(sp, src_lines, t)
        order = sorted(range(len(srcs)), key=lambda i: len(srcs[i]))
        hyps = [""] * len(srcs)
        for k in range(0, len(order), batch):
            idx = order[k:k + batch]
            L = max(len(srcs[i]) for i in idx)
            S = torch.zeros((len(idx), L), dtype=torch.long)
            for r, i in enumerate(idx):
                S[r, : len(srcs[i])] = torch.tensor(srcs[i])
            lens = torch.tensor([len(srcs[i]) for i in idx])
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                outs = model.greedy(S.to(device), lens, sp.bos_id(), sp.eos_id(),
                                    max_len=min(250, 2 * L + 10))
            for i, o in zip(idx, outs):
                hyps[i] = sp.decode(o)
        res[direction] = {"chrf": sacrebleu.corpus_chrf(hyps, [refs]).score,
                          "bleu": sacrebleu.corpus_bleu(hyps, [refs]).score, "sentences": len(hyps),
                          "example": hyps[0][:200]}
    res["avg_chrf"] = (res["uz-tr"]["chrf"] + res["tr-uz"]["chrf"]) / 2
    model.train()
    return res


def save(path: Path, model, opt, scaler, state: dict, args) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "config": model.config, "optimizer": opt.state_dict(),
                "scaler": scaler.state_dict(), "state": state, "args": vars(args),
                "rng": {"python": random.getstate(), "torch": torch.get_rng_state()}}, tmp)
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/d3")
    ap.add_argument("--out", default="runs/d3")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--max-tokens", type=int, default=8000, help="padded tokens per batch")
    ap.add_argument("--max-len", type=int, default=200, help="longer sentences (in subwords) are skipped")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr", type=float, default=3e-5)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--emb", type=int, default=512)
    ap.add_argument("--enc-hidden", type=int, default=512)
    ap.add_argument("--dec-hidden", type=int, default=1024)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--attn", type=int, default=512)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--eval-sents", type=int, default=None, help="dev sentences per direction (default all)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=None, help="stop after this many updates (smoke test)")
    ap.add_argument("--time-limit-hours", type=float, default=11.0, help="save and stop before Kaggle's limit")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args(argv)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    data_dir, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sp = load_spm(str(data_dir / "spm.model"))
    uz, tr = read_lines(data_dir / "train.uz"), read_lines(data_dir / "train.tr")
    examples, skipped = build_examples(sp, uz, tr, args.max_len)
    print(f"{len(examples)} training examples (both directions), {skipped} skipped as longer than {args.max_len}")

    model = Seq2Seq(sp.get_piece_size(), args.emb, args.enc_hidden, args.layers, args.dec_hidden, args.layers,
                    args.attn, args.dropout, pad_id=sp.pad_id()).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    state = {"epoch": 0, "step": 0, "best": -1.0, "bad_epochs": 0, "lr": args.lr, "done": False}
    if args.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        state = ck["state"]
        random.setstate(ck["rng"]["python"])
        torch.set_rng_state(ck["rng"]["torch"])
        print(f"resumed from epoch {state['epoch']}, step {state['step']}, best dev chrF {state['best']:.2f}")
    if state.get("done"):
        print("training already finished (best.pt is final)")
        return
    target_tokens = sum(len(ex[1]) for ex in examples)
    run_info = {"parameters": count_parameters(model), "device": str(device),
                "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                "torch": torch.__version__, "python": platform.python_version(), "examples": len(examples),
                "target_tokens_per_epoch": target_tokens, "skipped_too_long": skipped, "args": vars(args)}
    with open(out / "run_info.json", "w", encoding="utf-8") as f:
        json.dump(run_info, f, indent=2)
    print(f"{run_info['parameters'] / 1e6:.1f}M parameters on {run_info['gpu'] or device}")

    t_start = time.time()
    model.train()
    while state["epoch"] < args.epochs:
        batches = token_batches(examples, args.max_tokens, seed=args.seed + state["epoch"])
        start_b = state.get("batch_in_epoch", 0)
        if start_b:
            print(f"epoch {state['epoch'] + 1}: skipping the {start_b} batches done before the stop", flush=True)
        tokens_seen, loss_sum, t_log, t_epoch = 0, 0.0, time.time(), time.time()
        for b_pos, b_idx in enumerate(batches):
            if b_pos < start_b:
                continue
            S, lens, T_in, T_out = collate(examples, b_idx, sp.bos_id(), sp.pad_id())
            S, T_in, T_out = S.to(device), T_in.to(device), T_out.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(S, lens, T_in)
                loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), T_out.view(-1),
                                       ignore_index=sp.pad_id(), label_smoothing=args.label_smoothing)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            scaler.step(opt)
            scaler.update()
            state["step"] += 1
            state["batch_in_epoch"] = b_pos + 1
            n_tok = int((T_out != sp.pad_id()).sum())
            tokens_seen += n_tok
            loss_sum += float(loss.detach()) * n_tok
            if state["step"] % 100 == 0:
                done = b_pos + 1 - start_b
                rec = {"step": state["step"], "epoch": state["epoch"] + 1, "batch": b_pos + 1,
                       "batches_per_epoch": len(batches), "loss": loss_sum / max(1, tokens_seen),
                       "lr": opt.param_groups[0]["lr"], "tokens_per_s": tokens_seen / (time.time() - t_log),
                       "elapsed_min": (time.time() - t_start) / 60,
                       "epoch_min_left": (time.time() - t_epoch) / done * (len(batches) - b_pos - 1) / 60}
                log_jsonl(out / "train_log.jsonl", rec)
                print(json.dumps(rec), flush=True)
                tokens_seen, loss_sum, t_log = 0, 0.0, time.time()
            out_of_time = (time.time() - t_start) / 3600 > args.time_limit_hours
            if (args.max_steps and state["step"] >= args.max_steps) or out_of_time:
                save(out / "last.pt", model, opt, scaler, state, args)
                if not (out / "best.pt").exists():
                    save(out / "best.pt", model, opt, scaler, state, args)
                print("stopped early (max steps or time limit); --resume continues from last.pt")
                return
        state["epoch"] += 1
        state["batch_in_epoch"] = 0
        scores = evaluate(model, sp, data_dir, device, args.eval_sents)
        improved = scores["avg_chrf"] > state["best"]
        log_jsonl(out / "dev_scores.jsonl", {"epoch": state["epoch"], "step": state["step"], **scores,
                                             "lr": opt.param_groups[0]["lr"], "improved": improved})
        print(f"epoch {state['epoch']}: dev chrF uz-tr {scores['uz-tr']['chrf']:.2f}, tr-uz "
              f"{scores['tr-uz']['chrf']:.2f} (best before {state['best']:.2f})", flush=True)
        if improved:
            state["best"], state["bad_epochs"] = scores["avg_chrf"], 0
            save(out / "best.pt", model, opt, scaler, state, args)
        else:
            state["bad_epochs"] += 1
            for g in opt.param_groups:
                g["lr"] = max(args.min_lr, g["lr"] / 2)
        state["lr"] = opt.param_groups[0]["lr"]
        if state["bad_epochs"] >= args.patience:
            state["done"] = True
        save(out / "last.pt", model, opt, scaler, state, args)
        if state["done"]:
            print(f"no improvement for {args.patience} epochs: stopping")
            break
    state["done"] = True
    save(out / "last.pt", model, opt, scaler, state, args)
    print(f"finished. best dev chrF (average of both directions): {state['best']:.2f} -> {out / 'best.pt'}")


if __name__ == "__main__":
    main()
