"""Fine-tune NLLB-200 (distilled 600M) on data/clean/train.tsv.

    --direction uz-tr | tr-uz   D2: one model per direction
    --direction both            M: one model for both directions; every pair is used twice,
                                each copy tokenized with its own source and target language tags

Checkpoints are chosen by chrF on FLORES-200 dev (greedy decoding, sacreBLEU), evaluated at step 0
(the model before fine-tuning) and every --eval_steps steps; for M the score is the mean of the two
directions. Only the best checkpoint is kept, in <output_dir>/best (it is the base model if step 0
stays best). Every evaluation is appended to finetune/logs/<run_name>.csv, and the settings and the
outcome are written to finetune/logs/<run_name>.json; both go into git. FLORES-200 devtest is never
read here.

Usage (from the repository root; see finetune/README.md for the settings we used):
    python finetune/train.py --direction uz-tr --bf16
    python finetune/train.py --direction both --eval_steps 1000 --bf16
"""

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import sacrebleu
import torch
import transformers
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrainerCallback,
    set_seed,
)
from transformers.models.m2m_100.modeling_m2m_100 import shift_tokens_right

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from finetune.common import (  # noqa: E402
    BASE_MODEL, DEV_TSV, DIRECTIONS, FLORES_DIR, LANG, LOGS_DIR, RUNS_DIR, TRAIN_TSV,
    BestTracker, append_log, build_examples, default_run_name, eval_directions, flores_file,
    group_by_langs, read_lines, read_pairs, start_log, steps_per_epoch, utc_now, within_max_len,
)
from finetune.translate import translate_lines  # noqa: E402


class Seq2SeqCollator(DataCollatorForSeq2Seq):
    """Pads like DataCollatorForSeq2Seq and always adds decoder_input_ids (labels shifted right,
    starting with the decoder start token). NLLB's model class in transformers 5 builds them only
    when it receives the labels, and with label smoothing the Trainer keeps the labels to itself."""

    def __call__(self, features, return_tensors=None):
        batch = super().__call__(features, return_tensors)
        if "labels" in batch and "decoder_input_ids" not in batch:
            config = self.model.config
            batch["decoder_input_ids"] = shift_tokens_right(
                batch["labels"], config.pad_token_id, config.decoder_start_token_id
            )
        return batch


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--direction", required=True, choices=DIRECTIONS)
    p.add_argument("--model", default=BASE_MODEL)
    p.add_argument("--output_dir", type=Path, help="default: finetune/runs/<run_name>")
    p.add_argument("--run_name", help="default: D2_<direction> or M_both, plus --tag")
    p.add_argument("--tag", default="", help="suffix for the run name, e.g. no-tanzil or lr2e-5")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--batch_size", type=int, default=32, help="per-device batch size")
    p.add_argument("--grad_accum", type=int, default=1, help="effective batch = batch_size * grad_accum")
    p.add_argument("--max_len", type=int, default=192, help="pairs with a longer side (in tokens) are dropped")
    p.add_argument("--eval_steps", type=int, default=500)
    p.add_argument("--patience", type=int, default=4,
                   help="stop after this many evaluations without a better chrF (0: never stop early)")
    p.add_argument("--warmup_steps", type=int, default=500)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bf16", action="store_true", help="bf16 mixed precision (A100)")
    p.add_argument("--exclude_corpus", action="append", default=[], help="drop a corpus, e.g. Tanzil (repeatable)")
    p.add_argument("--eval_batch_size", type=int, default=64)
    p.add_argument("--loss_eval_batch_size", type=int, default=16,
                   help="batch size for the dev-loss pass; its full-vocabulary logits need ~6 GB per 32 x 192 tokens")
    p.add_argument("--eval_max_new_tokens", type=int, default=256)
    p.add_argument("--train_file", type=Path, default=TRAIN_TSV)
    p.add_argument("--dev_file", type=Path, default=DEV_TSV)
    p.add_argument("--flores_dir", type=Path, default=FLORES_DIR)
    p.add_argument("--logs_dir", type=Path, default=LOGS_DIR)
    # quick checks only (smoke tests); leave unset for real runs
    p.add_argument("--max_steps", type=int, default=-1)
    p.add_argument("--max_train_pairs", type=int, default=0)
    p.add_argument("--flores_limit", type=int, default=0)
    args = p.parse_args(argv)
    args.run_name = args.run_name or default_run_name(args.direction, args.tag)
    args.output_dir = args.output_dir or RUNS_DIR / args.run_name
    return args


def tokenize(tokenizer, rows, direction: str, max_len: int) -> tuple[list[dict], int]:
    """Tokenize every example with its own language tags; drop pairs longer than max_len.
    Returns the features (input_ids, attention_mask, labels) and the number dropped."""
    features, dropped = [], 0
    for (src_lang, tgt_lang), group in group_by_langs(build_examples(rows, direction)).items():
        tokenizer.src_lang, tokenizer.tgt_lang = src_lang, tgt_lang
        enc = tokenizer([e.src for e in group], text_target=[e.tgt for e in group])
        keep = within_max_len([len(x) for x in enc["input_ids"]], [len(x) for x in enc["labels"]], max_len)
        for ids, mask, labels, ok in zip(enc["input_ids"], enc["attention_mask"], enc["labels"], keep):
            if ok:
                features.append({"input_ids": ids, "attention_mask": mask, "labels": labels})
        dropped += keep.count(False)
    return features, dropped


class FloresChrF(TrainerCallback):
    """After every evaluation (dev.tsv loss), translate FLORES-200 dev greedily, log chrF, keep the best
    checkpoint and stop early when chrF has not improved for `patience` evaluations."""

    def __init__(self, args, tokenizer, flores: dict[str, tuple[list[str], list[str]]]):
        self.args = args
        self.tokenizer = tokenizer
        self.flores = flores  # direction -> (sources, references)
        self.tracker = BestTracker(args.patience)
        self.log_path = args.logs_dir / f"{args.run_name}.csv"
        self.best_dir = args.output_dir / "best"
        self.last_train_loss = None
        self.start = time.time()
        self.signature = None
        start_log(self.log_path)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            self.last_train_loss = logs["loss"]

    def on_evaluate(self, args, state, control, metrics=None, model=None, **kwargs):
        was_training = model.training
        model.eval()
        scores = {}
        for direction, (sources, refs) in self.flores.items():
            src, tgt = direction.split("-")
            hyps = translate_lines(
                model, self.tokenizer, sources, LANG[src], LANG[tgt], batch_size=self.args.eval_batch_size,
                num_beams=1, max_new_tokens=self.args.eval_max_new_tokens, bf16=self.args.bf16,
            )
            chrf = sacrebleu.metrics.CHRF()
            scores[direction] = chrf.corpus_score(hyps, [refs]).score
            self.signature = str(chrf.get_signature())
        if was_training:
            model.train()

        mean = sum(scores.values()) / len(scores)
        step = state.global_step
        is_best = self.tracker.update(mean, step)
        if is_best:
            model.save_pretrained(self.best_dir)
            self.tokenizer.save_pretrained(self.best_dir)
            (self.best_dir / "best.json").write_text(
                json.dumps({"step": step, "chrf": round(mean, 2),
                            **{f"chrf_{d}": round(s, 2) for d, s in scores.items()}}, indent=2) + "\n",
                encoding="utf-8",
            )
        row = {
            "step": step,
            "epoch": round(state.epoch or 0.0, 3),
            "train_loss": "" if self.last_train_loss is None or step == 0 else round(self.last_train_loss, 4),
            "dev_loss": round(metrics["eval_loss"], 4) if metrics and "eval_loss" in metrics else "",
            **{f"chrf_{d}": round(s, 2) for d, s in scores.items()},
            "chrf": round(mean, 2),
            "best": is_best,
            "elapsed_min": round((time.time() - self.start) / 60, 1),
        }
        append_log(self.log_path, row)
        print(f"[eval] step {step}: chrF {row['chrf']} {scores} dev_loss {row['dev_loss']}"
              f"{'  <- best, saved' if is_best else ''}", flush=True)
        if self.tracker.should_stop:
            print(f"[eval] no better chrF in {self.tracker.patience} evaluations: stopping", flush=True)
            control.should_training_stop = True
        return control


def main(argv=None) -> None:
    args = parse_args(argv)
    set_seed(args.seed)
    started = time.time()
    started_at = utc_now()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    train_rows = read_pairs(args.train_file, exclude_corpora=args.exclude_corpus)
    if args.max_train_pairs:
        train_rows = train_rows[: args.max_train_pairs]
    dev_rows = read_pairs(args.dev_file)
    train_set, train_dropped = tokenize(tokenizer, train_rows, args.direction, args.max_len)
    dev_set, dev_dropped = tokenize(tokenizer, dev_rows, args.direction, args.max_len)

    flores = {}
    for direction in eval_directions(args.direction):
        src, tgt = direction.split("-")
        sources = read_lines(flores_file("dev", src, args.flores_dir))
        refs = read_lines(flores_file("dev", tgt, args.flores_dir))
        if args.flores_limit:
            sources, refs = sources[: args.flores_limit], refs[: args.flores_limit]
        flores[direction] = (sources, refs)

    per_epoch = steps_per_epoch(len(train_set), args.batch_size, args.grad_accum)
    planned = args.max_steps if args.max_steps > 0 else int(per_epoch * args.epochs + 0.999)
    print(f"{args.run_name}: {len(train_rows)} pairs -> {len(train_set)} examples "
          f"({train_dropped} dropped, longer than {args.max_len} tokens); dev {len(dev_set)} examples; "
          f"{per_epoch} steps/epoch, at most {planned} steps, eval every {args.eval_steps}")

    model = AutoModelForSeq2SeqLM.from_pretrained(args.model)
    collator = Seq2SeqCollator(tokenizer, model=model, label_pad_token_id=-100, pad_to_multiple_of=8)
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(args.output_dir / "trainer"),
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.loss_eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        lr_scheduler_type="linear",
        optim="adamw_torch",
        label_smoothing_factor=args.label_smoothing,
        bf16=args.bf16,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        eval_on_start=True,
        save_strategy="no",  # FloresChrF saves the best checkpoint itself
        logging_steps=50,
        train_sampling_strategy="group_by_length",
        seed=args.seed,
        report_to="none",
        dataloader_num_workers=2 if torch.cuda.is_available() else 0,
    )
    callback = FloresChrF(args, tokenizer, flores)
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        data_collator=collator,
        train_dataset=train_set,
        eval_dataset=dev_set,
        processing_class=tokenizer,
        callbacks=[callback],
    )
    trainer.train()

    summary = {
        "run_name": args.run_name,
        "direction": args.direction,
        "base_model": args.model,
        "settings": {
            "lr": args.lr, "epochs": args.epochs, "batch_size": args.batch_size, "grad_accum": args.grad_accum,
            "effective_batch": args.batch_size * args.grad_accum, "max_len": args.max_len,
            "warmup_steps": args.warmup_steps, "weight_decay": args.weight_decay,
            "label_smoothing": args.label_smoothing, "lr_scheduler": "linear", "optimizer": "AdamW",
            "eval_steps": args.eval_steps, "patience": args.patience, "seed": args.seed, "bf16": args.bf16,
            "eval_decoding": "greedy", "max_steps": args.max_steps,
            "max_train_pairs": args.max_train_pairs, "flores_limit": args.flores_limit,
        },
        "data": {
            "train_file": args.train_file.relative_to(ROOT).as_posix() if args.train_file.is_relative_to(ROOT)
            else str(args.train_file),
            "excluded_corpora": args.exclude_corpus,
            "train_pairs": len(train_rows), "train_examples": len(train_set), "train_dropped": train_dropped,
            "dev_examples": len(dev_set), "dev_dropped": dev_dropped,
        },
        "steps_per_epoch": per_epoch,
        "steps_done": trainer.state.global_step,
        "stopped_early": callback.tracker.should_stop,
        # step and FLORES-200 dev chrF (greedy) of the kept checkpoint, per direction and their mean
        "best": json.loads((callback.best_dir / "best.json").read_text(encoding="utf-8")),
        "chrf_signature": callback.signature,
        "started": started_at,
        "finished": utc_now(),
        "train_minutes": round((time.time() - started) / 60, 1),
        "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor() or "cpu",
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "sacrebleu": sacrebleu.__version__, "python": platform.python_version()},
    }
    (callback.best_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    summary_path = args.logs_dir / f"{args.run_name}.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"best: step {summary['best']['step']}, FLORES dev chrF {summary['best']['chrf']} -> {callback.best_dir}")
    print(f"logs: {callback.log_path}, {summary_path}")


if __name__ == "__main__":
    main()
