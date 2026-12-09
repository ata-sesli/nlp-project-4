"""Helpers shared by train.py, translate.py and push_to_hub.py.

Nothing here imports torch or transformers, so the tests run without a GPU,
a network connection or a model download.
"""

import csv
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Sequence

ROOT = Path(__file__).resolve().parent.parent
TRAIN_TSV = ROOT / "data" / "clean" / "train.tsv"
DEV_TSV = ROOT / "data" / "clean" / "dev.tsv"
FLORES_DIR = ROOT / "data" / "flores"
LOGS_DIR = ROOT / "finetune" / "logs"
RUNS_DIR = ROOT / "finetune" / "runs"

BASE_MODEL = "facebook/nllb-200-distilled-600M"
# Short language names used in file names and directions -> NLLB / FLORES-200 codes.
LANG = {"uz": "uzn_Latn", "tr": "tur_Latn"}
DIRECTIONS = ("uz-tr", "tr-uz", "both")

# Columns of finetune/logs/<run>.csv, one row per evaluation.
LOG_FIELDS = (
    "step", "epoch", "train_loss", "dev_loss",
    "chrf_uz-tr", "chrf_tr-uz", "chrf", "best", "elapsed_min",
)


@dataclass(frozen=True)
class Example:
    """One training example: a source sentence, its target and their NLLB language codes."""

    src: str
    tgt: str
    src_lang: str
    tgt_lang: str


def read_pairs(path: Path, exclude_corpora: Iterable[str] = ()) -> list[dict]:
    """Rows of data/clean/{train,dev}.tsv (columns id, corpus, uz, tr, labse), read as the README says."""
    exclude = set(exclude_corpora)
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    for row in rows:
        if row.get("uz") is None or row.get("tr") is None:
            raise ValueError(f"{path}: row {row.get('id')} has no uz/tr column")
    return [row for row in rows if row["corpus"] not in exclude]


def pair_directions(direction: str) -> list[tuple[str, str]]:
    """'uz-tr' -> [('uz', 'tr')]; 'both' -> [('uz', 'tr'), ('tr', 'uz')]."""
    if direction == "both":
        return [("uz", "tr"), ("tr", "uz")]
    if direction not in DIRECTIONS:
        raise ValueError(f"unknown direction {direction!r}, expected one of {DIRECTIONS}")
    src, tgt = direction.split("-")
    return [(src, tgt)]


def eval_directions(direction: str) -> list[str]:
    """The FLORES directions a run is evaluated on: its own, or both for 'both'."""
    return [f"{s}-{t}" for s, t in pair_directions(direction)]


def build_examples(rows: Sequence[dict], direction: str) -> list[Example]:
    """Turn uz/tr rows into examples. 'both' uses every pair twice, once per direction."""
    examples = []
    for src, tgt in pair_directions(direction):
        examples.extend(Example(r[src], r[tgt], LANG[src], LANG[tgt]) for r in rows)
    return examples


def group_by_langs(examples: Sequence[Example]) -> dict[tuple[str, str], list[Example]]:
    """Examples grouped by (src_lang, tgt_lang), in order, so each group is tokenized with its own codes."""
    groups: dict[tuple[str, str], list[Example]] = {}
    for ex in examples:
        groups.setdefault((ex.src_lang, ex.tgt_lang), []).append(ex)
    return groups


def within_max_len(src_lens: Sequence[int], tgt_lens: Sequence[int], max_len: int) -> list[bool]:
    """True where both sides have at most max_len tokens. Longer pairs are dropped, not truncated:
    a cut source teaches the model to invent the rest, a cut target teaches it to stop mid-sentence."""
    if len(src_lens) != len(tgt_lens):
        raise ValueError("source and target length lists differ in size")
    return [s <= max_len and t <= max_len for s, t in zip(src_lens, tgt_lens)]


def steps_per_epoch(n_examples: int, batch_size: int, grad_accum: int) -> int:
    """Optimizer steps in one epoch (the last, smaller batch counts as a step)."""
    return math.ceil(math.ceil(n_examples / batch_size) / grad_accum)


def flores_file(split: str, lang: str, flores_dir: Path = FLORES_DIR) -> Path:
    """data/flores/<split>.<NLLB code>, for a short language name ('uz') or a code ('uzn_Latn')."""
    return flores_dir / f"{split}.{LANG.get(lang, lang)}"


def read_lines(path: Path) -> list[str]:
    """One sentence per line. Only '\\n' ends a line (a stray U+2028 inside a sentence does not),
    and a trailing newline does not add an empty last line."""
    text = Path(path).read_text(encoding="utf-8")
    if text.endswith("\n"):
        text = text[:-1]
    if not text:
        return []
    return [line.rstrip("\r") for line in text.split("\n")]


def one_line(text: str) -> str:
    """A translation as a single line: line breaks inside it become spaces."""
    for ch in ("\r\n", "\r", "\n", " ", " ", "\x85"):
        text = text.replace(ch, " ")
    return " ".join(text.split())


def write_lines(path: Path, lines: Sequence[str], expected: int) -> None:
    """Write one translation per line (outputs/README.md format) and check the line count."""
    if len(lines) != expected:
        raise ValueError(f"{len(lines)} translations for {expected} source lines")
    lines = [one_line(line) for line in lines]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8", newline="\n")
    written = read_lines(path)
    assert len(written) == expected, f"{path} has {len(written)} lines, expected {expected}"


def translate_in_length_order(
    lines: Sequence[str], translate_batch: Callable[[list[str]], list[str]], batch_size: int
) -> list[str]:
    """Translate lines in batches of similar length (less padding), then restore the input order.
    Empty lines are not sent to the model and stay empty."""
    order = sorted((i for i, s in enumerate(lines) if s.strip()), key=lambda i: len(lines[i]), reverse=True)
    out = [""] * len(lines)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        result = translate_batch([lines[i] for i in idx])
        if len(result) != len(idx):
            raise ValueError(f"model returned {len(result)} translations for {len(idx)} sentences")
        for i, hyp in zip(idx, result):
            out[i] = one_line(hyp)
    return out


class BestTracker:
    """Keeps the best score seen so far and counts evaluations without improvement (early stopping)."""

    def __init__(self, patience: int = 0):
        self.patience = patience
        self.best: float | None = None
        self.best_step: int | None = None
        self.since_best = 0

    def update(self, score: float, step: int) -> bool:
        """Record an evaluation; True if it is a new best (ties keep the earlier checkpoint)."""
        if self.best is None or score > self.best:
            self.best, self.best_step, self.since_best = score, step, 0
            return True
        self.since_best += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.patience > 0 and self.since_best >= self.patience


def start_log(path: Path) -> None:
    """Start a fresh CSV log with only the header row."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        csv.DictWriter(f, fieldnames=LOG_FIELDS).writeheader()


def append_log(path: Path, row: dict) -> None:
    """Append one evaluation; unknown keys are an error, missing ones stay empty."""
    unknown = set(row) - set(LOG_FIELDS)
    if unknown:
        raise ValueError(f"unknown log fields: {sorted(unknown)}")
    with open(path, "a", encoding="utf-8", newline="") as f:
        csv.DictWriter(f, fieldnames=LOG_FIELDS).writerow(row)


def default_run_name(direction: str, tag: str = "") -> str:
    """D2_uz-tr, D2_tr-uz or M_both, plus an optional tag (D2_uz-tr_no-tanzil)."""
    name = "M_both" if direction == "both" else f"D2_{direction}"
    return f"{name}_{tag}" if tag else name


def utc_now() -> str:
    """The current time in UTC, e.g. 2026-12-10T14:03:22+00:00 (the date every run record carries)."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def repo_path(path: Path) -> str:
    """A path relative to the repository root when it is inside it, with forward slashes."""
    path = Path(path).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix()


def record_path(output: Path) -> Path:
    """Where the run record of an output file goes: outputs/D2_uz-tr.txt -> outputs/D2_uz-tr.json."""
    return Path(output).with_suffix(".json")


def run_record(*, model: str, direction: str, input_path: Path, output_path: Path, lines: int,
               num_beams: int, max_new_tokens: int, batch_size: int, bf16: bool, seed: int,
               date: str, seconds: float, hardware: str, versions: dict) -> dict:
    """What a translation run used: model, decoding settings, seed and date, next to its output."""
    src, tgt = direction.split("-")
    return {
        "model": model,
        "direction": direction,
        "src_lang": LANG[src],
        "tgt_lang": LANG[tgt],
        "input": repo_path(input_path),
        "output": repo_path(output_path),
        "lines": lines,
        "decoding": {
            "method": "beam search" if num_beams > 1 else "greedy",
            "num_beams": num_beams,
            "do_sample": False,
            "max_new_tokens": max_new_tokens,
            "forced_bos_token": LANG[tgt],
            "batch_size": batch_size,
            "bf16": bf16,
        },
        "seed": seed,
        "date": date,
        "seconds": round(seconds, 1),
        "hardware": hardware,
        "versions": versions,
    }


def write_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
