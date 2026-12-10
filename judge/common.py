"""Small shared helpers: file IO, hashing, language names, directions."""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import platform
import sys
from pathlib import Path
from typing import Iterable, Iterator

# FLORES / NLLB language codes used in this project.
LANG_NAMES = {"uzn_Latn": "Uzbek (Latin script)", "tur_Latn": "Turkish", "eng_Latn": "English"}
SHORT = {"uz": "uzn_Latn", "tr": "tur_Latn", "en": "eng_Latn"}
DIRECTIONS = ("uz-tr", "tr-uz")


def direction_codes(direction: str) -> tuple[str, str]:
    """'uz-tr' -> ('uzn_Latn', 'tur_Latn')."""
    src, tgt = direction.split("-")
    return SHORT[src], SHORT[tgt]


def now_utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_lines(path: str | Path) -> list[str]:
    """One translation per line. Keeps empty lines (an empty output is a real output)."""
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n").rstrip("\r") for line in f]


def write_lines(path: str | Path, lines: Iterable[str]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line.replace("\n", " ") + "\n")


def read_jsonl(path: str | Path) -> Iterator[dict]:
    if not Path(path).exists():
        return iter(())
    def _gen():
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)
    return _gen()


def append_jsonl(path: str | Path, record: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def write_json(path: str | Path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def read_json(path: str | Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _clean_cell(v) -> str:
    return "" if v is None else str(v).replace("\t", " ").replace("\r", " ").replace("\n", " ")


def read_tsv(path: str | Path) -> list[dict]:
    """Plain TSV: first line = header; cells never contain tabs or newlines (write_tsv removes them)."""
    with open(path, encoding="utf-8") as f:
        lines = [line.rstrip("\n").rstrip("\r") for line in f]
    if not lines:
        return []
    header = lines[0].split("\t")
    rows = []
    for line in lines[1:]:
        if line == "":
            continue
        cells = line.split("\t")
        cells += [""] * (len(header) - len(cells))
        rows.append(dict(zip(header, cells)))
    return rows


def write_tsv(path: str | Path, rows: list[dict], fields: list[str]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\t".join(fields) + "\n")
        for r in rows:
            f.write("\t".join(_clean_cell(r.get(k)) for k in fields) + "\n")


def environment_record() -> dict:
    """What a classmate needs to repeat a run: Python and library versions, machine."""
    rec = {"python": sys.version.split()[0], "platform": platform.platform(), "date_utc": now_utc()}
    for mod in ("anthropic", "openai", "typesafe_sdk", "sacrebleu", "torch", "sentencepiece",
                "transformers", "datasets", "numpy"):
        try:
            m = __import__(mod)
            rec[mod] = getattr(m, "__version__", "installed")
        except Exception:
            pass
    return rec


def load_flores(flores_dir: str | Path, split: str) -> dict[str, dict]:
    """Read the TSV written by flores.py: id -> {url, domain, topic, uzn_Latn, tur_Latn, eng_Latn}."""
    rows = read_tsv(Path(flores_dir) / f"{split}.tsv")
    return {r["id"]: r for r in rows}


def flores_ids_in_order(flores_dir: str | Path, split: str) -> list[str]:
    """Row order of the TSV = line order of every outputs/{system}_{direction}.txt file."""
    return [r["id"] for r in read_tsv(Path(flores_dir) / f"{split}.tsv")]


def facts_key(src_code: str, source: str) -> str:
    """Facts depend only on the source sentence and its language."""
    return f"{src_code}|{sha256_text(source)[:16]}"


def same_text(a: str, b: str) -> bool:
    return " ".join(a.split()) == " ".join(b.split())


def latest_records(path, key_fields=("pair_id", "round")) -> dict:
    """Last record per key in a JSONL log (a later record replaces an earlier one, e.g. a retried call)."""
    out = {}
    for rec in read_jsonl(path):
        out[tuple(rec.get(k) for k in key_fields)] = rec
    return out
