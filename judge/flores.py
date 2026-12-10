"""Step 0: get the FLORES-200 test sentences and write one TSV per split with Uzbek, Turkish and English.

  python judge/flores.py --out data/flores
  python judge/flores.py --out data/flores --tar data/raw/flores200_dataset.tar.gz   # reuse data/get_raw.py's download

The team tests every system on FLORES-200 (the release data/get_raw.py uses; no account needed). This script
downloads the same file (same URL and SHA-256 as data/get_raw.py) unless --tar points to a copy.
--source flores_plus reads FLORES+ from Hugging Face instead (needs HF_TOKEN and its accepted terms); the team
does not use it.

Output: data/flores/{dev,devtest}.tsv with id, url, domain, topic, uzn_Latn, tur_Latn, eng_Latn. id = line
number counted from 0, so row i of devtest.tsv = line i of data/flores/devtest.<lang> = line i of every
outputs/{system}_{direction}.txt. The url (article) is used to resample whole articles in the bootstrap.
Also ids_{split}.txt and flores_record.json (source, file hashes, row counts, date).

The test sentences must stay off public web pages: data/flores/ is not in git, and files that hold FLORES text
go in a password-protected zip.
"""
from __future__ import annotations

import argparse
import os
import sys
import tarfile
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run as `python judge/<script>.py`
from judge.common import environment_record, now_utc, sha256_file, write_json, write_lines, write_tsv

FLORES200_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
FLORES200_SHA256 = "b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6"   # as in data/get_raw.py
SIZES = {"dev": 997, "devtest": 1012}
LANGS = ["uzn_Latn", "tur_Latn", "eng_Latn"]
FIELDS = ["id", "url", "domain", "topic"] + LANGS
PLUS = "openlanguagedata/flores_plus"


def _lines(data: bytes) -> list[str]:
    lines = data.decode("utf-8").split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    return [x.rstrip("\r") for x in lines]


def _metadata(tar: tarfile.TarFile, names: dict, split: str, n: int) -> tuple[list[dict], str]:
    """metadata_<split>.tsv: URL, domain, topic, ... one line per sentence (with or without a header)."""
    fallback = [{"url": f"{split}-{i}", "domain": "", "topic": ""} for i in range(n)]
    name = next((k for k in names if k.endswith(f"metadata_{split}.tsv")), None)
    if name is None:
        return fallback, "metadata file not found"
    rows = [line.split("\t") for line in _lines(tar.extractfile(names[name]).read())]
    head = [c.strip().lower() for c in rows[0]] if rows else []
    if "url" in head:
        rows = rows[1:]
        col = {k: (head.index(k) if k in head else None) for k in ("url", "domain", "topic")}
    else:
        col = {"url": 0, "domain": 1, "topic": 2}
    if len(rows) != n:
        return fallback, f"metadata has {len(rows)} lines, expected {n}"

    def get(r, k):
        return r[col[k]].strip() if col[k] is not None and col[k] < len(r) else ""

    return [{"url": get(r, "url"), "domain": get(r, "domain"), "topic": get(r, "topic")} for r in rows], ""


def from_flores200(args) -> dict:
    tar_path = Path(args.tar) if args.tar else Path(args.out) / "flores200_dataset.tar.gz"
    if not tar_path.exists():
        print(f"downloading {FLORES200_URL}", flush=True)
        tar_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(FLORES200_URL, tar_path)
    digest = sha256_file(tar_path)
    if digest != FLORES200_SHA256 and not args.any_sha:
        sys.exit(f"{tar_path} has SHA-256 {digest}, expected {FLORES200_SHA256}")
    record = {"dataset": "FLORES-200", "url": FLORES200_URL, "tar_sha256": digest, "revision": "flores200",
              "languages": LANGS, "splits": {}}
    with tarfile.open(tar_path) as tar:
        names = {m.name.lstrip("./"): m for m in tar.getmembers() if m.isfile()}
        for split in args.splits.split(","):
            n = SIZES[split]
            text = {}
            for lang in LANGS:
                key = next((k for k in names if k.endswith(f"{split}/{lang}.{split}")), None)
                if key is None:
                    sys.exit(f"{split}/{lang}.{split} is not in {tar_path}")
                text[lang] = _lines(tar.extractfile(names[key]).read())
                if len(text[lang]) != n:
                    sys.exit(f"FLORES-200 {split}/{lang} has {len(text[lang])} lines, expected {n}")
            meta, problem = _metadata(tar, names, split, n)
            if problem:
                print(f"  WARNING: {problem}; every sentence counts as its own article in the bootstrap")
            rows = [{"id": str(i), **meta[i], **{lang: text[lang][i] for lang in LANGS}} for i in range(n)]
            record["splits"][split] = write_split(args.out, split, rows, problem)
    return record


def from_flores_plus(args) -> dict:
    from datasets import load_dataset
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN") or None
    revision = HfApi().dataset_info(PLUS, revision=args.revision, token=token).sha
    record = {"dataset": PLUS, "revision": revision, "languages": LANGS, "splits": {}}
    for split in args.splits.split(","):
        tables = {lang: {str(r["id"]): r for r in load_dataset(PLUS, lang, split=split, revision=revision,
                                                                token=token)} for lang in LANGS}
        ids = sorted(set.intersection(*(set(t) for t in tables.values())), key=lambda x: (len(x), x))
        rows = []
        for i in ids:
            base = tables["eng_Latn"][i]
            rows.append({"id": i, "url": base.get("url", ""), "domain": base.get("domain", ""),
                         "topic": base.get("topic", ""), **{lang: tables[lang][i]["text"] for lang in LANGS}})
        record["splits"][split] = write_split(args.out, split, rows, "")
    return record


def write_split(out: str, split: str, rows: list[dict], problem: str) -> dict:
    path = Path(out) / f"{split}.tsv"
    write_tsv(path, rows, FIELDS)
    write_lines(Path(out) / f"ids_{split}.txt", [r["id"] for r in rows])
    info = {"rows": len(rows), "articles": len({r["url"] for r in rows}), "tsv_sha256": sha256_file(path)}
    if problem:
        info["metadata_problem"] = problem
    print(f"{split}: {len(rows)} sentences from {info['articles']} articles -> {path}")
    return info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/flores")
    ap.add_argument("--splits", default="dev,devtest")
    ap.add_argument("--source", choices=["flores200", "flores_plus"], default="flores200")
    ap.add_argument("--tar", default=None, help="a downloaded flores200_dataset.tar.gz (default: download it)")
    ap.add_argument("--any-sha", action="store_true", help="tests only: accept a tar with another SHA-256")
    ap.add_argument("--revision", default=None, help="flores_plus only: dataset commit")
    args = ap.parse_args(argv)
    record = from_flores200(args) if args.source == "flores200" else from_flores_plus(args)
    record.update({"created_utc": now_utc(), "environment": environment_record(),
                   "terms": "Not for training. Keep the text off public web pages."})
    write_json(Path(args.out) / "flores_record.json", record)


if __name__ == "__main__":
    main()
