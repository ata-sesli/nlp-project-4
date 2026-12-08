"""Download every raw input of the data pipeline into data/raw/ (not in git).

    data/raw/opus/<corpus>.{uz,tr}       uz-tr training corpora from OPUS (Moses format, line-aligned)
    data/raw/xwmt/uz-tr.{uz,tr}          X-WMT uz-tr test set (600 pairs), used for the leakage check
    data/raw/flores200_dataset.tar.gz    FLORES-200 (dev and devtest, all languages)
    data/raw/lid/lid201-model.ftz        OpenLID language identification model
    data/flores/<split>.<lang>           FLORES-200 text for uzn_Latn / tur_Latn / eng_Latn,
                                         one sentence per line, as released (input of every system)

Every URL is pinned to a version and every file is checked against a SHA-256.
data/raw/ and data/flores/ stay out of git: they are downloads, and keeping
test sentences off crawlable sites keeps them out of future training data.

Usage:
    python data/get_raw.py
"""

import hashlib
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
FLORES_TXT = ROOT / "data" / "flores"

OPUS = "https://object.pouta.csc.fi"
# corpus -> (OPUS version, sha256 of tr-uz.txt.zip). The order is the priority
# when the same pair appears in several corpora (data/clean.py keeps the first).
OPUS_CORPORA = {
    "TED2020": ("v1", "4278f208732e88fb412526a99ff864a915b819b02d77045277b884b4254eb396"),
    "QED": ("v2.0a", "d849dcfd160ec15c5a384eb087b0f69799972bfbafab938e93ca609b433c94b3"),
    "Tatoeba": ("v2026-07-08", "c09789f9065297d7b3e24cd853220d4e9850b25ff33fdd189aefced61923ec55"),
    "wikimedia": ("v20260327", "1e81d8f2019939a12983e85cd8df10e943f5e771f54159d10d8c75d9692d2865"),
    "Tanzil": ("v1", "f95451d87f37b3c4669093298bd388c59008c63db4c81ce7c11366422be99745"),
    "tldr-pages": ("v2026-07-07", "61093a4feae8e5a458a7523f6cd90e63dd3479ad79985de9611b63f1c09f5c1c"),
    "GNOME": ("v1", "bcefd61a242a543bf937976c852bb6b594c3c59521627f2c3b14a46f97e709cc"),
    "KDE4": ("v2", "27c1b7861331fda3cb90602de615ea1f92bf5ab028fa7624bde9cfabfb172a42"),
}

XWMT_COMMIT = "7d988cc47dba889d02262d893bf9a46e43a6bb36"
XWMT = {
    "uz": "60bdd683b85e1d81279e2b4aa0086fdb80ff747d2ad1f449626cb4dfa350cb6b",
    "tr": "6246fcf4cfe540e43c1af9ef14a5ae87e474921f4df83914731be3757360d464",
}

FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
FLORES_SHA256 = "b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6"
FLORES_SIZES = {"dev": 997, "devtest": 1012}
FLORES_SPLITS = tuple(FLORES_SIZES)
FLORES_LANGS = ("uzn_Latn", "tur_Latn", "eng_Latn")

LID_URL = "https://huggingface.co/laurievb/OpenLID/resolve/be5bd6c7f8d7c89e17d6bf1b37fff377c3f5430e/lid201-model.ftz"
LID_SHA256 = "47ecfacf258f1562825836714ae89e36cbe2de7afd46337bddcad77601e2a4d7"
LID_PATH = RAW / "lid" / "lid201-model.ftz"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url: str, dest: Path, expected_sha256: str) -> None:
    """Download url to dest unless dest already has the expected hash."""
    if dest.exists() and sha256(dest) == expected_sha256:
        print(f"have {dest.relative_to(ROOT)}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as response, open(tmp, "wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        for block in iter(lambda: response.read(1 << 20), b""):
            out.write(block)
            done += len(block)
            if total:
                print(f"\r{dest.name}: {done / total:.0%} of {total / 1e6:.1f} MB", end="", flush=True)
    print(f"\rgot {dest.relative_to(ROOT)} ({done / 1e6:.1f} MB)" + " " * 20)
    if sha256(tmp) != expected_sha256:
        tmp.unlink()
        sys.exit(f"SHA-256 mismatch for {url}: the file changed upstream")
    tmp.replace(dest)


def get_opus() -> None:
    for corpus, (version, digest) in OPUS_CORPORA.items():
        zip_path = RAW / "opus" / f"{corpus}.zip"
        fetch(f"{OPUS}/OPUS-{corpus}/{version}/moses/tr-uz.txt.zip", zip_path, digest)
        with zipfile.ZipFile(zip_path) as z:
            for lang in ("uz", "tr"):
                (RAW / "opus" / f"{corpus}.{lang}").write_bytes(z.read(f"{corpus}.tr-uz.{lang}"))


def get_xwmt() -> None:
    base = f"https://raw.githubusercontent.com/turkic-interlingua/til-mt/{XWMT_COMMIT}/xwmt/test/uz-tr"
    for lang, digest in XWMT.items():
        fetch(f"{base}/uz-tr.{lang}", RAW / "xwmt" / f"uz-tr.{lang}", digest)


def get_flores() -> None:
    tar_path = RAW / "flores200_dataset.tar.gz"
    fetch(FLORES_URL, tar_path, FLORES_SHA256)
    FLORES_TXT.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path) as tar:
        for split, size in FLORES_SIZES.items():
            for lang in FLORES_LANGS:
                data = tar.extractfile(f"./flores200_dataset/{split}/{lang}.{split}").read()
                n = data.decode("utf-8").count("\n")
                if n != size:
                    sys.exit(f"FLORES-200 {split}/{lang} has {n} lines, expected {size}")
                (FLORES_TXT / f"{split}.{lang}").write_bytes(data)
            print(f"wrote data/flores/{split}.{{{','.join(FLORES_LANGS)}}} ({size} sentences)")


def main() -> None:
    get_opus()
    get_xwmt()
    fetch(LID_URL, LID_PATH, LID_SHA256)
    get_flores()


if __name__ == "__main__":
    main()
