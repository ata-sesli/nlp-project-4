"""Shared helpers for scoring and language checking of system outputs."""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data.normalize import normalize_turkish, normalize_uzbek  # noqa: E402

LANG = {"uz": "uzn_Latn", "tr": "tur_Latn", "en": "eng_Latn"}
DEVTEST_SIZE = 1012
OUTPUTS = ROOT / "outputs"
RESULTS = ROOT / "results"

# <system>_<src>-<tgt>.txt ; the pivot English step (<system>_<src>-<tgt>.en.txt) does not match.
FILE_RE = re.compile(r"^(?P<system>.+)_(?P<src>uz|tr)-(?P<tgt>uz|tr)\.txt$")


def read_lines(path: Path) -> list[str]:
    """Read a file with one sentence per line (a final newline does not make an extra line)."""
    lines = path.read_text(encoding="utf-8").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def find_outputs(outputs: Path = OUTPUTS) -> list[tuple[str, str, str, Path]]:
    """(system, src, tgt, path) for every scoreable output file, sorted by direction then system."""
    found = []
    for path in sorted(outputs.glob("*.txt")):
        m = FILE_RE.match(path.name)
        if m:
            found.append((m["system"], m["src"], m["tgt"], path))
    return sorted(found, key=lambda x: (x[1] + x[2], x[0]))


def normalize_output(text: str, tgt: str) -> str:
    """Same spelling rules as the training data (ASCII apostrophes, one space between words)."""
    return normalize_uzbek(text) if tgt == "uz" else normalize_turkish(text)


def load_pair(src: str, tgt: str) -> tuple[list[str], list[str]]:
    """FLORES devtest source and reference lines for a direction."""
    flores = ROOT / "data" / "flores"
    return (read_lines(flores / f"devtest.{LANG[src]}"),
            read_lines(flores / f"devtest.{LANG[tgt]}"))
