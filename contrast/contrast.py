"""Contrast tests: Uzbek sentence pairs that differ in one thing (negation, tense, person, siz/sen).

contrast/tests.tsv has one pair per row: id, phenomenon, src_a, src_b, expected_a, expected_b, check_a, check_b.
check_a and check_b are regular expressions (case-insensitive) for the part of the Turkish translation that must
differ, for example `gittim` / `gitmedim`. A system passes a pair when

    its translation of src_a matches check_a and not check_b, and
    its translation of src_b matches check_b and not check_a,

that is, when it keeps the difference. A system that drops it (both translations the same) fails.

    python contrast/contrast.py source
        writes contrast/source.uzn_Latn: 40 lines, line 2i-1 is src_a and line 2i is src_b of pair i.
        Every system translates it like FLORES and saves contrast/outputs/<system>.txt (same line order).

    python contrast/contrast.py score
        scores every contrast/outputs/<system>.txt and writes contrast/results.md:
        passed pairs per system and phenomenon, and every failed pair with the system's translations.
"""

import argparse
import csv
import re
import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
TESTS = HERE / "tests.tsv"
SOURCE = HERE / "source.uzn_Latn"
OUTPUTS = HERE / "outputs"
RESULTS = HERE / "results.md"
PHENOMENA = ["negation", "tense", "person", "siz/sen"]


@dataclass(frozen=True)
class Pair:
    id: str
    phenomenon: str
    src_a: str
    src_b: str
    expected_a: str
    expected_b: str
    check_a: str
    check_b: str


def load_tests(path: Path = TESTS) -> list[Pair]:
    with open(path, encoding="utf-8", newline="") as f:
        return [Pair(**row) for row in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)]


def matches(pattern: str, text: str) -> bool:
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


def passes(pair: Pair, out_a: str, out_b: str) -> bool:
    """True when the translations keep the difference the pair tests."""
    return (matches(pair.check_a, out_a) and not matches(pair.check_b, out_a)
            and matches(pair.check_b, out_b) and not matches(pair.check_a, out_b))


def source_lines(tests: list[Pair]) -> list[str]:
    return [s for p in tests for s in (p.src_a, p.src_b)]


def read_output(path: Path, tests: list[Pair]) -> list[tuple[str, str]]:
    lines = path.read_text(encoding="utf-8").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    if len(lines) != 2 * len(tests):
        sys.exit(f"{path.name}: {len(lines)} lines, expected {2 * len(tests)} (two per pair, see contrast/README.md)")
    return [(lines[2 * i], lines[2 * i + 1]) for i in range(len(tests))]


def score(tests: list[Pair], outputs: dict[str, list[tuple[str, str]]]) -> str:
    """Markdown report: passed pairs per system and phenomenon, then every failure."""
    counts = {ph: sum(p.phenomenon == ph for p in tests) for ph in PHENOMENA}
    lines = ["# Contrast test results", "",
             "Passed pairs per phenomenon: the system's two translations differ in the tested way "
             "(see contrast/contrast.py).", "",
             "| system | " + " | ".join(f"{ph} ({n})" for ph, n in counts.items()) + f" | total ({len(tests)}) |",
             "|---|" + "---:|" * (len(counts) + 1)]
    failures = []
    for system, pairs in sorted(outputs.items()):
        ok = {ph: 0 for ph in PHENOMENA}
        for p, (out_a, out_b) in zip(tests, pairs):
            if passes(p, out_a, out_b):
                ok[p.phenomenon] += 1
            else:
                failures.append((system, p, out_a, out_b))
        lines.append(f"| {system} | " + " | ".join(str(ok[ph]) for ph in PHENOMENA) + f" | {sum(ok.values())} |")
    lines += ["", "## Failed pairs", ""]
    if not failures:
        lines.append("None.")
    for system, p, out_a, out_b in failures:
        lines += [f"- **{system}**, `{p.id}` ({p.phenomenon})",
                  f"  - a: {p.src_a} → {out_a} (expected like: {p.expected_a})",
                  f"  - b: {p.src_b} → {out_b} (expected like: {p.expected_b})"]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["source", "score"])
    args = parser.parse_args()
    tests = load_tests()
    if args.command == "source":
        SOURCE.write_text("".join(s + "\n" for s in source_lines(tests)), encoding="utf-8")
        print(f"wrote {SOURCE.relative_to(HERE.parent)} ({2 * len(tests)} lines)")
        return
    paths = sorted(p for p in OUTPUTS.glob("*.txt") if not p.name.endswith(".en.txt"))
    if not paths:
        sys.exit(f"no system outputs in {OUTPUTS.relative_to(HERE.parent)}/")
    report = score(tests, {p.stem: read_output(p, tests) for p in paths})
    RESULTS.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
