"""Turn the raw OPUS uz-tr corpora into clean train and dev files.

Reads data/raw/opus/<corpus>.{uz,tr} (see data/get_raw.py) and writes:

    data/clean/train.tsv     id, corpus, uz, tr   (id = <corpus>:<line number in the raw file>)
    data/clean/dev.tsv       same columns; for early stopping and quick checks during training
    data/clean/removed.tsv   id, corpus, reason, detail: every removed pair and why
    data/clean/leakage.tsv   id, side, test_set, test_id, kind: training pairs that matched a test sentence
    data/clean/stats.md      counts per corpus and rule, limits, examples

Steps, in order. Fixes change the text; every other step removes the pair.

1. Fixes (counted in stats.md, not logged per pair):
   - whitespace: NFC, invisible characters dropped, spaces collapsed;
   - cyrillic_to_latin: Uzbek Cyrillic transliterated to Latin (FLORES-200 uzn_Latn is Latin);
   - uz_apostrophe / tr_apostrophe: one character per apostrophe letter (data/normalize.py);
   - ui_accelerator (GNOME, KDE4): keyboard accelerator marks removed (_File, & File).
2. ui_artifact (GNOME, KDE4): placeholders (%s, %1, {0}), markup, e-mail
   addresses, translator credits, and KDE context strings glued to the text.
3. wiki_reference (wikimedia): citation lines (↑, "Qaraldi:", "Erişim tarihi",
   "asl nusxadan arxivlandi", "kaynağından arşivlendi", Wayback Machine).
4. no_letters: a side without any letter (numbers, symbols, empty).
5. copy: both sides are the same sentence (untranslated).
6. too_long: a side longer than MAX_CHARS characters (paragraphs, not sentences).
7. duplicate_pair: the same pair (by match_key) already kept from an earlier
   corpus or line. Corpus priority is the order of OPUS_CORPORA.
8. length_ratio: log(len(uz) / len(tr)) outside Tukey far-out fences
   (3 * IQR), computed on the pairs left after step 7.
9. wrong_language: OpenLID says a side is another language, for sides of at
   least LID_MIN_WORDS words, when the predicted language is not accepted and
   has probability >= LID_MIN_PROB.
10. misaligned: LaBSE cosine similarity of uz and tr below LABSE_MIN.
11. test_overlap / test_near_overlap: a side matches a FLORES-200 dev or devtest
    sentence (any of uzn_Latn, tur_Latn, eng_Latn) or an X-WMT uz-tr test
    sentence: exactly by match_key, or it contains at least NEAR_SHARE of the
    test sentence's word 8-grams.
12. Dev split: DEV_SIZE pairs drawn with SEED from DEV_CORPORA. Train pairs
    that share a side with a dev pair are removed (dev_overlap).

Usage:
    python data/clean.py --dry-run   # print counts only
    python data/clean.py
"""

import argparse
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from data.get_raw import FLORES_LANGS, FLORES_SPLITS, FLORES_TXT, LID_PATH, OPUS_CORPORA, RAW  # noqa: E402
from data.normalize import (  # noqa: E402
    CYRILLIC_RE,
    clean_whitespace,
    fix_turkish_apostrophes,
    fix_uzbek_apostrophes,
    match_key,
    uzbek_to_latin,
)

OUT_DIR = ROOT / "data" / "clean"
TSV_COLUMNS = ["id", "corpus", "uz", "tr", "labse"]

MAX_CHARS = 1000
RATIO_K = 3.0
LID_MIN_WORDS = 4
LID_MIN_PROB = 0.5
LID_ACCEPT = {"uz": {"uzn_Latn"}, "tr": {"tur_Latn", "crh_Latn"}}  # OpenLID often labels Turkish as Crimean Tatar
LABSE_MODEL = "sentence-transformers/LaBSE"
LABSE_REVISION = "836121a0533e5664b21c7aacc5d22951f2b8b25b"
# Chosen by reading sampled pairs per score bin (see README): in TED2020, whose
# pairs are human translations, most pairs in [0.5, 0.6) are translations and
# most below 0.5 are shifted subtitle fragments; in Tanzil, pairs below 0.5 are
# commentary paired with another verse. LaBSE scores uz-tr lower than en-xx.
LABSE_MIN = 0.5
LABSE_CACHE = ROOT / ".cache" / "labse_scores.tsv"
NGRAM = 8
NEAR_SHARE = 0.5
DEV_SIZE = 2000
DEV_CORPORA = ("TED2020", "QED", "wikimedia")
SEED = 42
UI_CORPORA = ("GNOME", "KDE4")


@dataclass(frozen=True)
class Pair:
    id: str
    corpus: str
    uz: str
    tr: str
    labse: Optional[float] = None


@dataclass(frozen=True)
class Removal:
    reason: str
    detail: str = ""


# ---------------------------------------------------------------- loading


def load_pairs(raw_dir: Path = RAW / "opus", corpora=tuple(OPUS_CORPORA)) -> list[Pair]:
    pairs = []
    for corpus in corpora:
        uz = (raw_dir / f"{corpus}.uz").read_text(encoding="utf-8").split("\n")
        tr = (raw_dir / f"{corpus}.tr").read_text(encoding="utf-8").split("\n")
        if uz and uz[-1] == "" and tr and tr[-1] == "":
            uz, tr = uz[:-1], tr[:-1]
        if len(uz) != len(tr):
            sys.exit(f"{corpus}: {len(uz)} uz lines but {len(tr)} tr lines")
        pairs += [Pair(f"{corpus}:{i}", corpus, u, t) for i, (u, t) in enumerate(zip(uz, tr), 1)]
    return pairs


# ---------------------------------------------------------------- step 1: fixes

_UNDERSCORE_ACCEL_RE = re.compile(r"(?<![\w])_(?=\w)")
_AMP_ACCEL_RE = re.compile(r"&\s?(?=\w)")


def fix_pair(pair: Pair) -> tuple[Pair, list[str]]:
    """Apply the spelling fixes; return the fixed pair and the names of the fixes that changed it."""
    fixes = []
    uz, tr = pair.uz, pair.tr

    def step(name, new_uz, new_tr):
        nonlocal uz, tr
        if (new_uz, new_tr) != (uz, tr):
            fixes.append(name)
        uz, tr = new_uz, new_tr

    step("whitespace", clean_whitespace(uz), clean_whitespace(tr))
    if pair.corpus in UI_CORPORA:
        step("ui_accelerator", _AMP_ACCEL_RE.sub("", _UNDERSCORE_ACCEL_RE.sub("", uz)),
             _AMP_ACCEL_RE.sub("", _UNDERSCORE_ACCEL_RE.sub("", tr)))
    step("cyrillic_to_latin", uzbek_to_latin(uz), tr)
    step("uz_apostrophe", fix_uzbek_apostrophes(uz), tr)
    step("tr_apostrophe", uz, fix_turkish_apostrophes(tr))
    return replace(pair, uz=uz, tr=tr), fixes


# ---------------------------------------------------------------- steps 2-6: per-pair rules

_UI_PATTERNS = [
    ("placeholder", re.compile(r"%(\d|[a-zA-Z]\b|\(|-?\d*\.?\d*[sdifuxXl])|\{\d+\}")),
    ("markup", re.compile(r"</?[a-zA-Z][^>]*>|&[a-z]+;")),
    ("email or @context", re.compile(r"@")),
    ("translator credits", re.compile(r"OF TRANSLATORS|Your names|Your emails", re.IGNORECASE)),
    ("glued context string", re.compile(r"[a-zçğıöşüʻʼ][A-Z][a-z]")),
]


def ui_artifact(pair: Pair) -> Optional[Removal]:
    if pair.corpus not in UI_CORPORA:
        return None
    for name, pattern in _UI_PATTERNS:
        for side in ("uz", "tr"):
            m = pattern.search(getattr(pair, side))
            if m:
                return Removal("ui_artifact", f"{name} in {side}: {m.group(0)!r}")
    return None


_WIKI_REF_RE = re.compile(r"↑|^Qaraldi\b|Erişim tarihi|erişimtarihi|^Manbalar$|^Kaynakça$"
                          r"|arxivlan|arşivlen|Arşivlen|Webarxiv|Webarşiv|Wayback Machine")


def wiki_reference(pair: Pair) -> Optional[Removal]:
    if pair.corpus != "wikimedia":
        return None
    for side in ("uz", "tr"):
        m = _WIKI_REF_RE.search(getattr(pair, side))
        if m:
            return Removal("wiki_reference", f"{m.group(0)!r} in {side}")
    return None


def no_letters(pair: Pair) -> Optional[Removal]:
    for side in ("uz", "tr"):
        if not any(ch.isalpha() for ch in getattr(pair, side)):
            return Removal("no_letters", f"{side} is {getattr(pair, side)!r}")
    return None


def copy(pair: Pair) -> Optional[Removal]:
    if match_key(pair.uz) == match_key(pair.tr):
        return Removal("copy", "uz and tr are the same text")
    return None


def too_long(pair: Pair) -> Optional[Removal]:
    for side in ("uz", "tr"):
        n = len(getattr(pair, side))
        if n > MAX_CHARS:
            return Removal("too_long", f"{side} has {n} characters > {MAX_CHARS}")
    return None


PAIR_RULES: list[Callable[[Pair], Optional[Removal]]] = [ui_artifact, wiki_reference, no_letters, copy, too_long]


# ---------------------------------------------------------------- step 8: length ratio


def log_ratio(pair: Pair) -> float:
    return math.log(len(pair.uz) / len(pair.tr))


def tukey_fences(values, k: float) -> tuple[float, float]:
    q1, q3 = np.percentile(np.asarray(values, dtype=float), [25, 75])
    return float(q1 - k * (q3 - q1)), float(q3 + k * (q3 - q1))


def length_ratio_rule(pairs: list[Pair], k: float = RATIO_K):
    low, high = tukey_fences([log_ratio(p) for p in pairs], k)

    def length_ratio(pair: Pair) -> Optional[Removal]:
        r = log_ratio(pair)
        if low <= r <= high:
            return None
        return Removal("length_ratio", f"len(uz)/len(tr) = {math.exp(r):.2f} outside "
                                       f"{math.exp(low):.2f}-{math.exp(high):.2f}")
    return length_ratio, {"low": round(math.exp(low), 3), "high": round(math.exp(high), 3)}


# ---------------------------------------------------------------- step 9: language ID


def wrong_language_rule(predict: Callable[[str], tuple[str, float]]):
    """`predict(text)` returns (label, probability), e.g. ("uzn_Latn", 0.99)."""
    def wrong_language(pair: Pair) -> Optional[Removal]:
        for side in ("uz", "tr"):
            text = getattr(pair, side)
            if len(text.split()) < LID_MIN_WORDS:
                continue
            label, prob = predict(text)
            if label not in LID_ACCEPT[side] and prob >= LID_MIN_PROB:
                return Removal("wrong_language", f"{side} looks like {label} ({prob:.2f})")
        return None
    return wrong_language


def openlid_predict(model_path: Path = LID_PATH) -> Callable[[str], tuple[str, float]]:
    import fasttext  # fasttext-predict

    model = fasttext.load_model(str(model_path))

    def predict(text: str) -> tuple[str, float]:
        (label,), (prob,) = model.predict(text)
        return label.removeprefix("__label__"), min(float(prob), 1.0)
    return predict


# ---------------------------------------------------------------- step 10: misaligned pairs (LaBSE)


def misaligned(pair: Pair) -> Optional[Removal]:
    if pair.labse < LABSE_MIN:
        return Removal("misaligned", f"LaBSE similarity {pair.labse:.3f} < {LABSE_MIN}")
    return None


def labse_scorer(cache_path: Path = LABSE_CACHE, device: Optional[str] = None):
    """Return score(pairs) -> cosine similarity of the LaBSE embeddings of uz and tr, per pair.

    Scores are cached in cache_path by (uz, tr) text, so a rerun only encodes new pairs.
    """
    cache = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            key, value = line.split("\t")
            cache[key] = float(value)

    def key(p: Pair) -> str:
        return hashlib.sha1(f"{p.uz}\t{p.tr}".encode()).hexdigest()

    def score(pairs: list[Pair]) -> list[float]:
        todo = list({key(p): p for p in pairs if key(p) not in cache}.values())
        if todo:
            import torch
            from sentence_transformers import SentenceTransformer

            if device is None:
                dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
            else:
                dev = device
            model = SentenceTransformer(LABSE_MODEL, revision=LABSE_REVISION, device=dev)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(cache_path, "a", encoding="utf-8") as out:
                for start in range(0, len(todo), 10000):
                    chunk = todo[start:start + 10000]
                    eu = model.encode([p.uz for p in chunk], batch_size=128, normalize_embeddings=True)
                    et = model.encode([p.tr for p in chunk], batch_size=128, normalize_embeddings=True)
                    for p, s in zip(chunk, (eu * et).sum(axis=1)):
                        cache[key(p)] = round(float(s), 4)
                        out.write(f"{key(p)}\t{cache[key(p)]}\n")
                    print(f"LaBSE: {start + len(chunk)}/{len(todo)} pairs scored", flush=True)
        return [cache[key(p)] for p in pairs]
    return score


# ---------------------------------------------------------------- steps 7 and 11: duplicates and test leakage


def find_duplicates(pairs: list[Pair]) -> dict[str, Removal]:
    first = {}
    removed = {}
    for p in pairs:
        key = (match_key(p.uz), match_key(p.tr))
        if key in first:
            removed[p.id] = Removal("duplicate_pair", f"same pair as {first[key]}")
        else:
            first[key] = p.id
    return removed


@dataclass(frozen=True)
class TestSentence:
    test_set: str  # e.g. "flores_devtest", "xwmt_test"
    test_id: str
    lang: str
    text: str


def load_test_sentences(raw: Path = RAW, flores: Path = FLORES_TXT) -> list[TestSentence]:
    """FLORES-200 dev/devtest (test_id = line number) and the X-WMT uz-tr test set."""
    out = []
    for split in FLORES_SPLITS:
        for lang in FLORES_LANGS:
            path = flores / f"{split}.{lang}"
            if not path.exists():
                sys.exit(f"missing {path.relative_to(ROOT)}: run data/get_raw.py")
            lines = path.read_text(encoding="utf-8").splitlines()
            out += [TestSentence(f"flores_{split}", str(i), lang, t) for i, t in enumerate(lines, 1)]
    for lang in ("uz", "tr"):
        lines = (raw / "xwmt" / f"uz-tr.{lang}").read_text(encoding="utf-8").splitlines()
        out += [TestSentence("xwmt_test", str(i), lang, t) for i, t in enumerate(lines, 1)]
    return out


def word_ngrams(key: str, n: int = NGRAM) -> set[tuple[str, ...]]:
    words = key.split()
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


class LeakageIndex:
    """Exact keys and word n-grams of the test sentences."""

    def __init__(self, tests: list[TestSentence]):
        self.exact = defaultdict(list)
        self.by_ngram = defaultdict(set)
        self.n_ngrams = {}
        self.tests = tests
        for i, t in enumerate(tests):
            key = match_key(t.text)
            if not key:
                continue
            self.exact[key].append(i)
            grams = word_ngrams(key)
            if grams:
                self.n_ngrams[i] = len(grams)
                for g in grams:
                    self.by_ngram[g].add(i)

    def matches(self, text: str) -> list[tuple[int, str]]:
        """(test index, "exact" or "near") for every test sentence this text matches."""
        key = match_key(text)
        found = [(i, "exact") for i in self.exact.get(key, [])]
        shared = Counter()
        for g in word_ngrams(key):
            for i in self.by_ngram.get(g, ()):
                shared[i] += 1
        exact = {i for i, _ in found}
        found += [(i, "near") for i, n in shared.items()
                  if i not in exact and n / self.n_ngrams[i] >= NEAR_SHARE]
        return found


def find_leakage(pairs: list[Pair], index: LeakageIndex) -> tuple[dict[str, Removal], list[list[str]]]:
    removed, rows = {}, []
    for p in pairs:
        hits = []
        for side in ("uz", "tr"):
            for i, kind in index.matches(getattr(p, side)):
                t = index.tests[i]
                hits.append((kind, side, t))
                rows.append([p.id, side, t.test_set, t.test_id, f"{kind} ({t.lang})"])
        if hits:
            kind, side, t = min(hits, key=lambda h: h[0] != "exact")
            reason = "test_overlap" if kind == "exact" else "test_near_overlap"
            removed[p.id] = Removal(reason, f"{side} matches {t.test_set} {t.test_id} ({t.lang})")
    return removed, rows


# ---------------------------------------------------------------- step 12: dev split


def split_dev(pairs: list[Pair], size: int = DEV_SIZE, corpora=DEV_CORPORA, seed: int = SEED):
    pool = [p for p in pairs if p.corpus in corpora]
    dev_ids = {p.id for p in random.Random(seed).sample(pool, min(size, len(pool)))}
    dev = [p for p in pairs if p.id in dev_ids]
    dev_keys = {match_key(p.uz) for p in dev} | {match_key(p.tr) for p in dev}
    train, removed = [], {}
    for p in pairs:
        if p.id in dev_ids:
            continue
        if match_key(p.uz) in dev_keys or match_key(p.tr) in dev_keys:
            removed[p.id] = Removal("dev_overlap", "shares a side with a dev pair")
        else:
            train.append(p)
    return train, dev, removed


# ---------------------------------------------------------------- pipeline


@dataclass
class Result:
    train: list[Pair]
    dev: list[Pair]
    removed: list[tuple[Pair, Removal]]
    fixes: Counter
    raw_counts: Counter
    limits: dict
    leakage_rows: list


def clean(pairs: list[Pair], predict, score, tests: list[TestSentence], progress: bool = False) -> Result:
    """predict: language ID (see wrong_language_rule); score: list[Pair] -> LaBSE similarities."""
    raw_counts = Counter(p.corpus for p in pairs)
    fixes = Counter()
    removed = []
    kept = []
    for p in pairs:
        fixed, names = fix_pair(p)
        fixes.update((p.corpus, n) for n in names)
        for rule in PAIR_RULES:
            r = rule(fixed)
            if r:
                removed.append((fixed, r))
                break
        else:
            kept.append(fixed)

    dups = find_duplicates(kept)
    removed += [(p, dups[p.id]) for p in kept if p.id in dups]
    kept = [p for p in kept if p.id not in dups]

    length_ratio, ratio_limits = length_ratio_rule(kept)
    wrong_language = wrong_language_rule(predict)
    survivors = []
    for i, p in enumerate(kept, 1):
        r = length_ratio(p) or wrong_language(p)
        if r:
            removed.append((p, r))
        else:
            survivors.append(p)
        if progress and i % 50000 == 0:
            print(f"language check: {i}/{len(kept)}", flush=True)

    survivors = [replace(p, labse=s) for p, s in zip(survivors, score(survivors))]
    if LABSE_MIN is not None:
        bad = {p.id: r for p in survivors if (r := misaligned(p))}
        removed += [(p, bad[p.id]) for p in survivors if p.id in bad]
        survivors = [p for p in survivors if p.id not in bad]

    leaks, leakage_rows = find_leakage(survivors, LeakageIndex(tests))
    removed += [(p, leaks[p.id]) for p in survivors if p.id in leaks]
    survivors = [p for p in survivors if p.id not in leaks]

    train, dev, dev_removed = split_dev(survivors, DEV_SIZE, DEV_CORPORA, SEED)
    removed += [(p, dev_removed[p.id]) for p in survivors if p.id in dev_removed]

    limits = {"max_chars": MAX_CHARS, "length_ratio": {**ratio_limits, "how": f"Tukey fences ({RATIO_K} * IQR) on "
              "log(len(uz) / len(tr)) of the pairs left after the per-pair rules"},
              "lid": {"min_words": LID_MIN_WORDS, "min_prob": LID_MIN_PROB,
                      "accept": {k: sorted(v) for k, v in LID_ACCEPT.items()}},
              "labse": {"model": LABSE_MODEL, "revision": LABSE_REVISION, "min": LABSE_MIN},
              "near_overlap": {"ngram": NGRAM, "share": NEAR_SHARE},
              "dev": {"size": DEV_SIZE, "corpora": list(DEV_CORPORA), "seed": SEED}}
    return Result(train, dev, removed, fixes, raw_counts, limits, leakage_rows)


# ---------------------------------------------------------------- output


def write_tsv(path: Path, rows) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            cells = [str(c) for c in row]
            if any("\t" in c or "\n" in c for c in cells):
                raise ValueError(f"tab or newline in {row[0]}")
            f.write("\t".join(cells) + "\n")


def summary_lines(result: Result) -> list[str]:
    corpora = list(OPUS_CORPORA)
    rem = Counter((r.reason, p.corpus) for p, r in result.removed)
    reasons = list(dict.fromkeys(r.reason for _, r in result.removed))
    train_n = Counter(p.corpus for p in result.train)
    dev_n = Counter(p.corpus for p in result.dev)
    head = "| | " + " | ".join(corpora) + " | total |"
    sep = "|---|" + "---:|" * (len(corpora) + 1)

    def row(name, counts):
        return f"| {name} | " + " | ".join(f"{counts.get(c, 0):,}" for c in corpora) + \
               f" | {sum(counts.get(c, 0) for c in corpora):,} |"

    lines = [head, sep, row("raw pairs", result.raw_counts)]
    lines += [row(f"− {r}", {c: rem[(r, c)] for c in corpora}) for r in reasons]
    lines += [row("**train**", train_n), row("**dev**", dev_n)]
    return lines


def write_stats(result: Result, path: Path) -> None:
    corpora = list(OPUS_CORPORA)
    fix_names = list(dict.fromkeys(n for _, n in result.fixes))
    lines = [
        "# Clean data statistics",
        "",
        "Written by `python data/clean.py`; do not edit by hand. Pairs per corpus after each step",
        "(rules run in this order; a removed pair is counted under the first rule that removed it).",
        "",
        *summary_lines(result),
        "",
        "## Fixes (pairs changed, not removed)",
        "",
        "| fix | " + " | ".join(corpora) + " |",
        "|---|" + "---:|" * len(corpora),
        *[f"| {n} | " + " | ".join(f"{result.fixes.get((c, n), 0):,}" for c in corpora) + " |" for n in fix_names],
        "",
        "## Limits",
        "",
        "```json",
        json.dumps(result.limits, indent=2, ensure_ascii=False),
        "```",
        "",
        "## Test leakage",
        "",
    ]
    by_set = Counter((row[2], row[4].split()[0]) for row in result.leakage_rows)
    if by_set:
        lines += ["| test set | kind | matched training sides |", "|---|---|---:|"]
        lines += [f"| {s} | {k} | {n} |" for (s, k), n in sorted(by_set.items())]
        lines += ["", "Every match is listed in `leakage.tsv`; the pairs are removed from train and dev."]
    else:
        lines.append("No training pair matches a FLORES-200 or X-WMT test sentence.")
    lines += ["", "## Examples of removed pairs", "", "Three random examples per rule (seed 0).", ""]
    rng = random.Random(0)
    by_reason = defaultdict(list)
    for p, r in result.removed:
        by_reason[r.reason].append((p, r))
    for reason, items in by_reason.items():
        lines += [f"### {reason} ({len(items):,})", "", "| id | uz | tr | detail |", "|---|---|---|---|"]
        for p, r in rng.sample(items, min(3, len(items))):
            cell = lambda s: s[:120].replace("|", "\\|") + ("…" if len(s) > 120 else "")  # noqa: E731
            lines.append(f"| {p.id} | {cell(p.uz)} | {cell(p.tr)} | {cell(r.detail)} |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_outputs(result: Result, out_dir: Path = OUT_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, pairs in (("train", result.train), ("dev", result.dev)):
        write_tsv(out_dir / f"{name}.tsv", [TSV_COLUMNS] + [[p.id, p.corpus, p.uz, p.tr, p.labse] for p in pairs])
    write_tsv(out_dir / "removed.tsv", [["id", "corpus", "reason", "detail"]] +
              [[p.id, p.corpus, r.reason, r.detail] for p, r in result.removed])
    write_tsv(out_dir / "leakage.tsv", [["id", "side", "test_set", "test_id", "kind"]] + result.leakage_rows)
    write_stats(result, out_dir / "stats.md")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="print counts, write nothing")
    args = parser.parse_args()

    pairs = load_pairs()
    print(f"loaded {len(pairs):,} pairs from {len(OPUS_CORPORA)} corpora", flush=True)
    tests = load_test_sentences()
    result = clean(pairs, openlid_predict(), labse_scorer(), tests, progress=True)
    print("\n".join(summary_lines(result)))
    print(f"length ratio limits: {result.limits['length_ratio']['low']}-{result.limits['length_ratio']['high']}")
    if args.dry_run:
        print("dry run: nothing written")
        return
    write_outputs(result)
    print(f"wrote {OUT_DIR.relative_to(ROOT)}/{{train,dev,removed,leakage}}.tsv and stats.md")


if __name__ == "__main__":
    main()
