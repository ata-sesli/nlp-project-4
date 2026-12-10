"""Fake FLORES-like data and fake system outputs, so the pipeline can be tested without any download."""
from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from judge.common import write_json, write_lines, write_tsv

UZ_WORDS = "bola kitob maktab shahar yangi katta kichik bugun kecha ertaga o'qidi keldi ketdi yozdi uy ona ota".split()
TR_WORDS = "çocuk kitap okul şehir yeni büyük küçük bugün dün yarın okudu geldi gitti yazdı ev anne baba".split()
EN_WORDS = "child book school city new big small today yesterday tomorrow read came went wrote home mother father".split()


def sentence(rng: random.Random, words: list[str], k: int, number: int | None, neg: str | None, comma: bool) -> str:
    ws = [rng.choice(words) for _ in range(k)]
    if number is not None:
        ws.insert(rng.randrange(len(ws)), str(number))
    if comma:
        ws.insert(len(ws) // 2, ws.pop(len(ws) // 2) + ",")
    if neg:
        ws.append(neg)
    s = " ".join(ws)
    return s[0].upper() + s[1:] + "."


def make_flores(root: Path, n_dev: int = 80, n_devtest: int = 120, seed: int = 1) -> None:
    rng = random.Random(seed)
    for split, n in (("dev", n_dev), ("devtest", n_devtest)):
        rows = []
        for i in range(n):
            k = rng.randint(6, 12)
            num = rng.randint(2, 2000) if rng.random() < 0.5 else None
            neg = rng.random() < 0.25
            comma = rng.random() < 0.6
            seed_i = rng.random()
            r_uz, r_tr, r_en = random.Random(seed_i), random.Random(seed_i), random.Random(seed_i)
            rows.append({"id": str(i), "url": f"https://example.org/{split}/article{i // 4}", "domain": "wikinews",
                         "topic": "test",
                         "uzn_Latn": sentence(r_uz, UZ_WORDS, k, num, "emas" if neg else None, comma),
                         "tur_Latn": sentence(r_tr, TR_WORDS, k, num, "değil" if neg else None, comma),
                         "eng_Latn": sentence(r_en, EN_WORDS, k, num, "not" if neg else None, comma)})
            if i % 7 == 3:  # "He ..." sentences, for the hidden-role trust test
                row = rows[-1]
                for col, pron in (("uzn_Latn", "U"), ("tur_Latn", "O"), ("eng_Latn", "He")):
                    row[col] = pron + " " + row[col][0].lower() + row[col][1:]
        write_tsv(root / "data/flores" / f"{split}.tsv", rows,
                  ["id", "url", "domain", "topic", "uzn_Latn", "tur_Latn", "eng_Latn"])
        write_lines(root / "data/flores" / f"ids_{split}.txt", [r["id"] for r in rows])
    write_json(root / "data/flores/flores_record.json", {"dataset": "FLORES-200", "revision": "fake-revision",
                                                         "splits": {}})


def degrade(text: str, rng: random.Random, p_drop: float) -> str:
    ws = text.split()
    kept = [w for w in ws if rng.random() > p_drop] or ws[:1]
    return " ".join(kept)


def make_outputs(root: Path, systems=("D1", "P1", "D2", "D3"), seed: int = 2) -> None:
    from judge.common import read_tsv
    rows = read_tsv(root / "data/flores/devtest.tsv")
    quality = {"D1": 0.15, "P1": 0.3, "D2": 0.05, "D3": 0.5}
    for direction, tgt in (("uz-tr", "tur_Latn"), ("tr-uz", "uzn_Latn")):
        for s in systems:
            rng = random.Random(f"{seed}{s}{direction}")
            lines = [r[tgt] if (s == "D2" and i % 3 == 0) else degrade(r[tgt], rng, quality[s])
                     for i, r in enumerate(rows)]
            write_lines(root / "outputs" / f"{s}_{direction}.txt", lines)
