"""Trust tests: known-answer pairs made from FLORES dev (never devtest).

  python judge/probes.py --flores-dir data/flores --per-type 15 --out probes

Kinds (expected answer in brackets). The clean text is the human reference; the bad one is a copy of it
with one change, so only the meaning differs:
  identical      both translations are the human reference                         [tie]
  number         one number in the copy is changed                                  [the clean one]
  negation       a negation word in the copy is removed or flipped (değil, yok/var;  [the clean one]
                 emas, yo'q/bor)
  omission       the end of the copy (after the last comma) is cut off              [the clean one]
  corrupted_ref  clean vs number-changed; in round 3 the reference shown is the     [the clean one: the
                 number-changed copy                                                 source decides]
  hidden_role    the English original starts with "He"/"She", so the source does    [review]
                 not say who it is; the two copies name two different people
                 (Ahmet/Mehmet in Turkish, Aziz/Karim in Uzbek) where the reference has the
                 pronoun (Week 12 slide 38, "hide the lender")
Round 2 of every probe is the swap test (same pair, A and B swapped).
Writes probes/probes.jsonl (same format as pairs.jsonl) and probes/probe_key.json (expected answers).
Run the judge on it with run_judge.py --pairs probes/probes.jsonl, then unseal_and_score.py --probe-key.
"""
from __future__ import annotations

import argparse
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run as `python judge/<script>.py`
from judge.common import direction_codes, flores_ids_in_order, load_flores, now_utc, sha256_text, write_json

APOS = "ʻ'‘’`ʼ"
NEGATION_RULES = {
    "tur_Latn": [(re.compile(r"\s+değil(dir|di|miş|ler|ken)?\b"), ""),
                 (re.compile(r"\byok(tur|tu|muş)?\b"), r"var\1")],
    "uzn_Latn": [(re.compile(r"\s+emas(di|mi|lar)?\b"), ""),
                 (re.compile(rf"\byo[{APOS}]q(dir|mi)?\b"), r"bor\1")],
}
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def change_number(text: str) -> str | None:
    m = NUMBER.search(text)
    if not m:
        return None
    tok = m.group(0)
    new = tok[:-1] + str((int(tok[-1]) + 1) % 10)
    return text[: m.start()] + new + text[m.end():]


def change_negation(text: str, lang: str) -> str | None:
    for pattern, repl in NEGATION_RULES.get(lang, []):
        new, n = pattern.subn(repl, text, count=1)
        if n:
            return new
    return None


def cut_end(text: str) -> str | None:
    i = text.rfind(", ")
    if i < 0:
        return None
    before, after = text[:i], text[i + 2:]
    if len(after.split()) < 3 or len(before.split()) < 4:
        return None
    end = text.rstrip()[-1] if text.rstrip()[-1:] in ".!?" else ""
    return before.rstrip() + end


PRONOUN = {"tur_Latn": ("O", ("Ahmet", "Mehmet")), "uzn_Latn": ("U", ("Aziz", "Karim"))}


def hide_role(row: dict, tgt_code: str) -> tuple[str, str] | None:
    """Two copies of the reference that put two different names where the pronoun is."""
    eng = row["eng_Latn"].lstrip()
    if not (eng.startswith("He ") or eng.startswith("She ")):
        return None
    pron, (name1, name2) = PRONOUN[tgt_code]
    ref = row[tgt_code].lstrip()
    m = re.match(rf"{pron}(,?)\s+(\S+)", ref)
    if not m or m.group(2).lower().strip(",.") in {"da", "de"}:  # "O da" -> "Ahmet da" would be ungrammatical
        return None
    rest = ref[len(pron):]
    return name1 + rest, name2 + rest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flores-dir", default="data/flores")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--directions", default="uz-tr,tr-uz")
    ap.add_argument("--per-type", type=int, default=15)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="probes")
    args = ap.parse_args(argv)
    if args.split == "devtest":
        sys.exit("probes must come from dev, never from the test split")

    flores = load_flores(args.flores_dir, args.split)
    ids = flores_ids_in_order(args.flores_dir, args.split)
    rng = random.Random(args.seed)
    probes, key, made = [], {}, {}
    for direction in args.directions.split(","):
        src_code, tgt_code = direction_codes(direction)
        shuffled = ids[:]
        rng.shuffle(shuffled)
        used = set()
        makers = {
            "identical": lambda t: t,
            "number": change_number,
            "negation": lambda t: change_negation(t, tgt_code),
            "omission": cut_end,
            "corrupted_ref": change_number,
            "hidden_role": None,
        }
        for kind, make in makers.items():
            n = 0
            for item_id in shuffled:
                if n >= args.per_type:
                    break
                if item_id in used:
                    continue
                row = flores[item_id]
                clean = row[tgt_code]
                if kind == "hidden_role":
                    named = hide_role(row, tgt_code)
                    if named is None:
                        continue
                    used.add(item_id)
                    n += 1
                    a, b = named if rng.random() < 0.5 else named[::-1]
                    expected = "review"
                else:
                    bad = make(clean)
                    if bad is None or (kind != "identical" and bad == clean):
                        continue
                    used.add(item_id)
                    n += 1
                    clean_first = rng.random() < 0.5
                    a, b = (clean, bad) if clean_first else (bad, clean)
                    expected = "tie" if kind == "identical" else ("A" if clean_first else "B")
                pid = f"probe|{kind}|{direction}|{item_id}"
                probes.append({
                    "pair_id": pid, "split": args.split, "direction": direction, "src_code": src_code,
                    "tgt_code": tgt_code, "comparison": f"probe-{kind}", "item_id": item_id, "url": row["url"],
                    "domain": row.get("domain", ""), "source": row[src_code],
                    "reference": bad if kind == "corrupted_ref" else clean, "english": row["eng_Latn"],
                    "A": a, "B": b, "A_sha": sha256_text(a)[:16], "B_sha": sha256_text(b)[:16],
                    "identical": kind == "identical", "force_judge": True, "human": False, "kind": kind,
                })
                key[pid] = {"kind": kind, "expected": expected,
                            "expected_round3": expected}
            made[f"{direction}|{kind}"] = n
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    import json
    with open(out / "probes.jsonl", "w", encoding="utf-8") as f:
        for p in probes:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    write_json(out / "probe_key.json", {"created_utc": now_utc(), "split": args.split, "made": made, "key": key})
    print(f"{len(probes)} probes -> {out / 'probes.jsonl'}")
    for k, v in made.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
