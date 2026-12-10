"""Human votes: make a blind voting sheet for one reviewer, and read the votes back.

  python judge/human_sheet.py make --pairs pairs/pairs.jsonl --comparison D1:P1 --reviewer enes
  python judge/human_sheet.py read --sheet human/enes_D1-vs-P1.xlsx

make: one Excel file per reviewer, with an Instructions tab and one tab per direction. Only the items held
      out for humans, without pairs whose two translations are identical. A and B are shuffled again for
      each reviewer; the order is kept in human/<reviewer>_<comparison>.json (it shows no system names).
      Columns: source, human reference (FLORES, professional translator), English original, translation A,
      translation B, vote (A / B / tie / review), note. --no-reference / --no-english hide those columns
      (for a bilingual reviewer who should vote from the source only).
read: checks every vote and writes human/<reviewer>_<comparison>_votes.jsonl in the original A/B positions.
The sheet holds FLORES text: share it privately, never in a public place.
"""
from __future__ import annotations

import argparse
import random
import secrets
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run as `python judge/<script>.py`
from judge.common import LANG_NAMES, append_jsonl, now_utc, read_json, read_jsonl, sha256_file, write_json
from judge.prompts import normalize_verdict, swap_verdict

VOTE_HEADER = "Vote (A / B / tie / review)"
INSTRUCTIONS = [
    "How to vote",
    "",
    "1. Read the source sentence. The human reference was written by a professional translator, and the English "
    "sentence is the original text. Use them to understand the source.",
    "2. Compare translation A and translation B. Meaning comes first: names, numbers, dates, who did what to whom, "
    "negation (not / no), tense, and missing or added parts. Grammar and fluency only break a tie.",
    "3. Vote in the Vote column (pick from the list):",
    "   A = A keeps the meaning better.   B = B keeps the meaning better.",
    "   tie = both keep the same meaning equally well (or both are equally bad).",
    "   review = you cannot decide, for example because the source can be read in two ways.",
    "4. A different word order or a synonym is not an error if the meaning is the same.",
    "5. Do not use Google Translate, ChatGPT, Gemini or any other AI or translation tool. "
    "A dictionary for single words is fine.",
    "6. Do not look at the judge's results and do not discuss items with the other reviewer until you have finished.",
    "7. Write a short note when you vote review, or when you see something interesting (e.g. a wrong name, a lost "
    "negation, a word left in English).",
    "8. Save the file with the same name and send it back.",
]


def key_name(label: str) -> str:
    return label.replace("~", "-vs-")


def make(args):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    from openpyxl.worksheet.datavalidation import DataValidation

    label = args.comparison.replace(":", "~")
    pairs = [p for p in read_jsonl(args.pairs) if p["comparison"] == label and p.get("human")
             and not p.get("identical")]
    if not pairs:
        sys.exit(f"no human pairs for {label} in {args.pairs}")
    rng = random.Random(args.seed) if args.seed is not None else secrets.SystemRandom()
    out = Path(args.out_dir)
    base = f"{args.reviewer}_{key_name(label)}"
    xlsx, side = out / f"{base}.xlsx", out / f"{base}.json"
    if xlsx.exists() and not args.force:
        sys.exit(f"{xlsx} exists (use --force to make a new one; old votes in it would be lost)")

    wb = Workbook()
    ws0 = wb.active
    ws0.title = "Instructions"
    for i, line in enumerate(INSTRUCTIONS, start=1):
        ws0.cell(row=i, column=1, value=line).alignment = Alignment(wrap_text=True)
    ws0.cell(row=1, column=1).font = Font(bold=True, size=13)
    ws0.column_dimensions["A"].width = 120

    rows_meta = []
    for direction in sorted({p["direction"] for p in pairs}, key=lambda d: (d != "uz-tr", d)):
        dp = [p for p in pairs if p["direction"] == direction]
        if args.limit_per_direction:
            dp = dp[: args.limit_per_direction]
        rng.shuffle(dp)
        src = LANG_NAMES[dp[0]["src_code"]]
        tgt = LANG_NAMES[dp[0]["tgt_code"]]
        cols = [("#", 5), (f"Source ({src})", 45)]
        if not args.no_reference:
            cols.append((f"Human reference ({tgt})", 45))
        if not args.no_english:
            cols.append(("English original", 40))
        cols += [(f"Translation A ({tgt})", 45), (f"Translation B ({tgt})", 45), (VOTE_HEADER, 12), ("Note", 30)]
        ws = wb.create_sheet(direction)
        for j, (name, width) in enumerate(cols, start=1):
            c = ws.cell(row=1, column=j, value=name)
            c.font = Font(bold=True)
            c.alignment = Alignment(wrap_text=True, vertical="top")
            ws.column_dimensions[c.column_letter].width = width
        ws.freeze_panes = "B2"
        dv = DataValidation(type="list", formula1='"A,B,tie,review"', allow_blank=True)
        ws.add_data_validation(dv)
        for i, p in enumerate(dp, start=1):
            flip = rng.random() < 0.5
            a, b = (p["B"], p["A"]) if flip else (p["A"], p["B"])
            vals = [i, p["source"]]
            if not args.no_reference:
                vals.append(p["reference"])
            if not args.no_english:
                vals.append(p["english"])
            vals += [a, b, None, None]
            for j, v in enumerate(vals, start=1):
                ws.cell(row=i + 1, column=j, value=v).alignment = Alignment(wrap_text=True, vertical="top")
            dv.add(ws.cell(row=i + 1, column=len(cols) - 1))
            rows_meta.append({"sheet": direction, "number": i, "pair_id": p["pair_id"], "flipped": flip})
    out.mkdir(parents=True, exist_ok=True)
    wb.save(xlsx)
    write_json(side, {"reviewer": args.reviewer, "comparison": label, "created_utc": now_utc(),
                      "pairs_sha256": sha256_file(args.pairs), "shows_reference": not args.no_reference,
                      "shows_english": not args.no_english, "rows": rows_meta})
    print(f"{len(rows_meta)} items -> {xlsx} (order file {side})")


def read(args):
    from openpyxl import load_workbook

    sheet = Path(args.sheet)
    side = read_json(args.order or sheet.with_suffix(".json"))
    meta = {(r["sheet"], int(r["number"])): r for r in side["rows"]}
    wb = load_workbook(sheet, data_only=True)
    votes, problems = {}, []
    for ws in wb.worksheets[1:]:
        header = [c.value for c in ws[1]]
        if VOTE_HEADER not in header:
            problems.append(f"tab {ws.title}: no '{VOTE_HEADER}' column")
            continue
        iv, inote = header.index(VOTE_HEADER), header.index("Note")
        for row in ws.iter_rows(min_row=2, values_only=True):
            if row[0] is None:
                continue
            m = meta.get((ws.title, int(row[0])))
            if m is None:
                problems.append(f"tab {ws.title} row #{row[0]}: not in the order file")
                continue
            shown = normalize_verdict(str(row[iv]).strip() if row[iv] is not None else "")
            if shown is None:
                problems.append(f"tab {ws.title} row #{row[0]}: no valid vote ({row[iv]!r})")
                continue
            votes[m["pair_id"]] = {"pair_id": m["pair_id"], "reviewer": side["reviewer"],
                                   "comparison": side["comparison"], "direction": ws.title,
                                   "vote": swap_verdict(shown) if m["flipped"] else shown, "vote_shown": shown,
                                   "flipped": m["flipped"], "note": row[inote] or "",
                                   "saw_reference": side.get("shows_reference", True),
                                   "saw_english": side.get("shows_english", True)}
    missing = len(meta) - len(votes)
    if problems:
        print("Problems:\n  " + "\n  ".join(problems[:50]))
    if missing and not args.allow_missing:
        sys.exit(f"{missing} of {len(meta)} items have no valid vote. Fix the sheet or use --allow-missing.")
    out = Path(args.out or sheet.with_name(sheet.stem + "_votes.jsonl"))
    if out.exists():
        out.unlink()
    stamp, sha = now_utc(), sha256_file(sheet)
    for v in votes.values():
        append_jsonl(out, {**v, "sheet_sha256": sha, "read_utc": stamp})
    print(f"{len(votes)} votes ({missing} missing) -> {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--pairs", default="pairs/pairs.jsonl")
    m.add_argument("--comparison", default="D1:P1")
    m.add_argument("--reviewer", required=True)
    m.add_argument("--out-dir", default="human")
    m.add_argument("--limit-per-direction", type=int, default=None, help="e.g. 50 if time is short")
    m.add_argument("--no-reference", action="store_true")
    m.add_argument("--no-english", action="store_true")
    m.add_argument("--seed", type=int, default=None, help="only for tests")
    m.add_argument("--force", action="store_true")
    r = sub.add_parser("read")
    r.add_argument("--sheet", required=True)
    r.add_argument("--order", default=None, help="order file (default: same name .json)")
    r.add_argument("--out", default=None)
    r.add_argument("--allow-missing", action="store_true")
    args = ap.parse_args(argv)
    make(args) if args.cmd == "make" else read(args)


if __name__ == "__main__":
    main()
