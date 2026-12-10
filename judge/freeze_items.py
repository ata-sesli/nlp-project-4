"""Step 1: freeze the judged items BEFORE anyone looks at any system output.

  python judge/freeze_items.py --flores-dir data/flores --n 200 --human-n 100 --seed 20261210

Picks `n` FLORES devtest items with a fixed seed; the first `human-n` of the random order are the
held-out items for human calibration. Writes frozen/items.json with the seed, the ids and their sha256.
Commit this file to the repo right away: the commit time shows the items were fixed before the outputs.
It refuses to overwrite an existing file (use --force only if nobody has seen any output yet).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run as `python judge/<script>.py`
from judge.common import load_flores, now_utc, read_json, sha256_file, sha256_text, write_json, flores_ids_in_order


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flores-dir", default="data/flores")
    ap.add_argument("--split", default="devtest")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--human-n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--out", default="frozen/items.json")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    if Path(args.out).exists() and not args.force:
        sys.exit(f"{args.out} already exists: items are frozen. Use --force only if nobody has seen any output.")
    ids = flores_ids_in_order(args.flores_dir, args.split)
    rows = load_flores(args.flores_dir, args.split)
    if args.n > len(ids) or args.human_n > args.n:
        sys.exit("need human-n <= n <= number of items")
    order = random.Random(args.seed).sample(ids, args.n)
    position = {i: k for k, i in enumerate(ids)}
    judge_items = sorted(order, key=position.get)
    human_items = sorted(order[: args.human_n], key=position.get)
    rec_path = Path(args.flores_dir) / "flores_record.json"
    record = {
        "split": args.split, "seed": args.seed, "n": args.n, "human_n": args.human_n,
        "judge_items": judge_items, "human_items": human_items,
        "items_sha256": sha256_text(json.dumps([judge_items, human_items])),
        "articles_in_judge_items": len({rows[i]["url"] for i in judge_items}),
        "flores_revision": read_json(rec_path)["revision"] if rec_path.exists() else None,
        "flores_tsv_sha256": sha256_file(Path(args.flores_dir) / f"{args.split}.tsv"),
        "created_utc": now_utc(),
        "rule": "Frozen before any output was seen. Prompt tuning uses FLORES dev only, never these items.",
    }
    write_json(args.out, record)
    print(f"froze {args.n} items ({args.human_n} for humans) from {record['articles_in_judge_items']} articles "
          f"-> {args.out}\nitems_sha256 {record['items_sha256']}\nCommit this file now.")


if __name__ == "__main__":
    main()
