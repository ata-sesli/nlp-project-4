"""Step 2: build the A/B pairs for the judge and the humans, and seal the A/B answer key.

  python judge/make_pairs.py --items frozen/items.json --flores-dir data/flores --outputs outputs \
      --comparisons D1:P1,D1:D2,D2:D3 --directions uz-tr,tr-uz

Reads outputs/{system}_{direction}.txt (line i = row i of data/flores/devtest.tsv).
For every frozen item, comparison and direction it makes one pair. Which system is A is random and
balanced: in each comparison and direction, half of the pairs have the first system in position A.
Public:  pairs/pairs.jsonl (texts only, no system names) and pairs/pairs_manifest.json (hashes, counts).
Secret:  sealed/ab_key_<X>-vs-<Y>.json, one file per comparison (pair -> which system is A and which is B).
         Give them to a teammate who does not run the judge, or keep them closed, until every judgment and
         every human vote of that comparison is saved. Their sha256 is in the manifest, so a change shows.
"""
from __future__ import annotations

import argparse
import random
import secrets
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run as `python judge/<script>.py`
from judge.common import (direction_codes, flores_ids_in_order, load_flores, now_utc, read_json, read_lines,
                          same_text, sha256_file, sha256_text, write_json)


def key_name(label: str) -> str:
    return label.replace("~", "-vs-")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", default="frozen/items.json")
    ap.add_argument("--flores-dir", default="data/flores")
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--comparisons", default="D1:P1,D1:D2,D2:D3", help="X:Y,X:Y,... (system codes)")
    ap.add_argument("--directions", default="uz-tr,tr-uz")
    ap.add_argument("--out", default="pairs")
    ap.add_argument("--sealed-dir", default="sealed")
    ap.add_argument("--seed", type=int, default=None, help="only for tests; default = unpredictable random")
    ap.add_argument("--force", action="store_true", help="overwrite existing pairs and key")
    args = ap.parse_args(argv)

    out = Path(args.out)
    if (out / "pairs.jsonl").exists() and not args.force:
        sys.exit(f"{out / 'pairs.jsonl'} exists. Pairs are made once; use --force only before any judging.")
    items = read_json(args.items)
    split = items["split"]
    flores = load_flores(args.flores_dir, split)
    order = flores_ids_in_order(args.flores_dir, split)
    human = set(items["human_items"])
    rng = random.Random(args.seed) if args.seed is not None else secrets.SystemRandom()
    comparisons = [tuple(c.split(":")) for c in args.comparisons.split(",") if c]
    directions = [d for d in args.directions.split(",") if d]

    outputs, out_info = {}, {}
    for direction in directions:
        for system in sorted({s for c in comparisons for s in c}):
            path = Path(args.outputs) / f"{system}_{direction}.txt"
            if not path.exists():
                sys.exit(f"missing output file {path}")
            lines = read_lines(path)
            if len(lines) != len(order):
                sys.exit(f"{path} has {len(lines)} lines, FLORES {split} has {len(order)}: "
                         f"line i must be the translation of row i of {split}.tsv")
            outputs[(system, direction)] = dict(zip(order, lines))
            out_info[path.name] = {"sha256": sha256_file(path), "lines": len(lines),
                                   "empty_lines": sum(1 for x in lines if not x.strip())}

    pairs, keys, counts = [], {}, Counter()
    for (x, y) in comparisons:
        label = f"{x}~{y}"
        for direction in directions:
            src_code, tgt_code = direction_codes(direction)
            ids = items["judge_items"]
            flips = [True] * (len(ids) // 2) + [False] * (len(ids) - len(ids) // 2)
            rng.shuffle(flips)
            for item_id, flip in zip(ids, flips):
                row = flores[item_id]
                tx, ty = outputs[(x, direction)][item_id], outputs[(y, direction)][item_id]
                a_sys, b_sys, a, b = (y, x, ty, tx) if flip else (x, y, tx, ty)
                pid = f"{direction}|{label}|{item_id}"
                pairs.append({
                    "pair_id": pid, "split": split, "direction": direction, "src_code": src_code,
                    "tgt_code": tgt_code, "comparison": label, "item_id": item_id, "url": row["url"],
                    "domain": row.get("domain", ""), "source": row[src_code], "reference": row[tgt_code],
                    "english": row["eng_Latn"], "A": a, "B": b, "A_sha": sha256_text(a)[:16],
                    "B_sha": sha256_text(b)[:16], "identical": same_text(a, b), "human": item_id in human,
                })
                keys.setdefault(label, {})[pid] = {"A": a_sys, "B": b_sys}
                counts[(label, direction, "pairs")] += 1
                counts[(label, direction, "identical")] += int(same_text(a, b))

    out.mkdir(parents=True, exist_ok=True)
    pairs_path = out / "pairs.jsonl"
    with open(pairs_path, "w", encoding="utf-8") as f:
        import json
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    pairs_sha = sha256_file(pairs_path)
    sealed = {}
    for label, key in keys.items():
        kpath = Path(args.sealed_dir) / f"ab_key_{key_name(label)}.json"
        write_json(kpath, {"created_utc": now_utc(), "comparison": label, "pairs_sha256": pairs_sha, "key": key})
        sealed[label] = {"file": str(kpath), "sha256": sha256_file(kpath)}
    manifest = {
        "created_utc": now_utc(), "split": split, "items_sha256": items["items_sha256"],
        "flores_revision": items.get("flores_revision"), "comparisons": [f"{x}~{y}" for x, y in comparisons],
        "directions": directions, "pairs_file": str(pairs_path), "pairs_sha256": pairs_sha,
        "sealed_keys": sealed, "outputs": out_info,
        "counts": {f"{c}|{d}": {"pairs": counts[(c, d, 'pairs')], "identical": counts[(c, d, 'identical')]}
                   for c, d in sorted({(k[0], k[1]) for k in counts})},
        "rule": "Do not open the sealed key until every judgment is saved.",
    }
    write_json(out / "pairs_manifest.json", manifest)
    print(f"{len(pairs)} pairs -> {pairs_path}")
    for label, info in sealed.items():
        print(f"sealed key {label} -> {info['file']} (sha256 {info['sha256'][:16]}...)")
    for k, v in manifest["counts"].items():
        print(f"  {k}: {v['pairs']} pairs, {v['identical']} identical")


if __name__ == "__main__":
    main()
