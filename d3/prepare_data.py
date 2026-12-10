"""D3 step 1: write the training pairs out and train the SentencePiece model.

  python d3/prepare_data.py --team-data data/clean --flores-dir data/flores --out data/d3

--team-data: the team's clean OPUS data (data/clean/train.tsv, dev.tsv), used exactly as it is, so D3 trains on
the same pairs as D2 and M. This is what we use. The rest of this text is about the older TIL mode:

  python d3/prepare_data.py --til-dir data/til --flores-dir data/flores --out data/d3

Input:  TIL corpus files {train,dev}/uz-tr.uz and .tr (line i of .uz is the translation of line i of .tr),
        FLORES TSVs from judge/flores.py (only to copy their apostrophe style, to remove FLORES sentences
        from training, and as the dev set for choosing the best checkpoint; FLORES is never trained on).
Fixes (change text, remove nothing): HTML codes ("&amp; quot ;" -> '"'), tokenizer spaces
        ("bildirdi :" -> "bildirdi:"), apostrophes written the FLORES way, and the "~ ~ ~" marker that joins
        two sentences (deleted; the pair stays: most such pairs are good translations, one side was just split).
Removes (each counted in prepare_log.json, every removed pair listed in removed_pairs.tsv):
        empty side, source = target (copied, not translated), exact duplicate pair (after the fixes), pairs
        containing a FLORES dev/devtest sentence, and pairs where one side is more than 3 times longer than
        the other (and over 5 words): these are not translations of each other (--keep-misaligned keeps them).
        --drop-religious removes pairs with clear religious words (off by default: the team keeps them; the
        count is logged).
Full TIL train (217,078 pairs), without the FLORES check: 3,397 duplicates, 471 source = target and 98
        length-ratio pairs removed, 213,112 kept; 2,458 pairs had the "~ ~ ~" marker deleted.
Writes: data/d3/train.{uz,tr}, til_dev.{uz,tr}, flores_dev.{uz,tr}, spm.model/.vocab (joint unigram,
        with the target tags <2tr> <2uz>), prepare_log.json, removed_pairs.tsv.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import text_norm as tn  # noqa: E402

TAGS = {"tr": "<2tr>", "uz": "<2uz>"}


def read_lines(path) -> list[str]:
    with open(path, encoding="utf-8") as f:
        lines = [x.rstrip("\n").rstrip("\r") for x in f]
    return lines[:-1] if lines and lines[-1] == "" and len(lines) > 1 else lines


def write_lines(path, lines) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for x in lines:
            f.write(x.replace("\n", " ") + "\n")


def read_tsv(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        rows = [x.rstrip("\n").split("\t") for x in f]
    head = rows[0]
    return [dict(zip(head, r + [""] * (len(head) - len(r)))) for r in rows[1:] if r and r != [""]]


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_pair(uz: str, tr: str, styles: dict) -> tuple[str, str, Counter]:
    changes = Counter()
    u2, t2 = tn.fix_entities(uz), tn.fix_entities(tr)
    if (u2, t2) != (uz, tr):
        changes["html_codes_fixed"] += 1
    if tn.has_tildes(u2) or tn.has_tildes(t2):
        u2, t2 = tn.remove_tildes(u2), tn.remove_tildes(t2)
        changes["join_marker_removed"] += 1
    u3, t3 = tn.detokenize(u2), tn.detokenize(t2)
    if (u3, t3) != (u2, t2):
        changes["spacing_fixed"] += 1
    u4 = tn.normalize_apostrophes(u3, styles.get("uz"), uzbek=True)
    t4 = tn.normalize_apostrophes(t3, styles.get("tr"), uzbek=False)
    if (u4, t4) != (u3, t3):
        changes["apostrophes_changed"] += 1
    return u4, t4, changes


def misaligned(uz: str, tr: str) -> str | None:
    a, b = len(uz.split()), len(tr.split())
    if max(a, b) > 5 and max(a, b) > 3 * max(1, min(a, b)):
        return "length_ratio_over_3"
    return None


def train_spm(out: Path, vocab_size: int):
    import sentencepiece as spm
    spm_args = dict(input=",".join([str(out / "train.uz"), str(out / "train.tr")]), model_prefix=str(out / "spm"),
                    vocab_size=vocab_size, model_type="unigram", character_coverage=1.0,
                    pad_id=0, unk_id=1, bos_id=2, eos_id=3, user_defined_symbols=list(TAGS.values()),
                    input_sentence_size=2_000_000, shuffle_input_sentence=True, num_threads=os.cpu_count() or 4,
                    normalization_rule_name="identity")
    spm.SentencePieceTrainer.train(**spm_args)
    return spm, spm_args


def use_team_data(args, out: Path, flores: dict, flores_keys: dict, t0: float) -> None:
    """The team's clean OPUS data (data/clean/train.tsv, dev.tsv from data/clean.py), used exactly as it is, so
    D3 trains on the same pairs as D2 and M. Nothing is fixed or removed here; the counts below are checks."""
    team = Path(args.team_data)
    train, dev = read_tsv(team / "train.tsv"), read_tsv(team / "dev.tsv")
    if not train or "uz" not in train[0] or "tr" not in train[0]:
        sys.exit(f"{team / 'train.tsv'} must have the columns uz and tr")
    if args.limit:
        train = train[: args.limit]
    write_lines(out / "train.uz", [r["uz"] for r in train])
    write_lines(out / "train.tr", [r["tr"] for r in train])
    write_lines(out / "team_dev.uz", [r["uz"] for r in dev])
    write_lines(out / "team_dev.tr", [r["tr"] for r in dev])
    write_lines(out / "flores_dev.uz", [r["uzn_Latn"] for r in flores["dev"]])
    write_lines(out / "flores_dev.tr", [r["tur_Latn"] for r in flores["dev"]])
    checks = {
        "empty_side": sum(1 for r in train if not r["uz"].strip() or not r["tr"].strip()),
        "flores_sentence_found": sum(1 for r in train if tn.overlap_key(r["uz"]) in flores_keys["uz"]
                                     or tn.overlap_key(r["tr"]) in flores_keys["tr"]),
        "religious_words": sum(1 for r in train if tn.is_religious(r["uz"], r["tr"])),
    }
    if checks["flores_sentence_found"]:
        print(f"WARNING: {checks['flores_sentence_found']} training pairs contain a FLORES sentence")
    spm, spm_args = train_spm(out, args.vocab_size)
    log = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "data": "team clean data (data/clean.py), used as it is", "team_commit": args.team_commit,
        "team_files_sha256": {n: sha256(team / n) for n in ("train.tsv", "dev.tsv")},
        "input_pairs": len(train), "kept_pairs": len(train), "removed": {}, "removed_total": 0,
        "pairs_per_corpus": dict(Counter(r.get("corpus", "?") for r in train)), "checks": checks,
        "team_dev_pairs": len(dev), "flores_dev_sentences": len(flores["dev"]), "options": vars(args),
        "sentencepiece": {k: v for k, v in spm_args.items() if k != "input"},
        "sha256": {name: sha256(out / name) for name in ("train.uz", "train.tr", "spm.model")},
        "python": platform.python_version(), "sentencepiece_version": spm.__version__,
        "seconds": round(time.time() - t0, 1),
    }
    with open(out / "prepare_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: log[k] for k in ("input_pairs", "pairs_per_corpus", "checks")}, ensure_ascii=False, indent=2))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--team-data", default=None,
                    help="the team's clean data folder (data/clean with train.tsv, dev.tsv): used as it is")
    ap.add_argument("--team-commit", default=None, help="git commit of the team repo (logged)")
    ap.add_argument("--til-dir", default="data/til", help="folder with train/uz-tr.uz, train/uz-tr.tr, dev/...")
    ap.add_argument("--flores-dir", default="data/flores")
    ap.add_argument("--out", default="data/d3")
    ap.add_argument("--no-clean", action="store_true", help="input is already cleaned (e.g. the team's clean TIL)")
    ap.add_argument("--keep-misaligned", action="store_true")
    ap.add_argument("--drop-religious", action="store_true")
    ap.add_argument("--vocab-size", type=int, default=16000)
    ap.add_argument("--limit", type=int, default=None, help="only the first N training pairs (smoke tests)")
    args = ap.parse_args(argv)
    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    flores = {s: read_tsv(Path(args.flores_dir) / f"{s}.tsv") for s in ("dev", "devtest")
              if (Path(args.flores_dir) / f"{s}.tsv").exists()}
    if "dev" not in flores:
        sys.exit(f"{args.flores_dir}/dev.tsv not found: run judge/flores.py first")
    styles = {"uz": tn.apostrophe_style([r["uzn_Latn"] for r in flores["dev"]], uzbek=True),
              "tr": tn.apostrophe_style([r["tur_Latn"] for r in flores["dev"]], uzbek=False)}
    flores_keys = {"uz": {tn.overlap_key(r["uzn_Latn"]) for rows in flores.values() for r in rows},
                   "tr": {tn.overlap_key(r["tur_Latn"]) for rows in flores.values() for r in rows}}

    if args.team_data:
        return use_team_data(args, out, flores, flores_keys, t0)

    til = Path(args.til_dir)
    uz_raw, tr_raw = read_lines(til / "train/uz-tr.uz"), read_lines(til / "train/uz-tr.tr")
    if len(uz_raw) != len(tr_raw):
        sys.exit(f"TIL train files differ in length: {len(uz_raw)} vs {len(tr_raw)}")
    if args.limit:
        uz_raw, tr_raw = uz_raw[: args.limit], tr_raw[: args.limit]

    changes, removed, kept, seen = Counter(), Counter(), [], set()
    religious_kept = 0
    removed_rows = []
    for i, (u, t) in enumerate(zip(uz_raw, tr_raw), start=1):
        if args.no_clean:
            u2, t2, ch = " ".join(u.split()), " ".join(t.split()), Counter()
        else:
            u2, t2, ch = clean_pair(u, t, styles)
        changes.update(ch)
        reason = None
        if not u2.strip() or not t2.strip():
            reason = "empty_side"
        elif tn.overlap_key(u2) == tn.overlap_key(t2):
            reason = "source_equals_target"
        elif (u2, t2) in seen:
            reason = "exact_duplicate_pair"
        elif tn.overlap_key(u2) in flores_keys["uz"] or tn.overlap_key(t2) in flores_keys["tr"]:
            reason = "contains_flores_sentence"
        elif not args.keep_misaligned and misaligned(u2, t2):
            reason = misaligned(u2, t2)
        elif tn.is_religious(u2, t2):
            if args.drop_religious:
                reason = "religious_words"
            else:
                religious_kept += 1
        if reason:
            removed[reason] += 1
            removed_rows.append((i, reason, u, t))
            continue
        seen.add((u2, t2))
        kept.append((u2, t2))

    write_lines(out / "train.uz", [u for u, _ in kept])
    write_lines(out / "train.tr", [t for _, t in kept])
    with open(out / "removed_pairs.tsv", "w", encoding="utf-8") as f:
        f.write("line\treason\tuz\ttr\n")
        for i, reason, u, t in removed_rows:
            f.write(f"{i}\t{reason}\t{u.replace(chr(9), ' ')}\t{t.replace(chr(9), ' ')}\n")

    dev_uz, dev_tr = [], []
    if (til / "dev/uz-tr.uz").exists():
        for u, t in zip(read_lines(til / "dev/uz-tr.uz"), read_lines(til / "dev/uz-tr.tr")):
            u2, t2, _ = clean_pair(u, t, styles) if not args.no_clean else (u, t, None)
            if u2.strip() and t2.strip():
                dev_uz.append(u2)
                dev_tr.append(t2)
        write_lines(out / "til_dev.uz", dev_uz)
        write_lines(out / "til_dev.tr", dev_tr)
    write_lines(out / "flores_dev.uz", [r["uzn_Latn"] for r in flores["dev"]])
    write_lines(out / "flores_dev.tr", [r["tur_Latn"] for r in flores["dev"]])

    spm, spm_args = train_spm(out, args.vocab_size)

    log = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "input_pairs": len(uz_raw), "kept_pairs": len(kept), "removed": dict(removed),
        "removed_total": sum(removed.values()), "text_changes": dict(changes),
        "religious_pairs_kept": religious_kept, "options": vars(args),
        "flores_apostrophe_style": styles, "til_dev_pairs": len(dev_uz), "flores_dev_sentences": len(flores["dev"]),
        "sentencepiece": {k: v for k, v in spm_args.items() if k != "input"},
        "sha256": {name: sha256(out / name) for name in ("train.uz", "train.tr", "spm.model")},
        "python": platform.python_version(), "sentencepiece_version": spm.__version__,
        "seconds": round(time.time() - t0, 1),
    }
    with open(out / "prepare_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: log[k] for k in ("input_pairs", "kept_pairs", "removed", "text_changes",
                                          "religious_pairs_kept")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
