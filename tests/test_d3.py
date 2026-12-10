"""D3 tests on CPU with tiny fake data: text fixes, the model, and prepare -> train -> stop -> resume -> translate.

  python -m pytest -q tests/test_d3.py
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "d3"))
from tests.fake_data import TR_WORDS, UZ_WORDS, make_flores, sentence  # noqa: E402
import text_norm as tn  # noqa: E402
import prepare_data  # noqa: E402
import train  # noqa: E402
import translate  # noqa: E402
from batches import build_examples, load_spm, token_batches  # noqa: E402
from model import Seq2Seq  # noqa: E402

TINY = ["--emb", "16", "--enc-hidden", "16", "--dec-hidden", "32", "--layers", "1", "--attn", "16",
        "--max-tokens", "400", "--cpu"]


def test_text_fixes():
    assert tn.detokenize(tn.fix_entities("Ali &amp; quot ; salom &amp; quot ; dedi .")) == 'Ali "salom" dedi.'
    assert tn.fix_entities("Bu &amp;amp; u") == "Bu & u"
    assert tn.detokenize("U \" salom \" dedi , keyin ketdi .") == 'U "salom" dedi, keyin ketdi.'
    assert tn.detokenize("o ' g ' li") == "o'g'li"
    style = tn.apostrophe_style(["oʻzbek gʻalaba"], uzbek=True)
    assert tn.normalize_apostrophes("o'zbek g‘alaba", style, uzbek=True) == "oʻzbek gʻalaba"
    assert tn.is_religious("Yehova dedi", "Yehova dedi") and not tn.is_religious("kitob", "kitap")


def test_join_marker_is_fixed_not_dropped():
    uz, tr, changes = prepare_data.clean_pair("Men keldim. ~ ~ ~ Sen ketding.", "Ben geldim ve sen gittin.", {})
    assert "~" not in uz and changes["join_marker_removed"] == 1
    assert prepare_data.misaligned(uz, tr) is None
    assert prepare_data.misaligned("bir iki uch to'rt besh olti yetti", "bir") == "length_ratio_over_3"
    assert prepare_data.misaligned("bir iki", "bir") is None  # short lines are never called misaligned


def test_model_shapes_and_beam():
    torch.manual_seed(0)
    m = Seq2Seq(60, emb=16, enc_hidden=16, enc_layers=1, dec_hidden=32, dec_layers=1, attn_dim=16, dropout=0.0)
    src = torch.randint(4, 60, (3, 7))
    lens = torch.tensor([7, 5, 2])
    src[1, 5:], src[2, 2:] = 0, 0
    tgt_in = torch.randint(4, 60, (3, 6))
    assert m(src, lens, tgt_in).shape == (3, 6, 60)
    m.eval()
    with torch.no_grad():
        toks, hit = m.beam_search([5, 6, 7, 3], bos_id=2, eos_id=3, beam=3, max_len=8, alpha=0.6)
        greedy = m.greedy(src, lens, bos_id=2, eos_id=3, max_len=8)
    assert all(0 <= t < 60 for t in toks) and isinstance(hit, bool)
    assert len(greedy) == 3 and all(len(g) <= 8 for g in greedy)


def fake_til(root: Path, flores_devtest_uz: str) -> Path:
    rng = random.Random(3)
    uz, tr = [], []
    for _ in range(400):
        k = rng.randint(4, 10)
        seed = rng.random()
        uz.append(sentence(random.Random(seed), UZ_WORDS, k, None, None, False))
        tr.append(sentence(random.Random(seed), TR_WORDS, k, None, None, False))
    uz += [uz[0], "Salom", "Bir ikki uch to'rt besh olti yetti sakkiz", "Ota keldi. ~ ~ ~ Ona ketdi .",
           flores_devtest_uz, "Bola &amp; quot ; kitob &amp; quot ; oʻqidi ."]
    tr += [tr[0], "Salom", "Bir", "Baba geldi, anne gitti.", "Bir şey.", "Çocuk &amp; quot ; kitap &amp; quot ; okudu ."]
    til = root / "til"
    for split, (u, t) in {"train": (uz, tr), "dev": (uz[:20], tr[:20])}.items():
        (til / split).mkdir(parents=True, exist_ok=True)
        (til / split / "uz-tr.uz").write_text("\n".join(u) + "\n", encoding="utf-8")
        (til / split / "uz-tr.tr").write_text("\n".join(t) + "\n", encoding="utf-8")
    return til


def test_prepare_train_resume_translate(tmp_path):
    make_flores(tmp_path)
    flores = tmp_path / "data/flores"
    devtest_uz = prepare_data.read_tsv(flores / "devtest.tsv")[0]["uzn_Latn"]
    til = fake_til(tmp_path, devtest_uz)
    d3, run, out = tmp_path / "d3", tmp_path / "run", tmp_path / "outputs"

    prepare_data.main(["--til-dir", str(til), "--flores-dir", str(flores), "--out", str(d3), "--vocab-size", "120"])
    log = json.loads((d3 / "prepare_log.json").read_text(encoding="utf-8"))
    for reason in ("exact_duplicate_pair", "source_equals_target", "length_ratio_over_3", "contains_flores_sentence"):
        assert log["removed"].get(reason, 0) >= 1, reason
    assert log["text_changes"]["join_marker_removed"] >= 1 and log["text_changes"]["html_codes_fixed"] >= 1
    assert log["kept_pairs"] + log["removed_total"] == log["input_pairs"]

    train.main(["--data", str(d3), "--out", str(run), "--epochs", "1", "--max-steps", "3", "--eval-sents", "5", *TINY])
    first = torch.load(run / "last.pt", weights_only=False)
    assert first["state"]["step"] == 3 and first["state"]["batch_in_epoch"] == 3 and first["state"]["epoch"] == 0
    assert json.loads((run / "run_info.json").read_text())["target_tokens_per_epoch"] > 0

    train.main(["--data", str(d3), "--out", str(run), "--epochs", "1", "--eval-sents", "5", "--resume", *TINY])
    sp = load_spm(str(d3 / "spm.model"))
    uz = prepare_data.read_lines(d3 / "train.uz")
    tr = prepare_data.read_lines(d3 / "train.tr")
    n_batches = len(token_batches(build_examples(sp, uz, tr, 200)[0], 400, seed=1))
    final = torch.load(run / "last.pt", weights_only=False)
    assert final["state"]["step"] == n_batches  # the resumed run skipped the 3 batches done before the stop
    assert final["state"]["epoch"] == 1 and final["state"]["done"]
    assert len((run / "dev_scores.jsonl").read_text().splitlines()) == 1 and (run / "best.pt").exists()

    translate.main(["--ckpt", str(run / "best.pt"), "--spm", str(d3 / "spm.model"), "--flores-dir", str(flores),
                    "--out", str(out), "--limit", "6", "--tune-sents", "4", "--cpu"])
    for direction in ("uz-tr", "tr-uz"):
        assert len((out / f"D3_{direction}.txt").read_text(encoding="utf-8").splitlines()) == 6
    record = json.loads((out / "D3_run_record.json").read_text(encoding="utf-8"))
    assert record["decoding"]["beam"] == 4 and record["decoding"]["do_sample"] is False


def fake_team(clean: Path) -> list[tuple]:
    """Files shaped like the team's data/clean/train.tsv and dev.tsv (id, corpus, uz, tr, labse)."""
    rng = random.Random(4)
    clean.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(300):
        seed = rng.random()
        rows.append((f"TED2020:{i}", "TED2020" if i % 3 else "Tanzil",
                     sentence(random.Random(seed), UZ_WORDS, 6, None, None, False),
                     sentence(random.Random(seed), TR_WORDS, 6, None, None, False), "0.81"))
    rows.append(("Tanzil:999", "Tanzil", rows[0][2], rows[0][3], "0.9"))      # a repeated pair stays: used as it is
    for name, part in (("train.tsv", rows), ("dev.tsv", rows[:20])):
        (clean / name).write_text("id\tcorpus\tuz\ttr\tlabse\n" + "".join("\t".join(r) + "\n" for r in part),
                                  encoding="utf-8")
    return rows


def test_team_data_is_used_as_it_is(tmp_path):
    """--team-data: the team's clean OPUS files (data/clean/train.tsv, dev.tsv) go in unchanged."""
    make_flores(tmp_path)
    clean = tmp_path / "data/clean"
    rows = fake_team(clean)
    out = tmp_path / "d3"
    prepare_data.main(["--team-data", str(clean), "--flores-dir", str(tmp_path / "data/flores"), "--out", str(out),
                       "--vocab-size", "100", "--team-commit", "abc123"])
    log = json.loads((out / "prepare_log.json").read_text(encoding="utf-8"))
    assert log["kept_pairs"] == log["input_pairs"] == 301 and log["removed_total"] == 0
    assert log["team_commit"] == "abc123" and log["pairs_per_corpus"]["Tanzil"] >= 100
    assert prepare_data.read_lines(out / "train.uz")[0] == rows[0][2]
    assert len(prepare_data.read_lines(out / "team_dev.tr")) == 20 and (out / "spm.model").exists()
