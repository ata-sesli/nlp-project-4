from pathlib import Path

import pytest

from finetune import common as F

HEADER = "id\tcorpus\tuz\ttr\tlabse\n"


def write_tsv(path: Path, rows: list[str]) -> Path:
    path.write_text(HEADER + "".join(r + "\n" for r in rows), encoding="utf-8")
    return path


def test_read_pairs_keeps_quotes_and_filters_corpora(tmp_path: Path):
    path = write_tsv(tmp_path / "t.tsv", [
        'TED2020:1\tTED2020\tU "Salom" dedi.\t"Merhaba" dedi.\t0.9',
        "Tanzil:7\tTanzil\tAlloh\tAllah\t0.8",
        "wikimedia:3\twikimedia\tO'zbekiston\tÖzbekistan'da\t0.7",
    ])
    rows = F.read_pairs(path)
    assert [r["corpus"] for r in rows] == ["TED2020", "Tanzil", "wikimedia"]
    # QUOTE_NONE: quote characters are text, not field delimiters
    assert (rows[0]["uz"], rows[0]["tr"]) == ('U "Salom" dedi.', '"Merhaba" dedi.')
    assert rows[2]["uz"] == "O'zbekiston"
    no_tanzil = F.read_pairs(path, exclude_corpora=["Tanzil"])
    assert [r["id"] for r in no_tanzil] == ["TED2020:1", "wikimedia:3"]


def test_read_pairs_real_files_have_expected_columns():
    rows = F.read_pairs(F.DEV_TSV)
    assert len(rows) == 2000
    assert {"id", "corpus", "uz", "tr", "labse"} <= set(rows[0])


ROWS = [{"uz": "Men keldim.", "tr": "Geldim."}, {"uz": "U ketdi.", "tr": "O gitti."}]


def test_build_examples_one_direction():
    uz_tr = F.build_examples(ROWS, "uz-tr")
    assert uz_tr == [
        F.Example("Men keldim.", "Geldim.", "uzn_Latn", "tur_Latn"),
        F.Example("U ketdi.", "O gitti.", "uzn_Latn", "tur_Latn"),
    ]
    tr_uz = F.build_examples(ROWS, "tr-uz")
    assert tr_uz[0] == F.Example("Geldim.", "Men keldim.", "tur_Latn", "uzn_Latn")


def test_build_examples_both_uses_every_pair_twice_with_its_own_codes():
    both = F.build_examples(ROWS, "both")
    assert len(both) == 2 * len(ROWS)
    for ex in both:
        # the language codes follow the text: Uzbek text is always tagged uzn_Latn
        uz_side = ex.src if ex.src_lang == "uzn_Latn" else ex.tgt
        assert uz_side in {"Men keldim.", "U ketdi."}
        assert {ex.src_lang, ex.tgt_lang} == {"uzn_Latn", "tur_Latn"}
    groups = F.group_by_langs(both)
    assert list(groups) == [("uzn_Latn", "tur_Latn"), ("tur_Latn", "uzn_Latn")]
    assert [e.src for e in groups[("tur_Latn", "uzn_Latn")]] == ["Geldim.", "O gitti."]
    assert [e.tgt for e in groups[("tur_Latn", "uzn_Latn")]] == ["Men keldim.", "U ketdi."]


def test_directions():
    assert F.pair_directions("both") == [("uz", "tr"), ("tr", "uz")]
    assert F.eval_directions("both") == ["uz-tr", "tr-uz"]
    assert F.eval_directions("tr-uz") == ["tr-uz"]
    with pytest.raises(ValueError):
        F.pair_directions("uz-en")


def test_within_max_len_drops_if_either_side_is_long():
    assert F.within_max_len([10, 200, 10, 192], [10, 10, 193, 192], 192) == [True, False, False, True]
    with pytest.raises(ValueError):
        F.within_max_len([1], [1, 2], 5)


def test_steps_per_epoch():
    assert F.steps_per_epoch(108_808, 32, 1) == 3_401
    assert F.steps_per_epoch(2 * 108_808, 32, 1) == 6_801
    assert F.steps_per_epoch(108_808, 16, 2) == 3_401
    assert F.steps_per_epoch(64, 32, 1) == 2


def test_flores_file():
    d = Path("data/flores")
    assert F.flores_file("dev", "uz", d) == d / "dev.uzn_Latn"
    assert F.flores_file("devtest", "tur_Latn", d) == d / "devtest.tur_Latn"


def test_read_lines(tmp_path: Path):
    p = tmp_path / "a.txt"
    p.write_bytes("bir\n\nüç dört\n".encode("utf-8"))
    assert F.read_lines(p) == ["bir", "", "üç dört"]
    p.write_bytes(b"a\r\nb")
    assert F.read_lines(p) == ["a", "b"]
    p.write_bytes(b"")
    assert F.read_lines(p) == []


def test_write_lines_one_line_per_source(tmp_path: Path):
    out = tmp_path / "sub" / "D2_uz-tr.txt"
    F.write_lines(out, ["Merhaba\ndünya", "", "Tamam bitti "], expected=3)
    assert out.read_text(encoding="utf-8") == "Merhaba dünya\n\nTamam bitti\n"
    assert F.read_lines(out) == ["Merhaba dünya", "", "Tamam bitti"]
    with pytest.raises(ValueError):
        F.write_lines(out, ["a", "b"], expected=3)


def test_translate_in_length_order_restores_order_and_skips_empty():
    seen_batches = []

    def fake(batch):
        seen_batches.append(batch)
        return [s.upper() + "\n" for s in batch]

    lines = ["bb", "", "a", "cccc", "ddd"]
    out = F.translate_in_length_order(lines, fake, batch_size=2)
    assert out == ["BB", "", "A", "CCCC", "DDD"]
    assert seen_batches == [["cccc", "ddd"], ["bb", "a"]]  # longest first, no empty line sent

    with pytest.raises(ValueError):
        F.translate_in_length_order(["a", "b"], lambda b: b[:1], batch_size=2)


def test_best_tracker_and_early_stopping():
    t = F.BestTracker(patience=2)
    assert t.update(50.0, 0) is True
    assert t.update(52.0, 500) is True
    assert t.update(52.0, 1000) is False  # a tie keeps the earlier checkpoint
    assert not t.should_stop
    assert t.update(51.0, 1500) is False
    assert t.should_stop
    assert (t.best, t.best_step) == (52.0, 500)
    off = F.BestTracker(patience=0)
    for step in range(10):
        off.update(1.0, step)
    assert not off.should_stop


def test_log_csv(tmp_path: Path):
    log = tmp_path / "logs" / "D2_uz-tr.csv"
    F.start_log(log)
    F.append_log(log, {"step": 0, "chrf_uz-tr": 50.1, "chrf": 50.1, "best": True})
    F.append_log(log, {"step": 500, "dev_loss": 2.5, "chrf_uz-tr": 51.0, "chrf": 51.0, "best": True})
    lines = log.read_text(encoding="utf-8").splitlines()
    assert lines[0] == ",".join(F.LOG_FIELDS)
    assert len(lines) == 3
    assert lines[1].startswith("0,,,,50.1,,50.1,True,")
    with pytest.raises(ValueError):
        F.append_log(log, {"bleu": 1})
    F.start_log(log)  # a new run starts a fresh log
    assert len(log.read_text(encoding="utf-8").splitlines()) == 1


def test_default_run_name():
    assert F.default_run_name("uz-tr") == "D2_uz-tr"
    assert F.default_run_name("both") == "M_both"
    assert F.default_run_name("uz-tr", "no-tanzil") == "D2_uz-tr_no-tanzil"
