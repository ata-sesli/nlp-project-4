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


# --- model card (finetune/push_to_hub.py) ---

from finetune import push_to_hub as H  # noqa: E402

SUMMARY = {
    "direction": "uz-tr",
    "settings": {"lr": 5e-5, "epochs": 3, "batch_size": 32, "grad_accum": 1, "effective_batch": 32,
                 "max_len": 192, "warmup_steps": 500, "weight_decay": 0.01, "label_smoothing": 0.1,
                 "eval_steps": 500, "patience": 4, "seed": 42, "bf16": True},
    "data": {"excluded_corpora": [], "train_pairs": 108808, "train_examples": 108700, "train_dropped": 108},
    "steps_per_epoch": 3398, "steps_done": 4000, "stopped_early": True,
    "best": {"step": 2000, "chrf": 53.1, "chrf_uz-tr": 53.1},
    "chrf_signature": "nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0",
    "hardware": "NVIDIA A100-SXM4-40GB", "train_minutes": 41.0,
}
LOG = [{"step": "0", "chrf_uz-tr": "50.2"}, {"step": "2000", "chrf_uz-tr": "53.1"}]


def test_parse_devtest():
    assert H.parse_devtest(["uz-tr:21.4:52.3", "tr-uz:15:50"]) == {
        "uz-tr": {"bleu": 21.4, "chrf": 52.3}, "tr-uz": {"bleu": 15.0, "chrf": 50.0}}
    with pytest.raises(ValueError):
        H.parse_devtest(["uz-tr:21.4"])


def test_model_card_sections_and_numbers():
    card = H.render_card("akifkulll/test", SUMMARY, LOG)
    assert card.startswith("---\nlanguage:\n- uz\n- tr\nlicense: cc-by-nc-4.0\n")
    for heading in ("## Usage", "## Training data", "## Training", "## Results", "## Limitations"):
        assert heading in card
    assert "| uz-tr | 50.2 | 53.1 |" in card  # step 0 vs kept checkpoint
    assert "| uz-tr | to be added | to be added |" in card  # devtest not run yet
    assert "Tanzil (Quran translations) is 56% of the training pairs" in card
    assert "benchmark NLLB-200 was developed on" in card
    assert 'src_lang="uzn_Latn"' in card and 'convert_tokens_to_ids("tur_Latn")' in card
    assert "hf_" not in card  # no token in the card


def test_model_card_devtest_both_directions_and_exclusion():
    summary = {**SUMMARY, "direction": "both",
               "data": {**SUMMARY["data"], "excluded_corpora": ["Tanzil"]},
               "best": {"step": 3000, "chrf": 52.0, "chrf_uz-tr": 53.0, "chrf_tr-uz": 51.0}}
    log = [{"step": "0", "chrf_uz-tr": "50.0", "chrf_tr-uz": "48.0"}]
    card = H.render_card("akifkulll/m", summary, log, {"uz-tr": {"bleu": 20.0, "chrf": 52.5}}, "sig")
    assert "both directions" in card
    assert "| tr-uz | 48.0 | 51.0 |" in card
    assert "| uz-tr | 20.0 | 52.5 |" in card and "| tr-uz | to be added | to be added |" in card
    assert "| Tanzil |" not in card and "Left out for this model: Tanzil." in card
    assert "BLEU signature: `sig`" in card


def test_record_path_sits_next_to_the_output():
    assert F.record_path(Path("outputs/D2_uz-tr.txt")) == Path("outputs/D2_uz-tr.json")
    assert F.record_path(Path("contrast/outputs/M.txt")) == Path("contrast/outputs/M.json")


def test_run_record_has_decoding_seed_and_date(tmp_path: Path):
    date = F.utc_now()
    assert date.endswith("+00:00") and date[:4].isdigit()
    record = F.run_record(
        model="akifkulll/nllb-600m-uz-tr-opus", direction="tr-uz",
        input_path=F.ROOT / "data" / "flores" / "devtest.tur_Latn", output_path=tmp_path / "D2_tr-uz.txt",
        lines=1012, num_beams=4, max_new_tokens=256, batch_size=32, bf16=False, seed=42,
        date=date, seconds=61.234, hardware="NVIDIA A100-SXM4-40GB", versions={"torch": "2.14.1"},
    )
    assert record["src_lang"] == "tur_Latn" and record["tgt_lang"] == "uzn_Latn"
    assert record["input"] == "data/flores/devtest.tur_Latn"  # relative to the repository root
    assert record["decoding"] == {
        "method": "beam search", "num_beams": 4, "do_sample": False, "max_new_tokens": 256,
        "forced_bos_token": "uzn_Latn", "batch_size": 32, "bf16": False,
    }
    assert record["seed"] == 42 and record["date"] == date and record["seconds"] == 61.2
    path = F.record_path(tmp_path / "D2_tr-uz.txt")
    F.write_record(path, record)
    import json
    assert json.loads(path.read_text(encoding="utf-8")) == record
