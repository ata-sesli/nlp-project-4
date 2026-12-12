"""systems/m2m_translate.py (M2M-D, M2M-P) and systems/opus_translate.py (P2) with a fake model:
no download, no GPU, no FLORES download."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "systems"))
import hf_mt  # noqa: E402
import m2m_translate  # noqa: E402
import opus_translate  # noqa: E402


class FakeTokenizer:
    """Keeps the texts as they are; language tokens are __xx__ ids 1000 + position in CODES."""

    CODES = ["uz", "tr", "en"]
    unk_token_id = 3

    def __init__(self, name):
        self.name, self.src_lang = name, None

    def __call__(self, batch, **kw):
        assert kw["truncation"] and kw["max_length"] == hf_mt.MAX_LEN
        return _Enc({"texts": list(batch), "src_lang": self.src_lang})

    def convert_tokens_to_ids(self, token):
        code = token.strip("_")
        return 1000 + self.CODES.index(code) if code in self.CODES else self.unk_token_id

    def batch_decode(self, out, skip_special_tokens):
        return out


class _Enc(dict):
    def to(self, device):
        return self


class FakeModel:
    """Writes "<model>|<target id or prefix>|<text>\n" so the tests can see what each step received."""

    def __init__(self, name):
        self.name = name

    def generate(self, texts, src_lang, num_beams, do_sample, max_new_tokens, forced_bos_token_id=None):
        assert (num_beams, do_sample, max_new_tokens) == (4, False, hf_mt.MAX_LEN)
        return [f"{self.name.split('/')[-1]}|{forced_bos_token_id}|{t}\n  extra" for t in texts]


@pytest.fixture
def repo(tmp_path, monkeypatch):
    flores = tmp_path / "data" / "flores"
    flores.mkdir(parents=True)
    for split in ("dev", "devtest"):
        for lang in ("uzn_Latn", "tur_Latn", "eng_Latn"):
            (flores / f"{split}.{lang}").write_text("".join(f"{lang} {i}\n" for i in range(5)), encoding="utf-8")
    (tmp_path / "contrast").mkdir()
    (tmp_path / "contrast" / "source.uzn_Latn").write_text("".join(f"pair {i}\n" for i in range(4)), encoding="utf-8")
    monkeypatch.setattr(hf_mt, "ROOT", tmp_path)
    monkeypatch.setattr(hf_mt, "load_model", lambda model_id, dtype, device: (FakeModel(model_id),
                                                                            FakeTokenizer(model_id)))
    monkeypatch.setattr(hf_mt, "revision", lambda model_id: "rev-" + model_id.split("/")[-1])
    monkeypatch.setattr(hf_mt, "device_and_warning", lambda: "cpu")
    return tmp_path


def lines(path):
    return hf_mt.read_lines(path)


def test_m2m_direct_devtest_writes_output_and_record(repo):
    m2m_translate.main(["--system", "M2M-D", "--direction", "uz-tr", "--split", "devtest"])
    out = lines(repo / "outputs" / "M2M-D_uz-tr.txt")
    assert len(out) == 5
    assert out[2] == "m2m100_418M|1001|uzn_Latn 2 extra"      # forced target __tr__, one line per sentence
    assert not (repo / "outputs" / "M2M-D_uz-tr.en.txt").exists()
    meta = json.loads((repo / "results" / "meta" / "M2M-D_uz-tr_devtest_b4.json").read_text(encoding="utf-8"))
    assert meta["model"] == "facebook/m2m100_418M" and meta["model_revision"] == "rev-m2m100_418M"
    assert (meta["num_beams"], meta["max_length"], meta["sentences"]) == (4, 256, 5)
    assert meta["date_utc"].endswith("Z")
    assert meta["seed"] is None and "deterministic" in meta["seed_note"]   # beam search, no sampling


def test_m2m_pivot_goes_through_english(repo):
    m2m_translate.main(["--system", "M2M-P", "--direction", "tr-uz", "--split", "devtest"])
    english = lines(repo / "outputs" / "M2M-P_tr-uz.en.txt")
    out = lines(repo / "outputs" / "M2M-P_tr-uz.txt")
    assert english[0] == "m2m100_418M|1002|tur_Latn 0 extra"   # step 1 forced __en__
    assert out[0] == "m2m100_418M|1000|" + english[0] + " extra"   # step 2 translates the English line into __uz__


def test_devtest_runs_once_and_limit_is_dev_only(repo):
    m2m_translate.main(["--system", "M2M-D", "--direction", "uz-tr", "--split", "devtest"])
    with pytest.raises(SystemExit, match="exists"):
        m2m_translate.main(["--system", "M2M-D", "--direction", "uz-tr", "--split", "devtest"])
    with pytest.raises(SystemExit, match="--limit"):
        opus_translate.main(["--direction", "uz-tr", "--split", "devtest", "--limit", "2"])


def test_unknown_m2m_language_code_fails():
    with pytest.raises(SystemExit, match="no language token"):
        m2m_translate.lang_id(FakeTokenizer("x"), "xx")


def test_p2_tr_uz_uses_two_models_and_the_uzbek_token(repo):
    opus_translate.main(["--direction", "tr-uz", "--split", "devtest"])
    english = lines(repo / "outputs" / "P2_tr-uz.en.txt")
    out = lines(repo / "outputs" / "P2_tr-uz.txt")
    assert english[1] == "opus-mt-tr-en|None|tur_Latn 1 extra"            # Marian: no forced token, no prefix
    assert out[1] == "opus-mt-en-trk|None|>>uzb_Latn<< " + english[1] + " extra"   # target token before every input
    meta = json.loads((repo / "results" / "meta" / "P2_tr-uz_devtest_b4.json").read_text(encoding="utf-8"))
    assert meta["model"] == ["Helsinki-NLP/opus-mt-tr-en", "Helsinki-NLP/opus-mt-en-trk"]
    assert meta["model_revision"] == ["rev-opus-mt-tr-en", "rev-opus-mt-en-trk"]
    assert meta["input_prefix"] == {"Helsinki-NLP/opus-mt-en-trk": ">>uzb_Latn<< "}


def test_p2_dev_pilot_goes_to_results_dev(repo):
    opus_translate.main(["--direction", "uz-tr", "--split", "dev", "--limit", "3"])
    out = lines(repo / "results" / "dev" / "P2_uz-tr_b4_first3.txt")
    assert out == [f"opus-mt-tc-big-en-tr|None|opus-mt-trk-en|None|uzn_Latn {i} extra extra" for i in range(3)]
    assert not (repo / "outputs").exists()


def test_contrast_goes_to_contrast_outputs(repo):
    m2m_translate.main(["--system", "M2M-P", "--direction", "uz-tr", "--split", "contrast"])
    out = lines(repo / "contrast" / "outputs" / "M2M-P.txt")
    assert len(out) == 4 and out[3].endswith("pair 3 extra extra")
    assert len(lines(repo / "contrast" / "outputs" / "M2M-P.en.txt")) == 4   # English step, not scored
    meta = json.loads((repo / "contrast" / "outputs" / "M2M-P.json").read_text(encoding="utf-8"))
    assert (meta["split"], meta["sentences"], meta["num_beams"]) == ("contrast", 4, 4)
    assert not (repo / "outputs").exists()
    with pytest.raises(SystemExit, match="exists"):
        m2m_translate.main(["--system", "M2M-P", "--direction", "uz-tr", "--split", "contrast"])


def test_contrast_is_uz_tr_only(repo):
    with pytest.raises(SystemExit, match="uz-tr"):
        opus_translate.main(["--direction", "tr-uz", "--split", "contrast"])
