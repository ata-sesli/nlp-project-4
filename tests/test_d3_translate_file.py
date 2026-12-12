"""d3/translate_file.py: the finished D3 model translates any file (e.g. the contrast test) like devtest."""

import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "d3"))

import prepare_data  # noqa: E402
import train  # noqa: E402
import translate  # noqa: E402
import translate_file  # noqa: E402
from tests.fake_data import make_flores  # noqa: E402
from tests.test_d3 import TINY, fake_team  # noqa: E402


def test_translate_file_with_exported_model(tmp_path):
    make_flores(tmp_path)
    flores, d3, run, out = tmp_path / "data/flores", tmp_path / "d3", tmp_path / "run", tmp_path / "outputs"
    fake_team(tmp_path / "data/clean")
    prepare_data.main(["--team-data", str(tmp_path / "data/clean"), "--flores-dir", str(flores), "--out", str(d3),
                       "--vocab-size", "100"])
    train.main(["--data", str(d3), "--out", str(run), "--epochs", "1", "--eval-sents", "5", *TINY])
    translate.main(["--ckpt", str(run / "best.pt"), "--spm", str(d3 / "spm.model"), "--flores-dir", str(flores),
                    "--out", str(out), "--limit", "4", "--tune-sents", "4", "--cpu"])
    export = run / "d3_model.pt"                      # what the upload step puts on Hugging Face
    alpha = torch.load(export, weights_only=False)["decoding"]["alpha"]

    src = tmp_path / "source.uzn_Latn"
    src.write_text("bola keldi\nbola kelmadi\n\nota ketdi\n", encoding="utf-8")
    dst = tmp_path / "contrast_out" / "D3.txt"
    assert translate_file.main(["--model", str(export), "--spm", str(d3 / "spm.model"), "--direction", "uz-tr",
                                "--input", str(src), "--output", str(dst)]) == 0
    assert len(dst.read_text(encoding="utf-8").split("\n")) == 5      # 4 lines + final newline
    rec = json.loads(dst.with_suffix(".json").read_text(encoding="utf-8"))
    assert rec["lines"] == 4 and rec["decoding"]["beam"] == 4 and rec["decoding"]["alpha"] == alpha
    assert rec["direction"] == "uz-tr" and rec["model_sha256"] and rec["hf_revision"] is None

    # same model and settings as d3/translate.py -> the same translation of a FLORES line
    first_uz = prepare_data.read_tsv(flores / "devtest.tsv")[0]["uzn_Latn"]
    src.write_text(first_uz + "\n", encoding="utf-8")
    one = tmp_path / "one.txt"
    translate_file.main(["--model", str(run / "best.pt"), "--spm", str(d3 / "spm.model"), "--direction", "uz-tr",
                         "--input", str(src), "--output", str(one), "--alpha", str(alpha)])
    assert one.read_text(encoding="utf-8").splitlines()[0] == (out / "D3_uz-tr.txt").read_text(
        encoding="utf-8").splitlines()[0]

    with pytest.raises(SystemExit):                   # no silent overwrite
        translate_file.main(["--model", str(export), "--spm", str(d3 / "spm.model"), "--direction", "uz-tr",
                             "--input", str(src), "--output", str(dst)])
