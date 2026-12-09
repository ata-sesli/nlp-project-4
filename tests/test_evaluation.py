from evaluation.common import FILE_RE, normalize_output
from evaluation.lang_check import classify


def test_file_names():
    assert FILE_RE.match("P1_uz-tr.txt")["system"] == "P1"
    assert FILE_RE.match("L1_pivot_tr-uz.txt")["system"] == "L1_pivot"
    assert FILE_RE.match("P1_uz-tr.en.txt") is None  # English step is not scored


def test_uzbek_apostrophes_are_normalized():
    assert normalize_output("O‘zbekiston  ma’no", "uz") == "O'zbekiston ma'no"


def test_classify():
    kw = dict(tgt="tr", min_prob=0.5)
    assert classify("Merhaba dünya", "Salom dunyo", "tur_Latn", 0.99, **kw) == "ok"
    assert classify("Salom dunyo.", "Salom dunyo", "uzn_Latn", 0.99, **kw) == "copy"
    assert classify("Hello world", "Salom dunyo", "eng_Latn", 0.95, **kw) == "wrong_lang"
    assert classify("Hello", "Salom", "eng_Latn", 0.30, **kw) == "ok"  # not confident enough
    assert classify("  ", "Salom", "", 0.0, **kw) == "empty"
