from pathlib import Path

import pytest

from data import clean as C
from data.normalize import UZ_OKINA as OK


def P(uz, tr, corpus="TED2020", i=1):
    return C.Pair(f"{corpus}:{i}", corpus, uz, tr)


def test_load_pairs(tmp_path: Path):
    (tmp_path / "A.uz").write_text("bir\nikki\n", encoding="utf-8")
    (tmp_path / "A.tr").write_text("bir\niki\n", encoding="utf-8")
    pairs = C.load_pairs(tmp_path, corpora=("A",))
    assert pairs == [C.Pair("A:1", "A", "bir", "bir"), C.Pair("A:2", "A", "ikki", "iki")]


def test_load_pairs_rejects_misaligned(tmp_path: Path):
    (tmp_path / "A.uz").write_text("a\nb\n", encoding="utf-8")
    (tmp_path / "A.tr").write_text("a\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        C.load_pairs(tmp_path, corpora=("A",))


def test_fix_pair():
    fixed, names = C.fix_pair(P(" Ўзбекистон  ", "Türkiye’de"))
    assert (fixed.uz, fixed.tr) == (f"O{OK}zbekiston", "Türkiye'de")
    assert names == ["whitespace", "cyrillic_to_latin", "tr_apostrophe"]  # translit already writes the okina
    assert C.fix_pair(P("o‘zbek", "x"))[1] == ["uz_apostrophe"]
    assert C.fix_pair(P("o'zbek", "x"))[1] == []  # already the FLORES-200 spelling
    fixed, names = C.fix_pair(P("_Faylni ochish", "& Dosya aç", corpus="KDE4"))
    assert (fixed.uz, fixed.tr) == ("Faylni ochish", "Dosya aç")
    assert names == ["ui_accelerator"]
    # accelerator marks are only touched in UI corpora
    assert C.fix_pair(P("a_b & c", "x"))[0].uz == "a_b & c"


@pytest.mark.parametrize("uz,tr", [
    ("%s faylni ochish", "%s dosyasını aç"),
    ("Hujjat {0}", "Belge {0}"),
    ("<b>Qalin</b>", "<b>Kalın</b>"),
    ("Nurali <mavnur@gmail.com>", "Serdar"),
    ("Nurali AbdurahmonovEMAIL OF TRANSLATORS", "Görkem ÇetinEMAIL OF TRANSLATORS"),
    (f"Nishoncha ko{OK}rinishidaName", "Dolphin GörünümüName"),
])
def test_ui_artifact_removes(uz, tr):
    assert C.ui_artifact(P(uz, tr, corpus="GNOME")).reason == "ui_artifact"
    assert C.ui_artifact(P(uz, tr, corpus="TED2020")) is None  # only UI corpora


def test_ui_artifact_keeps_plain_strings():
    assert C.ui_artifact(P("Rasmni yaqinlashtirish", "Resmi yakınlaştır", corpus="GNOME")) is None


def test_wiki_reference():
    assert C.wiki_reference(P("Qaraldi: 6 mayıs 2020.", "Erişim tarihi: 6 Mayıs 2020.", "wikimedia")).reason \
        == "wiki_reference"
    assert C.wiki_reference(P("2-sentabr 2020-yilda asl nusxadan arxivlandi.",
                              "2 Eylül 2020 tarihinde kaynağından arşivlendi.", "wikimedia")).reason == "wiki_reference"
    assert C.wiki_reference(P("Oʻzbekiston milliy ensiklopediyasi.",
                              "2014-02-22 tarihinde kaynağından arşivlendi.", "wikimedia")).reason == "wiki_reference"
    assert C.wiki_reference(P("Ishlab chiqarish 1981-yilda boshlangan.", "1981 yılında başlandı.", "wikimedia")) is None


def test_no_letters_copy_too_long():
    assert C.no_letters(P("123", "123")).reason == "no_letters"
    assert C.no_letters(P("", "a")).reason == "no_letters"
    assert C.copy(P("Bir ailede baba 34 yasindadir.", "Bir ailede baba 34 yaşındadır.")).reason == "copy"
    assert C.copy(P("Kliplar", "Klipler")) is None
    assert C.too_long(P("a" * (C.MAX_CHARS + 1), "b")).reason == "too_long"
    assert C.too_long(P("a" * C.MAX_CHARS, "b")) is None


def test_length_ratio_rule():
    pairs = [P("a" * n, "b" * n) for n in range(10, 60)] + [P("a" * 200, "b" * 10)]
    rule, limits = C.length_ratio_rule(pairs)
    assert rule(pairs[-1]).reason == "length_ratio"
    assert rule(pairs[0]) is None
    assert limits["low"] <= 1 <= limits["high"]


def test_wrong_language_rule():
    labels = {"uz ok one two": ("uzn_Latn", 1.0), "tr ok one two": ("tur_Latn", 1.0),
              "tr crh one two": ("crh_Latn", 0.9), "really turkish here": ("tur_Latn", 0.99),
              "unsure text four words": ("eng_Latn", 0.3)}
    rule = C.wrong_language_rule(lambda t: labels[t])
    assert rule(P("uz ok one two", "tr ok one two")) is None
    assert rule(P("uz ok one two", "tr crh one two")) is None          # crh accepted for Turkish
    assert rule(P("really turkish here", "tr ok one two")) is None      # under 4 words: not checked
    assert rule(P("unsure text four words", "tr ok one two")) is None   # probability under 0.5
    labels["uz side is turkish"] = ("tur_Latn", 0.99)
    assert rule(P("uz side is turkish", "tr ok one two")).detail == "uz looks like tur_Latn (0.99)"


def test_find_duplicates_keeps_first():
    pairs = [P("O'zbek tili", "Özbek dili", i=1), P("Oʻzbek tili!", "özbek dili", "QED", i=2), P("x", "y", i=3)]
    assert C.find_duplicates(pairs) == {"QED:2": C.Removal("duplicate_pair", "same pair as TED2020:1")}


def test_leakage_exact_and_near():
    test = "Dr. Ehud Ur, professor of medicine at Dalhousie University in Halifax, Nova Scotia, said this"
    tests = [C.TestSentence("flores_devtest", "1", "eng_Latn", test),
             C.TestSentence("xwmt_test", "7", "uz", "Bu juda qisqa.")]
    index = C.LeakageIndex(tests)
    pairs = [
        P("bu juda qisqa", "Bu çok kısa.", i=1),                                   # exact, uz side
        P("Boshqa gap.", "Önce " + test.replace(",", "") + " ve sonra", i=2),     # contains the test sentence
        P("Boshqa gap.", "Ehud Ur, professor of medicine", i=3),                  # under 8 words of overlap
    ]
    removed, rows = C.find_leakage(pairs, index)
    assert removed["TED2020:1"].reason == "test_overlap"
    assert removed["TED2020:2"].reason == "test_near_overlap"
    assert "TED2020:3" not in removed
    assert [r[:4] for r in rows] == [["TED2020:1", "uz", "xwmt_test", "7"], ["TED2020:2", "tr", "flores_devtest", "1"]]


def test_split_dev_removes_shared_sides():
    pairs = [P(f"uz {i}", f"tr {i}", i=i) for i in range(1, 51)]
    pairs.append(P("uz 1", "tr other", "Tanzil", i=99))  # shares its uz side with TED2020:1
    train, dev, removed = C.split_dev(pairs, size=50, corpora=("TED2020",))
    assert len(dev) == 50 and train == [] and removed["Tanzil:99"].reason == "dev_overlap"
    train, dev, removed = C.split_dev(pairs, size=5, corpora=("TED2020",), seed=1)
    assert len(dev) == 5 and len(train) + len(dev) + len(removed) == len(pairs)
    assert not {p.id for p in train} & {p.id for p in dev}


def test_write_tsv_rejects_tabs(tmp_path: Path):
    with pytest.raises(ValueError):
        C.write_tsv(tmp_path / "x.tsv", [["a", "b\tc"]])


def test_misaligned(monkeypatch):
    monkeypatch.setattr(C, "LABSE_MIN", 0.5)
    assert C.misaligned(C.Pair("a:1", "a", "x", "y", labse=0.49)).reason == "misaligned"
    assert C.misaligned(C.Pair("a:1", "a", "x", "y", labse=0.5)) is None


def test_clean_end_to_end(monkeypatch):
    monkeypatch.setattr(C, "LABSE_MIN", 0.5)
    monkeypatch.setattr(C, "DEV_SIZE", 1)
    pairs = [
        P("Salom dunyo bugun yaxshi", "Merhaba dünya bugün güzel", i=1),
        P("Salom dunyo bugun yaxshi!", "Merhaba dünya bugün güzel.", "QED", i=2),     # duplicate of 1
        P("Ikkinchi gap shu yerda", "Burada ikinci cümle var", i=3),
        P("Uchinchi gap shu yerda", "Tamamen alakasız bir cümle", "Tanzil", i=4),   # low LaBSE score
        P("Bu juda qisqa", "Bu çok kısa", "Tanzil", i=5),                             # in the test set
        P("123", "123", "Tanzil", i=6),
    ]
    scores = {"Tanzil:4": 0.1}
    tests = [C.TestSentence("xwmt_test", "1", "uz", "Bu juda qisqa.")]
    result = C.clean(pairs, lambda t: ("uzn_Latn", 1.0) if "gap" in t or "Salom" in t else ("tur_Latn", 1.0),
                     lambda ps: [scores.get(p.id, 0.9) for p in ps], tests)
    reasons = {p.id: r.reason for p, r in result.removed}
    assert reasons == {"Tanzil:6": "no_letters", "QED:2": "duplicate_pair", "Tanzil:4": "misaligned",
                       "Tanzil:5": "test_overlap"}
    assert sorted(p.id for p in result.train + result.dev) == ["TED2020:1", "TED2020:3"]
    assert len(result.dev) == 1 and all(p.labse == 0.9 for p in result.train + result.dev)


def test_load_test_sentences(tmp_path: Path):
    flores, raw = tmp_path / "flores", tmp_path / "raw"
    flores.mkdir()
    (raw / "xwmt").mkdir(parents=True)
    for split in C.FLORES_SPLITS:
        for lang in C.FLORES_LANGS:
            (flores / f"{split}.{lang}").write_text(f"{split} {lang} one\n{split} {lang} two\n", encoding="utf-8")
    for lang in ("uz", "tr"):
        (raw / "xwmt" / f"uz-tr.{lang}").write_text(f"xwmt {lang}\n", encoding="utf-8")
    tests = C.load_test_sentences(raw, flores)
    assert C.TestSentence("flores_devtest", "2", "tur_Latn", "devtest tur_Latn two") in tests
    assert C.TestSentence("xwmt_test", "1", "uz", "xwmt uz") in tests
    assert len(tests) == len(C.FLORES_SPLITS) * len(C.FLORES_LANGS) * 2 + 2
