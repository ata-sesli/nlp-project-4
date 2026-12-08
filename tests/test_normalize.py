from data.normalize import (
    UZ_OKINA as OK,
    UZ_TUTUQ as TQ,
    clean_whitespace,
    fix_turkish_apostrophes,
    fix_uzbek_apostrophes,
    match_key,
    normalize_turkish,
    normalize_uzbek,
    uzbek_to_latin,
)


def test_clean_whitespace():
    assert clean_whitespace("  a b\t\tc​ d\n") == "a b c d"
    assert clean_whitespace("é") == "é"  # NFC


def test_uzbek_to_latin_letters():
    assert uzbek_to_latin("Ҳеч бир жон Аллоҳнинг изнисиз ўлмас.") == f"Hech bir jon Allohning iznisiz o{OK}lmas."
    assert uzbek_to_latin("қизғалдоқ") == f"qizg{OK}aldoq"
    assert uzbek_to_latin("маъно") == f"ma{TQ}no"
    assert uzbek_to_latin("Latin text stays") == "Latin text stays"


def test_uzbek_to_latin_e_and_ts():
    assert uzbek_to_latin("ер") == "yer"          # word start
    assert uzbek_to_latin("оила ерга") == "oila yerga"
    assert uzbek_to_latin("поезд") == "poyezd"    # after a vowel
    assert uzbek_to_latin("келди") == "keldi"     # after a consonant
    assert uzbek_to_latin("цирк") == "sirk"       # word start
    assert uzbek_to_latin("милиция") == "militsiya"  # after a vowel


def test_uzbek_to_latin_case():
    assert uzbek_to_latin("Шаҳар") == "Shahar"
    assert uzbek_to_latin("ШАҲАР") == "SHAHAR"
    assert uzbek_to_latin("Ўзбекистон") == f"O{OK}zbekiston"
    assert uzbek_to_latin("Ёшлар") == "Yoshlar"


def test_fix_uzbek_apostrophes():
    for variant in ["'", "‘", "’", "`", "ʼ", "´"]:
        assert fix_uzbek_apostrophes(f"o{variant}zbek g{variant}alaba") == f"o{OK}zbek g{OK}alaba"
        assert fix_uzbek_apostrophes(f"ma{variant}no") == f"ma{TQ}no"
    assert fix_uzbek_apostrophes(f"O'ZBEKISTON") == f"O{OK}ZBEKISTON"
    # okina is not turned into tutuq by the second pass
    assert fix_uzbek_apostrophes(f"bo{OK}lsa") == f"bo{OK}lsa"
    # quotes at word edges stay
    assert fix_uzbek_apostrophes("'salom' dedi") == "'salom' dedi"


def test_fix_turkish_apostrophes():
    assert fix_turkish_apostrophes("Ankara’da ve İstanbul`a") == "Ankara'da ve İstanbul'a"
    assert fix_turkish_apostrophes("‘alıntı’") == "‘alıntı’"


def test_normalize_sides():
    assert normalize_uzbek(" Ўзбекистон  буюк ") == f"O{OK}zbekiston buyuk"
    assert normalize_turkish("Türkiye’de  ") == "Türkiye'de"


def test_match_key_equates_spellings():
    assert match_key("O'zbekiston, buyuk!") == match_key("Oʻzbekiston buyuk") == match_key("Ўзбекистон буюк")
    assert match_key("İSTANBUL") == match_key("istanbul") == match_key("Istanbul")
    assert match_key("o'zbek") == "ozbek"
    assert match_key("Ankara'da") == match_key("Ankara’da")
