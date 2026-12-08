"""Text normalization for the Uzbek-Turkish data.

Two kinds of functions:

- Spelling fixes that change the training text (`clean_whitespace`,
  `uzbek_to_latin`, `fix_uzbek_apostrophes`, `fix_turkish_apostrophes`). They
  bring every source to the spelling of the FLORES-200 test set.
- `match_key`, a lossy key used only to compare sentences (duplicates and test
  leakage). It is never written to the training files.
"""

import re
import unicodedata

# Uzbek Latin has two apostrophe letters: the okina in oʻ, gʻ (officially
# U+02BB) and the tutuq belgisi, the glottal stop in maʼno (officially U+02BC).
# Sources write them with many look-alike characters. FLORES-200 uzn_Latn, our
# test set, writes both as the ASCII apostrophe (o'zbek, ma'no: 4,521 times in
# dev + devtest, against 15 U+02BB and 2 U+02BC), so the training data does too.
UZ_OKINA = "'"
UZ_TUTUQ = "'"
# Turkish uses the ASCII apostrophe before suffixes of proper names (Ankara'da).
TR_APOSTROPHE = "'"

APOSTROPHES = "'‘’`´ʹʻʼʽ＇"
_APOS_CLASS = "[" + re.escape(APOSTROPHES) + "]"
_OKINA_RE = re.compile(r"(?<=[oOgG])" + _APOS_CLASS)
_TUTUQ_RE = re.compile(r"(?<=[^\W\d_oOgG])" + _APOS_CLASS + r"(?=[^\W\d_])")
_TR_APOS_RE = re.compile(r"(?<=\w)[’ʼʻ´`](?=\w)")

# Zero-width and other invisible format characters, and control characters.
_INVISIBLE_RE = re.compile(r"[­​-‏‪-‮⁠-⁤﻿\x00-\x08\x0b-\x1f\x7f]")
_SPACE_RE = re.compile(r"\s+")
CYRILLIC_RE = re.compile(r"[Ѐ-ӿ]")

_CYR_VOWELS = set("аеёиоуэюяўы")
# Uzbek Cyrillic -> Latin (official 1995 alphabet). е and ц depend on context
# and are handled in uzbek_to_latin. Russian-only letters (щ, ы) get their usual
# Uzbek Latin spelling.
_CYR_MAP = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "ё": "yo", "ж": "j",
    "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m", "н": "n",
    "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f",
    "х": "x", "ч": "ch", "ш": "sh", "щ": "sh", "ъ": UZ_TUTUQ, "ь": "",
    "ы": "i", "э": "e", "ю": "yu", "я": "ya", "ў": "o" + UZ_OKINA,
    "қ": "q", "ғ": "g" + UZ_OKINA, "ҳ": "h",
}


def clean_whitespace(text: str) -> str:
    """NFC, drop invisible characters, turn every whitespace run (NBSP, tabs) into one space, strip."""
    text = unicodedata.normalize("NFC", text)
    text = _INVISIBLE_RE.sub("", text)
    return _SPACE_RE.sub(" ", text).strip()


def _cyr_letter(text: str, i: int) -> str:
    ch = text[i]
    low = ch.lower()
    prev = text[i - 1].lower() if i > 0 else " "
    word_start = not prev.isalpha()
    if low == "е":
        out = "ye" if word_start or prev in _CYR_VOWELS or prev in "ъь" else "e"
    elif low == "ц":
        out = "ts" if not word_start and prev in _CYR_VOWELS else "s"
    elif low in _CYR_MAP:
        out = _CYR_MAP[low]
    else:
        return ch
    if ch == low or not out:
        return out
    # Upper case: a digraph is all caps inside an all-caps word (ШАҲАР -> SHAHAR),
    # otherwise only its first letter (Шаҳар -> Shahar).
    nxt = text[i + 1] if i + 1 < len(text) else ""
    if len(out) > 1 and out[1].isalpha() and (nxt.isupper() or (prev.isalpha() and text[i - 1].isupper())):
        return out.upper()
    return out[0].upper() + out[1:]


def uzbek_to_latin(text: str) -> str:
    """Transliterate Uzbek Cyrillic letters to Uzbek Latin; other characters are kept."""
    if not CYRILLIC_RE.search(text):
        return text
    return "".join(_cyr_letter(text, i) for i in range(len(text)))


def fix_uzbek_apostrophes(text: str) -> str:
    """Write oʻ, gʻ with UZ_OKINA and the tutuq belgisi inside a word with UZ_TUTUQ.

    An apostrophe after o/g is the okina (oʻ, gʻ). Any other apostrophe between
    two letters is the tutuq belgisi (maʼno). Apostrophes used as quotes
    (at a word edge, not after o/g) are left as they are.
    """
    text = _OKINA_RE.sub(UZ_OKINA, text)
    return _TUTUQ_RE.sub(UZ_TUTUQ, text)


def fix_turkish_apostrophes(text: str) -> str:
    """Write the suffix apostrophe inside a word as ASCII ' (Ankara’da -> Ankara'da)."""
    return _TR_APOS_RE.sub(TR_APOSTROPHE, text)


def normalize_uzbek(text: str) -> str:
    return fix_uzbek_apostrophes(uzbek_to_latin(clean_whitespace(text)))


def normalize_turkish(text: str) -> str:
    return fix_turkish_apostrophes(clean_whitespace(text))


_KEY_DROP_RE = re.compile(r"[^\w\s]|_", flags=re.UNICODE)


def match_key(text: str) -> str:
    """Comparison key: Latin script, case-folded, apostrophes and punctuation removed, spaces collapsed.

    Two sentences with the same key are treated as the same sentence when
    looking for duplicates and for test sentences in the training data.
    Turkish dotted/dotless i are folded together (İ, I, ı, i -> i).
    """
    text = uzbek_to_latin(clean_whitespace(text))
    text = text.replace("İ", "i").replace("I", "i").replace("ı", "i").casefold()
    text = "".join(ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch))
    text = "".join(ch for ch in text if ch not in APOSTROPHES)  # before punctuation, so o'zbek == oʻzbek
    text = _KEY_DROP_RE.sub(" ", text)
    return _SPACE_RE.sub(" ", text).strip()
