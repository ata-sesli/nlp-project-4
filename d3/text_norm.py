"""Text clean-up for TIL so that training text looks like the FLORES test text.

TIL is pre-tokenized ("fikr bildirdi :"), has HTML codes split by spaces ("&amp; quot ;"), joins some
sentences with "~ ~ ~", and writes apostrophes in several ways. FLORES is normal running text.
Nothing here removes a pair; prepare_data.py decides that and counts every removal.
"""
from __future__ import annotations

import html
import re
from collections import Counter

ENTITY = re.compile(r"&\s*(?:amp\s*;\s*)*(quot|apos|amp|lt|gt|nbsp|#\d+|#x[0-9a-fA-F]+)\s*;", re.I)
APOS = "ʻʼ'‘’`"
TILDES = re.compile(r"(?:\s*~){2,}\s*")
RELIGIOUS_TR = re.compile(r"\b(Yehova|Kutsal Kitap|Gözcü Kulesi|İsa|Mesih|Havari|Matta|Markos|Luka|Yuhanna|Mezmur|"
                          r"Tanrı|Allah|Rabbin\w*|Rabbim\w*|ayet(ler)?\w*|cehennem\w*|cennet\w*|kâfir\w*|"
                          r"peygamber\w*|vaftiz\w*|İncil\w*|günah\w*)\b", re.I)
RELIGIOUS_UZ = re.compile(r"\b(Yahova\w*|Muqaddas Kitob\w*|Iso\w*|Masih\w*|Havoriy\w*|Matto|Yuhanno|Zabur|Xudo\w*|"
                          r"Alloh\w*|Robbi\w*|Rabbi\w*|oyat(lar)?\w*|jahannam\w*|jannat\w*|kofir\w*|"
                          r"payg[ʻ'‘’`ʼ]ambar\w*|Injil\w*|gunoh\w*)\b", re.I)


def fix_entities(s: str) -> str:
    """'&amp; quot ;' -> '"', '&amp; apos ;' -> "'", '&amp; amp ;' -> '&' ..."""
    return ENTITY.sub(lambda m: html.unescape(f"&{m.group(1)};"), s)


def has_tildes(s: str) -> bool:
    return bool(TILDES.search(s))


def remove_tildes(s: str) -> str:
    return TILDES.sub(" ", s).strip()


def detokenize(s: str) -> str:
    """Undo the tokenizer spaces: 'bildirdi :' -> 'bildirdi:', '« Koinot' -> '«Koinot', "jo ' natadi" -> "jo'natadi"."""
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(rf"(\w) ([{APOS}]) (?=\w)", r"\1\2", s)            # apostrophe inside a word
    s = re.sub(r" ([,.;:!?%)\]}»”])", r"\1", s)                    # no space before closing marks
    s = re.sub(r"([(\[{«“„]) ", r"\1", s)                           # no space after opening marks
    if s.count('"') % 2 == 0 and ' " ' in f" {s} ":                 # straight quotes: open, close, open ...
        parts, out, opening = s.split('"'), [], True
        for i, part in enumerate(parts):
            if i > 0:
                if opening:
                    out[-1] = out[-1].rstrip()
                    out.append(' "' if out[-1] else '"')
                    part = part.lstrip()
                else:
                    out[-1] = out[-1].rstrip()
                    out.append('"')
                opening = not opening
            out.append(part)
        s = "".join(out).strip()
    return re.sub(r"\s+", " ", s).strip()


def apostrophe_style(texts: list[str], uzbek: bool) -> dict:
    """Which apostrophe characters FLORES uses inside words.
    Uzbek: one for o‘/g‘ and one for the tutuq belgisi (e.g. ma’no); Turkish: one for all (İstanbul’da)."""
    og, other = Counter(), Counter()
    for t in texts:
        for m in re.finditer(rf"(\w)([{APOS}])(?=\w)", t):
            (og if uzbek and m.group(1) in "oOgG" else other)[m.group(2)] += 1
        if uzbek:                                                   # word-final o‘/g‘ (bog‘, tog‘)
            for m in re.finditer(rf"(?<=\w)[oOgG]([{APOS}])(?!\w)", t):
                og[m.group(1)] += 1
    style = {"og": og.most_common(1)[0][0] if og else None, "other": other.most_common(1)[0][0] if other else None}
    style["counts"] = {"after_o_g": dict(og), "other": dict(other)}
    return style


def normalize_apostrophes(s: str, style: dict | None, uzbek: bool) -> str:
    if not style:
        return s
    if uzbek and style.get("og"):
        s = re.sub(rf"([oOgG])[{APOS}](?=\w)", lambda m: m.group(1) + style["og"], s)
        s = re.sub(rf"(?<=\w)([oOgG])[{APOS}](?!\w)", lambda m: m.group(1) + style["og"], s)
    other = style.get("other")
    if other:
        if uzbek:
            s = re.sub(rf"(?<=\w)(?<![oOgG])[{APOS}](?=\w)", other, s)
        else:
            s = re.sub(rf"(?<=\w)[{APOS}](?=\w)", other, s)
    return s


def is_religious(uz: str, tr: str) -> bool:
    return bool(RELIGIOUS_UZ.search(uz) or RELIGIOUS_TR.search(tr))


def overlap_key(s: str) -> str:
    """Loose form for finding FLORES sentences inside TIL: lower case, letters and digits only."""
    return re.sub(r"[\W_]+", "", s.lower())
