# Contrast tests

FLORES-200 scores say how good a translation is overall, not whether a system keeps small grammatical
differences. These tests check four of them, five sentence pairs each. The two sentences of a pair differ in one
thing only, and a good translation must keep that difference in Turkish:

| Phenomenon | Example pair (Uzbek) | Expected Turkish |
|---|---|---|
| negation | *Men bugun maktabga bordim.* / *…bormadim.* | *Bugün okula gittim.* / *…gitmedim.* |
| tense | *U uyga ketdi.* / *U uyga ketyapti.* | *O eve gitti.* / *O eve gidiyor.* |
| person | *Men ishga kech qoldim.* / *U ishga kech qoldi.* | *İşe geç kaldım.* / *İşe geç kaldı.* |
| siz/sen | *Sen qayerdan kelding?* / *Siz qayerdan keldingiz?* | *Nereden geldin?* / *Nereden geldiniz?* |

*siz/sen* is the one the English pivot should lose: both become *you*, so the Turkish can only keep the
difference by chance. FLORES-200 devtest cannot test it: its Uzbek uses *siz* in 27 sentences and *sen* in none. Negation, tense and person
survive in English, so they show whether a system is reliable on basic grammar at all.

## Files

- `tests.tsv`: the 20 pairs. Columns `id, phenomenon, src_a, src_b, expected_a, expected_b, check_a, check_b`.
  `check_a` / `check_b` are regular expressions for the part of the Turkish that must differ (for example
  `gittim` / `gitmedim`).
- `source.uzn_Latn`: the 40 Uzbek sentences to translate, made from `tests.tsv` by
  `python contrast/contrast.py source`. Line 2*i*−1 is sentence a of pair *i*, line 2*i* is sentence b.
- `outputs/<system>.txt`: one file per system (same system names as in `outputs/`, e.g. `P1.txt`, `D2.txt`).
- `results.md`: the scores, written by `python contrast/contrast.py score`.

## For system owners

Translate `contrast/source.uzn_Latn` with your system exactly as you translate FLORES-200 devtest (same model,
same settings), and save `contrast/outputs/<system>.txt`: 40 lines, line *i* the translation of line *i*, UTF-8.
Pivot systems may also save their English step as `<system>.en.txt`; it is not scored.

## Scoring

A system passes a pair when its translation of sentence a matches `check_a` and not `check_b`, and its
translation of sentence b matches `check_b` and not `check_a`. So a system that gives both sentences the same
translation always fails. `results.md` lists the passed pairs per system and phenomenon, and every failed pair
with the system's two translations.

The checks accept the usual alternatives (*okur / okuyor / okuyacak*, *izledik / gördük / seyrettik*), but a
correct translation with an unexpected word can still fail. Read the failed pairs in `results.md` before
reporting a number; if a failure is a correct translation, widen the check in `tests.tsv` and score again.
`tests/test_contrast.py` checks that every expected translation passes its own checks and that a translation
without the difference fails.
