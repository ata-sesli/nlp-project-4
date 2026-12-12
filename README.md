# Uzbek → Turkish Machine Translation (COE025 Project 4)

Machine translation between two related, low-resource-pair Turkic languages,
Uzbek (Latin script) and Turkish. We compare the **pivot** route
(Uzbek → English → Turkish, the required baseline) with the **direct** route
(Uzbek → Turkish), on the same FLORES-200 devtest sentences and with the same
scoring: BLEU and chrF, an LLM judge, and human calibration with Cohen's kappa.

## Data

Training data: the uz–tr corpora of [OPUS](https://opus.nlpl.eu). The TIL
corpus named in our plan can no longer be downloaded (its storage bucket's
billing account is closed), and TIL is mostly built from these same OPUS
corpora. The mined NLLB/CCMatrix pairs are not used: almost all of them are
not translations of each other. Sources, versions, licenses and the reasons
are in [data/README.md](data/README.md).

Test data: FLORES-200 `devtest` (1,012 sentences) for every system,
FLORES-200 `dev` (997 sentences) for choosing settings. `data/get_raw.py`
downloads the original FLORES-200 release, which needs no account; it is the
version most published results (NLLB included) are reported on. We use it
instead of its maintained successor FLORES+, which is gated on Hugging Face.
It is not in this repository, to keep test sentences off crawlable sites.

| | TED2020 | QED | Tatoeba | wikimedia | Tanzil | tldr-pages | GNOME | KDE4 | total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| raw pairs | 6,136 | 3,231 | 349 | 50,989 | 97,460 | 676 | 52,222 | 33,807 | 244,870 |
| **train** | 5,209 | 1,241 | 330 | 26,706 | 60,739 | 317 | 3,365 | 10,901 | 108,808 |
| **dev** | 295 | 77 | 0 | 1,628 | 0 | 0 | 0 | 0 | 2,000 |

No training pair matches a FLORES-200 or X-WMT test sentence (exactly or by
8-gram overlap); none of the raw OPUS lines equals a FLORES-200 sentence
either. More than half of the training pairs are Tanzil (Quran translations), so the training
data is skewed toward religious text.

`data/clean.py` writes these numbers into
[data/clean/stats.md](data/clean/stats.md), with the counts per corpus and
rule and three examples of every removal rule. The steps, in order:

1. **Fixes** (text changed, pair kept): whitespace and invisible characters;
   Uzbek Cyrillic transliterated to Latin (all of Tanzil is Cyrillic,
   FLORES-200 is Latin); every apostrophe inside a word written as ASCII `'`
   (Uzbek oʻ/gʻ and the tutuq belgisi, the Turkish suffix apostrophe), because
   FLORES-200 writes them that way (`o'zbek`, `ma'no`, `Ankara'da`); keyboard
   accelerator marks in GNOME and KDE4.
2. **Per-pair rules** (pair removed): interface artifacts in GNOME and KDE4
   (placeholders like `%s`, markup, e-mail addresses, translator credits,
   English context strings glued to the text), Wikipedia citation lines, a
   side without letters, untranslated copies, segments over 1,000 characters.
3. **Duplicates**: a pair whose two sides match an earlier pair after
   normalization (case, punctuation, apostrophes, script) is removed.
4. **Length ratio**: the Uzbek/Turkish character ratio outside the Tukey
   far-out fences of all pairs.
5. **Wrong language**: [OpenLID](https://huggingface.co/laurievb/OpenLID)
   says a side of four or more words is another language.
6. **Misaligned**: the [LaBSE](https://huggingface.co/sentence-transformers/LaBSE)
   similarity of the two sides is below 0.5. We chose 0.5 by reading sampled
   pairs in score bins: in TED2020 most pairs between 0.5 and 0.6 are
   translations and most below 0.5 are shifted subtitle fragments; in Tanzil,
   pairs below 0.5 are mostly commentary paired with a different verse. This
   step removes 34,991 pairs, 27,902 of them from Tanzil.
7. **Test leakage**: a side equal to a FLORES-200 dev/devtest sentence (Uzbek,
   Turkish or English) or an X-WMT uz–tr test sentence, or containing at
   least half of its word 8-grams. Every match is in
   [data/clean/leakage.tsv](data/clean/leakage.tsv).
8. **Dev split**: 2,000 pairs (seed 42) from TED2020, QED and wikimedia,
   the sources closest to FLORES-200 (Wikipedia-style sentences). Train pairs
   sharing a side with a dev pair are removed.

`data/clean/{train,dev}.tsv` have the columns `id, corpus, uz, tr, labse`.
`id` is `<corpus>:<line>` in the raw OPUS file, `labse` the similarity score.
The files have a header row and no quoting; read them with

```python
import csv
with open("data/clean/train.tsv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
```

or `pandas.read_csv(path, sep="\t", quoting=3, keep_default_na=False)`.

## Repository layout

| Path | Contents |
|------|----------|
| `LICENSE` | Apache-2.0, covers the code only |
| `requirements.txt` | Pinned Python packages for the data pipeline, the fine-tuning, D3, the judge and the tests |
| `pytest.ini` | pytest configuration (repo root on the import path, tests in `tests/`) |
| `data/README.md` | Data sources, versions, licenses, citations, and why TIL and the mined pairs are not used |
| `data/get_raw.py` | Downloads every raw input (OPUS, X-WMT, FLORES-200, OpenLID) into `data/raw/`, pinned by version and SHA-256; writes the FLORES-200 files we use to `data/flores/` |
| `data/normalize.py` | Uzbek Cyrillic → Latin, apostrophe letters, whitespace; the comparison key for duplicates and leakage |
| `data/clean.py` | The cleaning steps above; writes `data/clean/` |
| `data/clean/train.tsv`, `dev.tsv` | Clean training and dev pairs |
| `data/clean/removed.tsv` | Every removed pair: `id, corpus, reason, detail` |
| `data/clean/leakage.tsv` | Training pairs that matched a test sentence |
| `data/clean/stats.md` | Counts per corpus and rule, limits, examples |
| `data/raw/` | Downloads (not in git) |
| `data/flores/` | FLORES-200 dev/devtest for `uzn_Latn`, `tur_Latn`, `eng_Latn`, one sentence per line (not in git) |
| `outputs/` | System outputs, one file per system and direction; the format is in [outputs/README.md](outputs/README.md) |
<<<<<<< HEAD
| `systems/` | Translation scripts: `nllb_translate.py` (D1, P1), `m2m_translate.py` (M2M-D, M2M-P), `opus_translate.py` (P2), `llm_translate.py` (L1-D, L1-P: Qwen 3.8 27B through the Cerebras API, temperature 0; the FLORES-200 devtest sentences were sent to Cerebras); the pivot systems save their English step next to the output |
| `tests/` | pytest tests for the normalization, cleaning, contrast tests, fine-tuning helpers, D3 and the judge (fake data: no download, no API key, no GPU) |
=======
| `systems/` | P1 and D1: one script for the NLLB-200 baselines (English pivot and direct), used for dev, devtest and the contrast tests; each run writes a record (model, beams, GPU, versions) to `results/meta/` |
| `evaluation/` | Scoring and checks for every system output: BLEU and chrF (`score.py`), language check (`lang_check.py`), paired bootstrap tests (`significance.py`), error-analysis sampling and label counts (`error_sample.py`) |
| `results/` | Score tables and sacreBLEU signatures, language check, dev settings (`dev_tuning.md`), significance tests, the error-analysis table and its summary, and the run records in `results/meta/` |
| `tests/` | pytest tests for the normalization, cleaning, scoring, error sampling, contrast tests, fine-tuning helpers, D3 and the judge (fake data: no download, no API key, no GPU) |
>>>>>>> 0fed7f3 (feat(eval): add P1 evaluation outputs, significance analysis, and docs)
| `finetune/` | Fine-tuning NLLB-200 for systems D2 and M: training, translation, Hugging Face upload, Colab notebook, training logs; see [finetune/README.md](finetune/README.md) |
| `d3/` | D3: LSTM encoder-decoder with Bahdanau attention, trained from scratch on `data/clean/train.tsv`, one model for both directions; code, model card and run logs in `d3/results/` (see [d3/README.md](d3/README.md)) |
| `judge/` | The 3-round LLM judge, trust tests, sealed A/B keys, human review sheets and Cohen's kappa; frozen items and results (see [judge/README.md](judge/README.md)) |
| `notebooks/` | Kaggle notebooks: `kaggle_d3.ipynb` (GPU) and `kaggle_judge.ipynb` (no GPU) |
| `contrast/` | Contrast tests: 20 Uzbek sentence pairs (negation, tense, person, siz/sen), the scorer and its results; see [contrast/README.md](contrast/README.md) |
| `docs/motivation.md` | Who needs Uzbek–Turkish translation, how little parallel data exists, what the English pivot loses |
| `contributions/` | One file per team member: what they did, in which files, with which results |

## Reproducing

No account is needed. LaBSE scoring takes about 20 minutes on
an Apple M1 (MPS) and is cached in `.cache/labse_scores.tsv`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python data/get_raw.py
python data/clean.py
pytest

# Baselines (GPU, e.g. Colab T4): P1 and D1, both directions
python systems/nllb_translate.py --system P1 --direction uz-tr --split devtest --num-beams 4
python systems/nllb_translate.py --system D1 --direction uz-tr --split devtest --num-beams 4
# Scores, language check, significance tests (after all outputs are in outputs/)
python evaluation/score.py && python evaluation/lang_check.py && python evaluation/significance.py
```