# Ata Sesli

- Student ID: 2309011010
- GitHub: [ata-sesli](https://github.com/ata-sesli)

My parts of Project 4 (Uzbek → Turkish machine translation): the repository setup and the data pipeline, from
downloading the parallel data and the test set to the clean train and dev files in `data/clean/`.

## 1. Repository setup

- Repository structure as in Project 3, Apache-2.0 `LICENSE` (code only; every dataset keeps its own license).
- `.gitignore` (Python caches, virtual environment, model weights, downloads, the FLORES-200 text), root
  `requirements.txt` with exact versions, `pytest.ini` (repo root on the import path, tests in `tests/`).
- `README.md`: project summary, the Data section (sources, counts, every cleaning step and why), the table that
  explains every root file and folder, and the commands to rebuild the data.
- `data/README.md`: every source with its version, link, size, domain, license and citation, and the reasons for
  the data choices below.
- `outputs/README.md`: the file format every system's translations must follow, so all systems are scored the
  same way.

## 2. Data sources (`data/get_raw.py`)

- The TIL corpus named in our plan can no longer be downloaded: its storage bucket returns 403 because its billing
  account is closed. TIL is mostly built from OPUS corpora, so I took the uz–tr corpora from OPUS directly: TED2020,
  QED, Tatoeba, wikimedia, Tanzil, tldr-pages, GNOME and KDE4 (244,870 raw pairs).
- The mined NLLB/CCMatrix pairs are left out: in the samples I read, almost none of them are translations of each
  other, and NLLB-200 was already trained on them.
- Test set: FLORES-200 `devtest` (1,012 sentences; `dev`, 997 sentences, for choosing settings), downloaded from
  the original release, which needs no account. FLORES+ is gated on Hugging Face, and FLORES-200 is the version
  most published results are reported on. The X-WMT uz–tr test set is used only in the leakage check.
- Every download is pinned to a version and checked against a SHA-256, so every team member gets the same files.

## 3. Cleaning (`data/normalize.py`, `data/clean.py`)

- Spelling fixes (pair kept): whitespace and invisible characters; Uzbek Cyrillic transliterated to Latin (all of
  Tanzil, 97,460 pairs, is Cyrillic); every apostrophe inside a word written as ASCII `'`, because FLORES-200 writes
  oʻ/gʻ that way (4,521 times, against 17 with the official Unicode letters); keyboard accelerator marks in GNOME
  and KDE4.
- Removal rules: interface artifacts (placeholders, markup, glued context strings), Wikipedia citation and archive
  lines, sides without letters, untranslated copies, over-long segments, duplicates (compared after normalizing
  case, punctuation, apostrophes and script), length-ratio outliers (Tukey fences), wrong language (OpenLID) and
  misaligned pairs (LaBSE similarity below 0.5).
- I chose the 0.5 LaBSE limit by reading sampled pairs in score bins for each large corpus: in TED2020 most pairs
  between 0.5 and 0.6 are translations and most below 0.5 are shifted subtitle fragments; in Tanzil, pairs below 0.5
  are mostly commentary paired with a different verse. This rule removes 34,991 pairs, 27,902 of them from Tanzil.
- Leakage check: every training side is compared with every FLORES-200 dev/devtest sentence (Uzbek, Turkish,
  English) and the X-WMT test set, exactly and by word 8-gram overlap. No training pair matches.
- Dev split: 2,000 pairs (seed 42) from TED2020, QED and wikimedia; train pairs that share a side with a dev pair
  are removed.
- Result: 108,808 train pairs and 2,000 dev pairs. Every removed pair and its reason is in
  `data/clean/removed.tsv`; counts per corpus and rule, the limits and examples are in `data/clean/stats.md`.
- Known limit: 60,739 of the train pairs are Tanzil (Quran translations), so the training data leans toward
  religious text.

## 4. Tests

- `tests/test_normalize.py`: transliteration (letters, е/ц context, upper case), apostrophe fixes, whitespace, the
  comparison key.
- `tests/test_clean.py`: loading, every removal rule, duplicates, leakage (exact and near), the dev split, the
  FLORES-200 loader, the output files and an end-to-end run.
- 29 tests in total, all passing.
