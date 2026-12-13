# Elif Su Dayı

- Student ID: 2309011032
- GitHub: [elifsudayi](https://github.com/elifsudayi)

My parts of Project 4 (Uzbek ↔ Turkish machine translation): the two NLLB-200 baselines, P1 (English pivot) and
D1 (direct), in both directions, and the shared scoring: BLEU and chrF for every system, the language check, the
significance tests, the results tables, the error analysis and the contrast tests for my two systems.

## 1. Baseline code (`systems/`)

- `systems/nllb_translate.py`: one script for P1 and D1. Both use `facebook/nllb-200-distilled-600M`, the same
  generation settings and the same code path, so the route (uz→en→tr or uz→tr) is the only difference. P1 saves its
  English step next to the translation.
- Settings are chosen on FLORES-200 dev only. The script refuses to overwrite an existing devtest or contrast output,
  so each system runs on devtest once. It also writes a run record (model, beams, dtype, GPU, library versions):
  devtest records go to `results/meta/`, contrast records to `contrast/outputs/` (`P1.json`, `D1.json`).
- `--split contrast` translates the 40 contrast test sentences.

## 2. Runs

Google Colab, 9–12 December 2026, Tesla T4, float32, transformers 5.27.0, beams 4.

| Run | Time |
|---|---:|
| D1 uz-tr | 142 s |
| D1 tr-uz | 174 s |
| P1 uz-tr | 270 s |
| P1 tr-uz | 289 s |

Beam size 4 is the project's required setting rather than chosen from FLORES-200 dev tuning (on dev uz→tr,
beams 1, 4 and 5 were checked by mean chrF of P1 and D1, where beam 5 scored slightly higher at 48.50 vs. 48.44;
see `results/dev_tuning.md`). The same value is used for tr→uz and for the contrast tests.

## 3. Outputs

- FLORES-200 devtest: `outputs/P1_uz-tr.txt`, `outputs/P1_tr-uz.txt`, `outputs/D1_uz-tr.txt`,
  `outputs/D1_tr-uz.txt`, and the English steps `outputs/P1_uz-tr.en.txt`, `outputs/P1_tr-uz.en.txt`.
- Contrast tests: `contrast/outputs/P1.txt`, `contrast/outputs/P1.en.txt`, `contrast/outputs/D1.txt`.
- Run records: `results/meta/*_devtest_b4.json`, `contrast/outputs/D1.json`, `contrast/outputs/P1.json`.

## 4. Scoring and analysis (`evaluation/`, `results/`)

- `evaluation/score.py`: sacreBLEU BLEU and chrF for every `outputs/<system>_<direction>.txt`; signatures in
  `results/signatures.txt`. The output is scored raw and normalized with `data/normalize.py` (ASCII apostrophes,
  whitespace); the normalized score is the main one, the raw one is kept in `results/scores.csv`. The reference is
  never changed. Normalization matters most for the LLM outputs (L1-P: 445 of 1,012 tr→uz lines changed).
- `evaluation/lang_check.py`: OpenLID check of every output (target language, copy of the source, empty line);
  flagged lines are in `results/lang_check_lines.tsv`.
- `evaluation/significance.py`: paired bootstrap tests (1,000 resamples, seed 12345) for pivot vs direct in each
  model family and for the pairs the judge compares, `results/significance.md`.
- `evaluation/error_sample.py`: picks 36 devtest sentences (largest P1/D1 chrF gaps, lowest chrF, language-check
  flags), I labeled the errors by hand, and it counts the labels (`results/error_analysis.tsv`,
  `results/error_analysis_summary.md`).
- Tests: `tests/test_evaluation.py`, `tests/test_error_sample.py`.

## 5. Results

FLORES-200 devtest, beams 4, run once per system (sacreBLEU 2.6.0; all systems are in `results/scores.md`):

| System | uz → tr BLEU | uz → tr chrF | tr → uz BLEU | tr → uz chrF | contrast (of 20) | siz/sen (of 5) |
|---|---:|---:|---:|---:|---:|---:|
| P1 (pivot) | 14.90 | 48.32 | 11.14 | 48.67 | 10 | 0 |
| D1 (direct) | 13.97 | 47.85 | 11.55 | 48.46 | 15 | 3 |

- uz → tr: the pivot is slightly ahead of the direct route (BLEU +0.93, p = 0.006; chrF +0.47, p = 0.047, borderline
  after many tests). tr → uz: no significant difference (BLEU p = 0.069, chrF p = 0.150). So the direct route is not
  better in BLEU or chrF, and the answer depends on the direction.
- The contrast tests show what BLEU does not: the pivot loses the siz/sen distinction (0 of 5, also L1-P: 0 of 5)
  because English "you" has one form; D1 gets 3 of 5.
- In the error analysis (selected sentences, not a frequency estimate), P1 often drops the second sentence of
  two-sentence inputs, sometimes in the en → tr step although the English step still has it; D1's typical errors are
  wrong word choice and proper nouns (see `results/error_analysis_summary.md`).
- Language check: P1 and D1 have no copies of the source and no empty lines; the few lines flagged by OpenLID (uz → tr:
  D1 2, P1 1) are mostly names and short sentences.

## 6. Problems on the way

- tr→uz: the models sometimes write the Uzbek apostrophe letters with a different character than FLORES
  (13 lines in D1, 23 in P1), so scoring normalizes the output the same way for every system.

## 7. Open points

- M2M-D, M2M-P and P2 score almost zero (BLEU below 1 in uz → tr, many lines flagged as another language, contrast
  0 of 20 and 1 of 20): for M2M-D and M2M-P, the cause is that M2M100-418M does not understand Uzbek; for P2,
  `opus-mt-trk-en` in the first step produces unrelated English for Uzbek inputs.
- FLORES-200 is the benchmark NLLB was developed on, and the LLM translator may have seen its text; both could favor
  these systems. The significance tests only cover the choice of test sentences, not the randomness of training.
- Slides for P1 and D1: made and handed to Ata for the final deck.
