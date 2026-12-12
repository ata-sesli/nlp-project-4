# Enes Özbek

- Student ID: 2309011083
- GitHub: [Enes-Ozbek](https://github.com/Enes-Ozbek)

My parts of Project 4 (Uzbek ↔ Turkish machine translation): my own model, an LSTM encoder-decoder with Bahdanau
attention trained from scratch; the three-round LLM judge with its trust tests; the human check of the judge
with Cohen's kappa (my votes, and the voting setup for the second voter); and, after Serhat left the team,
Qwen 3.8 27B as an LLM translator (direct and through English).

## 1. LSTM + Bahdanau attention: code (`d3/`)

- `d3/model.py`: 2-layer bidirectional LSTM encoder, Bahdanau (additive) attention, 2-layer LSTM decoder, beam search.
  One model for both directions: the source starts with a target tag, `<2tr>` or `<2uz>`.
- `d3/prepare_data.py`: uses the team's `data/clean/train.tsv` exactly as it is (the same pairs the fine-tuned NLLB models use) and
  trains a 16,000-piece SentencePiece tokenizer shared by both languages; checks that no FLORES-200 sentence is in it.
- `d3/train.py`: teacher forcing, label smoothing 0.1, Adam, a time limit with `--resume` (Kaggle stops at 12 hours);
  the checkpoint with the best FLORES-200 dev chrF is kept. `d3/translate.py`: chooses the length penalty on dev,
  then translates devtest once (beam 4, no sampling, like the NLLB baselines).
- `d3/translate_file.py`: translates any file with the published model and the same settings as the devtest run
  (used for the contrast test).
- `notebooks/kaggle_d3.ipynb` runs it all on Kaggle; `d3/MODEL_CARD.md` is the Hugging Face card. Settings and
  why: `d3/README.md`.

## 2. LSTM training run and results

Kaggle, Tesla T4, 10 December 2026: 42.06M parameters, 108,808 pairs used in both directions, 15 epochs in
76 minutes. Logs: `d3/results/`.

| Direction | dev chrF | dev BLEU | devtest chrF | devtest BLEU |
|---|---:|---:|---:|---:|
| uz → tr | 35.0 | 6.0 | 35.07 | 5.55 |
| tr → uz | 36.3 | 5.6 | 36.45 | 5.47 |

- The LSTM is far behind the pretrained NLLB-200 600M systems (direct, through English and fine-tuned: chrF 47.9–50.3).
  The LLM judge prefers the fine-tuned NLLB over the LSTM in 193 and 194 of 200 pairs, and the LSTM keeps only 2 of
  the 20 contrast pairs: it often gets the basic meaning
  wrong ("Bu ovqat mazali" → "Bu yemek yiyor"). This is what a 42M-parameter model trained from scratch on 109K
  pairs can do next to a 600M model pretrained on 200 languages.
- The best epoch was the last one (15, our upper limit), so more epochs would probably still help a little.
- Problems on the way: my first run trained on TIL and FLORES+ (the plan before the team moved to OPUS and
  FLORES-200; TIL could no longer be downloaded). It reached only 27.5 / 28.9 dev chrF, so the team's OPUS data
  was clearly better for the LSTM. The repository already had a `data` package, so my batching module became
  `d3/batches.py`.
- Output files (`D3` is the model's short id in the team's file names): `outputs/D3_uz-tr.txt`, `outputs/D3_tr-uz.txt`, `contrast/outputs/D3.txt`; every setting, file hash and
  library version in `d3/results/D3_run_record.json`. Model on Hugging Face:
  [Waxech/d3-lstm-bahdanau-uz-tr](https://huggingface.co/Waxech/d3-lstm-bahdanau-uz-tr) (weights, tokenizer, code
  to load it, model card).

## 3. Qwen 3.8 27B as translator (`systems/llm_translate.py`)

Taken over from Serhat on 11 December. Qwen 3.8 27B (`qwen-3.8-27b`) through the Cerebras API (free trial),
temperature 0, reasoning off, the same prompt for every call. One run translates directly, the other goes through
English with the same model and prompt, so only the route differs (output files `outputs/L1-D_*` and `outputs/L1-P_*`;
the English step is saved in `outputs/L1-P_*.en.txt`, not scored). The script caches every answer (a stopped run continues), retries rate limits and server errors, asks an
empty answer again once, and stops instead of writing a file with gaps. Run records: `results/meta/L1-*_devtest.json`.

| System | uz → tr BLEU / chrF | tr → uz BLEU / chrF |
|---|---|---|
| Qwen 3.8 27B, direct | 18.31 / 52.87 | 13.73 / 51.98 |
| Qwen 3.8 27B, through English | **18.38 / 53.34** | **14.05 / 52.52** |

- Qwen is the best system by BLEU and chrF in both directions. Direct and through English differ by less than
  0.6 chrF, as with NLLB, so the model matters much more than the route on FLORES-200.
- The contrast test shows what the scores miss: Qwen direct keeps the formal/informal "you" (siz/sen) in 4 of 5
  pairs, Qwen through English in **0 of 5** ("Sizning ismingiz nima?" and "Sening isming nima?" both become "Adınız nedir?"), because
  English has only "you". Total: direct 18/20, through English 14/20.
- 6,072 API calls, 0 empty answers, 0 retries. The 1,012 FLORES-200 devtest sentences were sent to Cerebras's API.
- In tr → uz, Qwen writes the Uzbek apostrophe letters with curly quotes (o‘); the team's scorer normalizes them
  (raw scores 12.96 / 51.13 and 12.79 / 51.22).

## 4. LLM judge (`judge/`)

- Round 1: source + translations A and B, system names hidden; round 2: a new request with A and B swapped (a
  verdict counts only if both orders agree); round 3: the FLORES-200 reference shown, every conflict flagged for
  human review.
- Before any output was seen, the 200 judge items and the 100 human items were frozen with a fixed seed
  (`judge/frozen/items.json`, first frozen on 10 Dec at 02:43 UTC; the fine-tuned NLLB outputs arrived at 09:13 UTC).
- The judge first lists the facts of each source sentence (people and roles, numbers, negation, time) without
  seeing any translation; the verdicts must name the facts a translation loses.
- Trust tests on FLORES-200 dev: identical translations, a changed number, a removed negation, a cut ending, a
  corrupted reference and a hidden role.
- The A/B key of each comparison was sealed (its SHA-256 committed) until all judgments and human votes were in,
  then opened by the scoring script; the hashes match.
- Judges: Gemma 4 31B (`gemma-4-31b-it`, main judge, all comparisons) and Gemini 3.5 Flash-Lite (second judge, the
  human items of NLLB direct vs NLLB through English), both on a free Google AI Studio key. Akif ran `gpt-oss-120b` on the same items with this
  code for the council; the final run merges all three.
- Results (Gemma, 200 items per direction; full tables in `judge/README.md`):

| Comparison | uz → tr wins | tr → uz wins |
|---|---|---|
| NLLB direct vs NLLB through English | 76 vs 79 (no difference) | **98 vs 68 for direct**, 95% CI of the net preference [0.03, 0.27] |
| NLLB vs fine-tuned NLLB | **93 vs 56 for fine-tuned** | **108 vs 52 for fine-tuned** |
| Fine-tuned NLLB vs our LSTM | **193 vs 1 for fine-tuned NLLB** | **194 vs 2 for fine-tuned NLLB** |

  Direct vs pivot depends on the direction: no difference into Turkish, direct better into Uzbek.
- Trust tests: Gemma 0.97 correct (uz → tr) and 0.89 (tr → uz); a changed number, a removed negation and a wrong
  reference are caught almost every time. Hidden-role probes fail (0.20), because they expect "review" while our
  rubric says "equally bad = tie".
- Problems on the way: each Gemma answer took about 100 seconds, so 3 requests at a time ran only ~2 calls a
  minute; I raised it to 8 at a time. Flash-Lite's 500 requests a day forced its run into two days. Kaggle mounts
  only one version of a notebook as input, so the notebook merges earlier runs from several inputs (the bigger
  log wins). In the final run the scoring crashed because Flash-Lite sometimes writes fact ids as objects
  (`{"id": "f1"}`) instead of strings; fixed in `unseal_and_score.py` with a test, and Gemma's results did not
  change.

## 5. Human check and Cohen's kappa

- I built the review sheets and a voting page: every voter gets the same 100 Uzbek → Turkish items (NLLB direct vs NLLB through English) in
  their own random order, with A and B swapped on about half, the Turkish reference and the English original
  shown, and no judge verdicts.
- Voters: me (100 items) and Akif (99; his vote on one item was removed because he used a translator there). In the
  result files his votes are under the sheet slot `Serhat`, named before Serhat left. Nobody on the team reads
  Uzbek, and we are not bilingual readers. For Turkish → Uzbek, Abdurakhmon, a volunteer introduced to us as a
  native Uzbek speaker, voted 99 items on the same page after the final run; I checked the votes against the
  reference and the judges (they agree clearly above chance) and added them to the agreement files.
- Humans: I voted direct 28, through English 42, tie 30; Akif direct 37, through English 43, tie 18. Both of us lean slightly to the pivot into
  Turkish, while the judges see no difference. Into Uzbek, Abdurakhmon voted direct 42, through English 33, tie 10, review 14:
  the direct route, the same way as all three judges.
- Kappa (4 labels): Enes vs Akif **0.342** [0.204, 0.480] ("fair"), humans vs each judge 0.24–0.34, judge vs judge
  0.34–0.38 (uz → tr); Abdurakhmon vs each judge 0.08–0.19 (tr → uz; 0.25–0.34 on items both decided). Most human disagreements are about ties: when both of us picked a winner, we picked the same system
  48 times out of 60. The judges agree strongly when both decide (kappa 0.70–0.92) but disagree on when to say
  "review".

## 6. Tests

- `tests/test_d3.py` (5 tests) and `tests/test_d3_translate_file.py` (1): model shapes and beam search; a tiny run of
  prepare, train with stop and resume, and translate; the team data used as it is.
- `tests/test_judge.py` (11 tests) and `tests/test_probes.py` (1): the whole judge pipeline with a mock judge, name
  hiding and swapping, kappa and bootstrap, human votes, the second judge, fact ids written as objects.
- `tests/test_llm_translate.py` (6 tests): the Qwen translator with a fake API: answer cleaning, the devtest run and its record, the
  pivot and resuming from the cache, the contrast option, and refusing a partial devtest run.
