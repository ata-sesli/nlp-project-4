# Fine-tuning NLLB-200 600M on our OPUS data

Two systems of the project start from
[facebook/nllb-200-distilled-600M](https://huggingface.co/facebook/nllb-200-distilled-600M) and are fine-tuned on
`data/clean/train.tsv` (108,808 OPUS uz–tr pairs):

- **Fine-tuned NLLB, one model per direction**: one model for Uzbek → Turkish and one for Turkish → Uzbek.
- **Fine-tuned NLLB, both directions in one model**: every pair is used twice, once per direction, and the target
  language tag (`tur_Latn` / `uzn_Latn`) tells the model which way to translate.

File names use the team's short ids: `D2` for the per-direction models (`D2_uz-tr`, `D2_tr-uz`) and `M` for the
two-direction model (`M_both`, `outputs/M_*`).

Both are trained on an A100 with bf16. Settings are chosen on FLORES-200 **dev** only; FLORES-200 **devtest** is
translated once per system, after the settings are final.

## Files

| Path | Contents |
|------|----------|
| `common.py` | Helpers without torch: reading the TSVs, building uz→tr / tr→uz / both examples, the length filter, one-line outputs with a line-count check, the evaluation log |
| `train.py` | Training; checkpoint selection by FLORES-200 dev chrF; writes `logs/<run>.csv` and `logs/<run>.json` |
| `translate.py` | Translates a file line by line (beam 4) into the `outputs/` format, with a run record next to it |
| `push_to_hub.py` | Uploads a model with a generated model card; `--card-only` updates the card alone |
| `colab.ipynb` | The whole run on Colab: install, FLORES-200, smoke test, training, translation, upload |
| `logs/` | One CSV (every evaluation) and one JSON (settings, data counts, best checkpoint, hardware, versions) per run |
| `runs/` | Best checkpoint of each run (not in git; the weights are on Hugging Face) |

## Running

On Colab, open `finetune/colab.ipynb` with an A100 runtime and run the cells in order. From a shell, at the
repository root:

```bash
pip install -r requirements.txt
python -c "from data.get_raw import get_flores; get_flores()"   # FLORES-200 only, not the OPUS/LID downloads

python finetune/train.py --direction uz-tr --bf16                  # per-direction uz->tr -> finetune/runs/D2_uz-tr/best
python finetune/train.py --direction tr-uz --bf16                  # per-direction tr->uz
python finetune/train.py --direction both --eval_steps 1000 --bf16 # both directions in one model

python finetune/translate.py --model finetune/runs/D2_uz-tr/best --direction uz-tr \
    --input contrast/source.uzn_Latn --output contrast/outputs/D2.txt
# once the settings are final, FLORES-200 devtest (refused without --devtest):
python finetune/translate.py --devtest --model finetune/runs/D2_uz-tr/best --direction uz-tr \
    --input data/flores/devtest.uzn_Latn --output outputs/D2_uz-tr.txt

huggingface-cli login   # once; the scripts never contain a token
python finetune/push_to_hub.py --run_name D2_uz-tr --repo_id akifkulll/nllb-600m-uz-tr-opus --private
```

Every translation run writes a record next to its output (`outputs/D2_uz-tr.txt` -> `outputs/D2_uz-tr.json`):
model (Hugging Face id and revision), decoding settings (beam 4, max_new_tokens, forced target tag), seed, date (UTC),
hardware and library versions.
Training summaries (`finetune/logs/<run>.json`) carry the start and end time of the run.

`python finetune/train.py --help` lists every option. `--max_steps`, `--max_train_pairs` and `--flores_limit` are for
quick checks only.

## Settings

| Setting | Value | Why |
|---|---|---|
| optimizer | AdamW, lr 5e-5, linear decay after 500 warmup steps | a common, safe learning rate for fully fine-tuning a 600M model; warmup avoids large first updates |
| weight decay | 0.01 | |
| label smoothing | 0.1 | what NLLB-200 itself was trained with; makes the model less over-confident on 109k pairs |
| effective batch | 32 (the reported runs used 16 × 2 on a 40 GB A100; 32 × 1 also fits on 80 GB). The dev-loss pass uses batch 16 (`--loss_eval_batch_size`) because its full-vocabulary logits are large | |
| epochs | at most 3, with early stopping | |
| max_len | 192 tokens; longer pairs are **dropped**, not truncated | see below |
| evaluation | FLORES-200 dev chrF, greedy decoding, at step 0 and every 500 steps (1000 for the two-direction model) | step 0 is the model before fine-tuning, the baseline every later score is compared with |
| early stopping | after 4 evaluations without a better chrF | the best checkpoint is expected early (see below), so later epochs mostly cost time |
| checkpoint kept | only the best one (`runs/<run>/best`); if step 0 stays best it is the base model | |
| score of the two-direction model | mean chrF of the two directions | |
| precision, seed | bf16 mixed precision (A100), seed 42 | |
| final decoding | beam 4, max_new_tokens 256, target language forced as the first token | |

**max_len.** NLLB tokens per side in `data/clean/train.tsv` (with the language tag and `</s>`):

| | mean | p95 | p99 | p99.9 | max | > 128 | > 192 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Uzbek | 29.9 | 71 | 109 | 183 | 386 | 0.52% | 0.08% |
| Turkish | 26.4 | 62 | 102 | 192 | 382 | 0.45% | 0.10% |

192 keeps 99.9% of the pairs; with length-grouped batches the longer limit costs almost no time. The few longer pairs
are dropped because a truncated source teaches the model to invent the missing part and a truncated target teaches
it to stop mid-sentence. The number dropped is in `logs/<run>.json`.

**Why early stopping and frequent evaluation.** More than half of the training pairs are Tanzil (Quran translations)
and another 13% are software strings, while FLORES-200 is news- and Wikipedia-style text. We expected the dev.tsv loss
to keep falling while FLORES-200 chrF peaks early; the runs show exactly that (see Results).

### Steps and time (A100 40 GB, bf16)

| Run | Examples after the length filter | Steps per epoch | At most (3 epochs) | Evaluations | Measured time |
|---|---:|---:|---:|---|---|
| per direction, uz→tr | 108,668 | 3,396 | 10,188 | step 0 + every 500 | 23.7 min (stopped at 3,500) |
| per direction, tr→uz | 108,668 | 3,396 | 10,188 | step 0 + every 500 | 57.3 min (stopped at 8,500) |
| both directions | 217,336 | 6,792 | 20,376 | step 0 + every 1000, both directions | 47.9 min (stopped at 7,000) |

Training ran at about 4 steps per second, 2.5 including the evaluations (about 1.2 minutes per FLORES-200 dev
evaluation, 2.4 for the two-direction model). All runs use the full training file, religious data included, so that
the fine-tuned NLLB models and our LSTM are trained on the same data.

## Implementation notes (transformers 5.27)

- `DataCollatorForSeq2Seq` no longer gets `decoder_input_ids` from the NLLB model class, and with label smoothing the
  Trainer keeps the labels from the model, so `train.py` builds `decoder_input_ids` (labels shifted right) itself.
- Length grouping is `train_sampling_strategy="group_by_length"` (the old `group_by_length` flag is gone).
- The `translation` pipeline was removed in transformers 5; the model cards show `generate()` and, for transformers 4.x,
  the pipeline.
- In `both` mode each copy of a pair is tokenized with its own `src_lang` / `tgt_lang`, so the source starts with
  its language tag and the labels start with the target tag (`tests/test_finetune.py` checks the codes).

## Results

FLORES-200 dev chrF is greedy decoding (checkpoint selection); step 0 is the model before fine-tuning. Devtest is
beam 4, run once per system after the settings were fixed.

| Run | dev chrF, step 0 | dev chrF, best (step) | devtest BLEU | devtest chrF | Hugging Face |
|---|---:|---:|---:|---:|---|
| per direction, uz→tr | 46.35 | 48.08 (1,500) | 15.11 | 48.83 | [akifkulll/nllb-600m-uz-tr-opus](https://huggingface.co/akifkulll/nllb-600m-uz-tr-opus) |
| per direction, tr→uz | 45.83 | 49.11 (6,500) | 13.47 | 50.27 | [akifkulll/nllb-600m-tr-uz-opus](https://huggingface.co/akifkulll/nllb-600m-tr-uz-opus) |
| both directions, uz→tr | 46.35 | 47.86 (3,000) | 14.75 | 48.49 | [akifkulll/nllb-600m-uz-tr-bidirectional](https://huggingface.co/akifkulll/nllb-600m-uz-tr-bidirectional) |
| both directions, tr→uz | 45.83 | 48.45 (3,000) | 12.58 | 49.78 | (same model) |

- BLEU: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0`
- chrF: `nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0`
- These are the numbers of the notebook's sacreBLEU call, used in the model cards; the team's results table comes from
  the shared scoring script. The devtest score of NLLB without fine-tuning is "NLLB-200 600M direct" there.

| Run | Training | Steps (of at most 3 epochs) | Best step | Stopped early |
|---|---|---:|---:|---|
| per direction, uz→tr | A100 40 GB, bf16, 23.7 min | 3,500 of 10,188 | 1,500 | yes |
| per direction, tr→uz | A100 40 GB, bf16, 57.3 min | 8,500 of 10,188 | 6,500 | yes |
| both directions | A100 40 GB, bf16, 47.9 min | 7,000 of 20,376 | 3,000 | yes |

Trained on 9–10 December 2026 with effective batch 32 (16 × 2). The devtest and contrast translations were made on
10 December 2026 on an NVIDIA L4 (fp32, beam 4, max_new_tokens 256); each output's run record (`outputs/*.json`,
`contrast/outputs/*.json`) has the details. Its `model` and `model_revision` fields name the Hugging Face repository
and commit in the table; `checkpoint` is the Colab folder (`runs/<run>/best`) those weights were uploaded from. A
check on 12 December 2026 re-translated the 40 contrast sentences on CPU from the Hugging Face models: all 40 lines
match the committed outputs for both models.

What the runs show:

- Fine-tuning helps Turkish → Uzbek about twice as much as Uzbek → Turkish (+3.3 vs +1.7 dev chrF): NLLB is weaker at
  writing Uzbek, and the training data writes Uzbek apostrophes the way FLORES-200 does.
- Uzbek → Turkish gains most of its improvement in the first 500 steps; Turkish → Uzbek keeps improving for about two
  epochs. Early stopping ended all three runs before the third epoch.
- The dev loss (on the OPUS dev split) keeps falling after FLORES chrF stops improving: the model keeps fitting the
  OPUS style, which no longer helps on FLORES. This is why checkpoints are chosen on FLORES chrF and not on loss.
- The two-direction model is within 0.5 chrF of the per-direction models in both directions on devtest, with one
  model instead of two.
- BLEU (13–15) is much lower than chrF (49–50): both languages are agglutinative, and BLEU counts *okula* and
  *okulda* as different words.
- Contrast tests (`python contrast/contrast.py score`): the per-direction model passes 18 of 20 pairs, the
  two-direction model 17. Both fail one negation pair
  (*o'qimaydi* → *okumamıştır*, wrong tense) and one tense pair, where *akam* (my elder brother) also becomes
  *kardeşim*; the two-direction model also loses one *siz/sen* difference.
