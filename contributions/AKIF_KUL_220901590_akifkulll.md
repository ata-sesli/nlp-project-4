# Akif Kul

- Student ID: 220901590
- GitHub: [akifkulll](https://github.com/akifkulll)

My parts of Project 4 (Uzbek → Turkish machine translation): the two fine-tuned NLLB-200 systems, D2 (one model per
direction) and M (one model for both directions), their outputs, the Hugging Face models with model cards, and the
judge council (a second LLM judge and the judge model suggested in class, with inter-judge kappa).

## 1. Fine-tuning code (`finetune/`)

- `finetune/train.py`: fine-tunes `facebook/nllb-200-distilled-600M` on `data/clean/train.tsv` for `uz-tr`, `tr-uz`
  or `both`; in `both` mode every pair is used twice, each copy tokenized with its own language tags.
- Checkpoint selection on FLORES-200 dev chrF (greedy), at step 0 (the model before fine-tuning) and every 500 steps
  (1000 for M), with early stopping; only the best checkpoint is kept. Every evaluation is in `finetune/logs/`.
- `finetune/translate.py` (beam 4, outputs in the `outputs/README.md` format, refuses devtest without `--devtest`),
  `finetune/push_to_hub.py` (upload and model card), `finetune/colab.ipynb` (the whole run on an A100).
- Settings and why: `finetune/README.md`.

## 2. Training runs

Google Colab, 9–10 December 2026. Settings: AdamW, lr 5e-5, 500 warmup steps, label smoothing 0.1, effective batch
32 (16 × 2), at most 3 epochs with early stopping (patience 4 evaluations), bf16, seed 42. Logs: `finetune/logs/`.

| Run | GPU | Time | Steps | Best step | dev chrF step 0 → best |
|---|---|---|---:|---:|---|
| D2 uz-tr | A100 40 GB | 23.7 min | 3,500 | 1,500 | 46.35 → 48.08 |
| D2 tr-uz | A100 40 GB | 57.3 min | 8,500 | 6,500 | 45.83 → 49.11 |
| M (both) | A100 40 GB | 47.9 min | 7,000 | 3,000 | uz-tr 46.35 → 47.86, tr-uz 45.83 → 48.45 |

Problems on the way:

- The first run crashed at step 0 on the 40 GB card: the dev-loss pass computed full-vocabulary logits (256k tokens)
  for 64 sentences at once. Fixed with a separate, smaller batch for that pass and 16 × 2 accumulation.
- transformers 5.27 no longer builds the decoder inputs from the labels for NLLB when label smoothing is on (a CPU
  smoke test caught it); a small data collator does it. Its translation pipeline is also gone, so the model cards use
  `generate()`.
- A100s were often not available on Colab Pro; the devtest translations were made on an L4 (fp32, so the card does
  not change the result).

## 3. Outputs and models

- FLORES-200 devtest: `outputs/D2_uz-tr.txt`, `outputs/D2_tr-uz.txt`, `outputs/M_uz-tr.txt`, `outputs/M_tr-uz.txt`.
- Contrast tests: `contrast/outputs/D2.txt`, `contrast/outputs/M.txt`.
- Each output has a run record next to it (`outputs/D2_uz-tr.json` etc.): model, decoding settings, seed, date, GPU.
- Hugging Face (model cards with data, settings, dev and devtest scores, limitations):
  [nllb-600m-uz-tr-opus](https://huggingface.co/akifkulll/nllb-600m-uz-tr-opus) (D2 uz-tr),
  [nllb-600m-tr-uz-opus](https://huggingface.co/akifkulll/nllb-600m-tr-uz-opus) (D2 tr-uz),
  [nllb-600m-uz-tr-bidirectional](https://huggingface.co/akifkulll/nllb-600m-uz-tr-bidirectional) (M).

## 4. Results

FLORES-200 devtest, beam 4, run once per system (sacreBLEU 2.6.0; the team's table is in the shared results):

| System | BLEU | chrF |
|---|---:|---:|
| D2 uz-tr | 15.11 | 48.83 |
| D2 tr-uz | 13.47 | 50.27 |
| M uz-tr | 14.75 | 48.49 |
| M tr-uz | 12.58 | 49.78 |

- Fine-tuning raised FLORES dev chrF by 1.7 (uz → tr) and 3.3 (tr → uz); the devtest comparison with NLLB without
  fine-tuning is D1 in the team's table.
- One model for both directions (M) stays within 0.5 chrF of the two D2 models.
- Contrast tests: D2 passes 18 of 20 pairs, M 17. Both lose the tense in *U kitobni o'qimaydi* (→ *okumamıştır*)
  and translate *akam* (elder brother) as *kardeşim*; M also loses one *siz/sen* difference.
- More detail: `finetune/README.md`.

## 5. Judge council

To be filled in: the second LLM judge and the judge model suggested in class, their settings, and the inter-judge
Cohen's kappa.

## 6. Tests

- `tests/test_finetune.py`: reading the data, the directions and language codes in `both` mode, the length filter,
  output line counts, length-ordered batching, early stopping, the evaluation log and the model card.
