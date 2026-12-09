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

To be filled in: GPU, time, steps, best step and FLORES-200 dev chrF before and after fine-tuning, per run.

| Run | GPU | Time | Steps | Best step | dev chrF step 0 → best |
|---|---|---|---:|---:|---|
| D2 uz-tr | | | | | |
| D2 tr-uz | | | | | |
| M (both) | | | | | |

## 3. Outputs and models

- FLORES-200 devtest: `outputs/D2_uz-tr.txt`, `outputs/D2_tr-uz.txt`, `outputs/M_uz-tr.txt`, `outputs/M_tr-uz.txt`.
- Contrast tests: `contrast/outputs/D2.txt`, `contrast/outputs/M.txt`.
- Hugging Face: to be filled in (`akifkulll/...`), with the data, settings, scores and limitations in the model cards.

## 4. Results

To be filled in: devtest BLEU / chrF (from the team's scoring), contrast test results, what changed with fine-tuning.

## 5. Judge council

To be filled in: the second LLM judge and the judge model suggested in class, their settings, and the inter-judge
Cohen's kappa.

## 6. Tests

- `tests/test_finetune.py`: reading the data, the directions and language codes in `both` mode, the length filter,
  output line counts, length-ordered batching, early stopping, the evaluation log and the model card.
