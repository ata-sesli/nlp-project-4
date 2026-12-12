# LSTM + Bahdanau attention, trained from scratch (Enes)

An LSTM encoder-decoder with Bahdanau (additive) attention, trained from scratch on the team's
clean OPUS pairs (`data/clean/train.tsv`). One model translates both directions; the source sentence starts
with a target tag, `<2tr>` or `<2uz>` (Johnson et al., 2017). It is the "own model" next to the NLLB systems; its short id in the team's file names is `D3`.
The weights are on Hugging Face (`Waxech/d3-lstm-bahdanau-uz-tr`), not in git; the model card there is
[MODEL_CARD.md](MODEL_CARD.md) with this run's numbers filled in.

| File | What it does |
|---|---|
| `prepare_data.py` | `--team-data data/clean`: uses `train.tsv` as it is (no extra cleaning, so the LSTM trains on the same pairs as the fine-tuned NLLB models) and trains the SentencePiece tokenizer. Warns if a FLORES-200 sentence is in the training data. The `--til-dir` mode (the old TIL plan) is kept but not used. |
| `text_norm.py` | Text fixes for the TIL mode only |
| `batches.py` | Token-based batches, target tags, padding |
| `model.py` | Encoder (2-layer bidirectional LSTM), attention, decoder (2-layer LSTM), beam search |
| `train.py` | Training with a time limit and `--resume`; the checkpoint with the best chrF on FLORES-200 dev is kept |
| `translate.py` | Chooses the length penalty on FLORES-200 dev, then translates devtest once in both directions |
| `MODEL_CARD.md` | The Hugging Face model card (numbers filled in at upload) |
| `results/` | This run's logs: `prepare_log.json`, `train_log.jsonl`, `dev_scores.jsonl`, `run_info.json`, `D3_run_record.json` (every setting, file hashes, library versions), dev outputs in `results/dev/` |

The test outputs are `outputs/D3_uz-tr.txt` and `outputs/D3_tr-uz.txt` (format in
[outputs/README.md](../outputs/README.md)).

## Settings, and why

- **Size:** 42.06M parameters. SentencePiece unigram, 16,000 pieces shared by both languages; embeddings 512
  (shared by encoder, decoder and output layer); encoder 2 × 512 per direction; decoder 2 × 1024; attention 512;
  dropout 0.3.
- **Training:** label smoothing 0.1, Adam (learning rate 0.001, halved when dev stops improving), gradient
  clipping 1.0, mixed precision, batches of about 8,000 padded tokens, sentences over 200 pieces skipped,
  seed 1. After every epoch the model translates FLORES-200 dev in both directions; the best average chrF
  is kept; training stops after 3 epochs without improvement (15 at most) or at the time limit.
- **Decoding:** beam 4 and no sampling, the same as the NLLB baselines. The length penalty (0.0, 0.6 or 1.0) is
  chosen on FLORES-200 dev. FLORES-200 is never trained on.

## Results

Kaggle T4, 10 December 2026: 15 epochs in 76 minutes, best epoch 15, length penalty 1.0 (chosen on dev).
FLORES-200 devtest, beam 4, scored with the team's `evaluation/score.py`:

| Direction | devtest BLEU | devtest chrF |
|---|---:|---:|
| uz → tr | 5.55 | 35.07 |
| tr → uz | 5.47 | 36.45 |

The pretrained NLLB systems reach chrF 47.9–50.3 on the same sentences. The LLM judge prefers the fine-tuned NLLB over the
LSTM in 193 (uz → tr) and 194 (tr → uz) of 200 pairs, and the LSTM keeps 2 of the 20 contrast pairs: with 42M parameters and 109K
training pairs it often gets the basic meaning wrong. Run logs and the run record are in `results/`.

## Run it on Kaggle (about 6–9 hours)

1. Kaggle dataset **p4-enes-code**: a zip of this repository's `d3/`, `judge/`, `notebooks/` and `tests/`.
2. Kaggle → Create → New Notebook → File → Import Notebook → `notebooks/kaggle_d3.ipynb`.
3. Add Input → **p4-enes-code**. Settings → Accelerator **GPU T4 x2** (or P100), Internet **on**.
   The notebook clones this repository for `data/clean/train.tsv` and downloads FLORES-200 by itself.
4. `STEP = "smoke"` → Run All (10–15 minutes). It tests every step and prints how long full training takes.
5. `STEP = "all"` → Save Version → Save & Run All (it keeps running with the browser closed). Training stops
   itself after 10.5 hours; if it is not finished, add this version's output as input (Add Input → Notebook
   Output) and run `"all"` again: it continues where it stopped.
6. Download `to_commit.zip` from the version's Output tab. Its folders match this repository
   (`outputs/D3_*.txt`, `d3/results/`).
7. `STEP = "upload"`, with the finished version's output as input and the Kaggle secret `HF_TOKEN` switched on,
   puts the model and its card on Hugging Face (private until `HF_PRIVATE = False`).

## Run it without Kaggle

```bash
pip install -r requirements.txt
python judge/flores.py --out data/flores          # FLORES-200 dev/devtest as TSV (next to data/get_raw.py's files)
python d3/prepare_data.py --team-data data/clean --flores-dir data/flores --out data/d3
python d3/train.py --data data/d3 --out runs/d3   # add --resume after a stop
python d3/translate.py --ckpt runs/d3/best.pt --spm data/d3/spm.model --flores-dir data/flores --out outputs
```

`data/d3/` and `runs/d3/` are work folders; do not commit them (the weights go to Hugging Face).

## Limits

- More than half of the training pairs are Tanzil (Quran translations) and many are software strings;
  FLORES-200 is news, travel and general-knowledge text, so names, numbers and rare words are often wrong.
- A small model trained from scratch on about 109K pairs is expected to score far below NLLB-200.

Bahdanau, Cho and Bengio (2015), *Neural Machine Translation by Jointly Learning to Align and Translate*;
Johnson et al. (2017), *Google's Multilingual Neural Machine Translation System*.
