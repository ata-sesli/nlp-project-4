---
language:
- uz
- tr
{{LICENSE_META}}
library_name: pytorch
pipeline_tag: translation
tags:
- translation
- lstm
- bahdanau-attention
- seq2seq
- uzbek
- turkish
---

# D3: LSTM + Bahdanau attention, Uzbek ↔ Turkish (trained from scratch)

System D3 of our COE025 Project 4 (machine translation, Uzbek ↔ Turkish, direct vs pivot through English).
It is a small recurrent model trained from scratch on one parallel corpus. We compare it with NLLB-200
(distilled 600M), a large pretrained model, on the same FLORES-200 test set. It is a course project, not a
production translator.

- **Directions:** Uzbek (Northern Uzbek, Latin script, `uzn_Latn`) → Turkish (`tur_Latn`) and Turkish → Uzbek,
  with one model. The source sentence starts with a target tag, `<2tr>` or `<2uz>` (Johnson et al., 2017).
- **Size:** {{PARAMETERS}} parameters.
- **Code:** `model.py`, `batches.py` and `translate.py` in this repository; the full code (cleaning and training)
  is in our team's GitHub repository.

## Model

| Part | Setting |
|---|---|
| Tokenizer | SentencePiece unigram, 16,000 pieces, one vocabulary for Uzbek and Turkish, plus the tags `<2tr>` `<2uz>` |
| Embeddings | 512; the encoder input, decoder input and output layer share one matrix |
| Encoder | 2-layer bidirectional LSTM, 512 per direction |
| Attention | Bahdanau (additive), 512; the query is the previous decoder state (Bahdanau et al., 2015) |
| Decoder | 2-layer LSTM, 1024; input = previous word + attention context; deep output layer |
| Dropout | 0.3 |

## Training data

{{TRAINING_DATA}}
`prepare_log.json` lists every count.

## Training

Teacher forcing, cross-entropy with label smoothing 0.1, Adam (learning rate 0.001, halved when the dev
score stops improving), gradient clipping 1.0, mixed precision, batches of about 8,000 padded tokens,
sentences over 200 pieces skipped, seed 1. After every epoch the model translates FLORES-200 dev in both
directions; the checkpoint with the best average chrF is kept (epoch {{EPOCH}}), and training stops after 3
epochs without improvement (15 at most). Trained on {{TRAIN_GPU}}. FLORES-200 dev only chooses the checkpoint
and the length penalty; FLORES-200 is never trained on.

## Decoding

Beam search with 4 beams (the same as the NLLB baselines), no sampling, length penalty α = {{ALPHA}}
(chosen on FLORES-200 dev from 0.0, 0.6 and 1.0), at most min(250, 2 × source pieces + 10) pieces.

## Results

FLORES-200 dev (997 sentences), sacreBLEU:

| Direction | chrF | BLEU |
|---|---|---|
| Uzbek → Turkish | {{DEV_UZTR_CHRF}} | {{DEV_UZTR_BLEU}} |
| Turkish → Uzbek | {{DEV_TRUZ_CHRF}} | {{DEV_TRUZ_BLEU}} |

The test scores (FLORES-200 devtest, 1,012 sentences) and the comparison with the other systems are in our
team repository. `D3_run_record.json` has every setting, the file hashes and the library versions.

## Use

```python
import sys, torch
from huggingface_hub import snapshot_download

path = snapshot_download("{{HF_REPO}}")
sys.path.insert(0, path)            # model.py and batches.py from this repository (needs sentencepiece)
from model import Seq2Seq
from batches import encode_sources, load_spm

ck = torch.load(f"{path}/d3_model.pt", map_location="cpu")
model = Seq2Seq(**ck["config"])
model.load_state_dict(ck["model"])
model.eval()
sp = load_spm(f"{path}/spm.model")

src = encode_sources(sp, ["Bugun havo juda issiq."], "tr")[0]   # "tr" = translate into Turkish
with torch.no_grad():
    tokens, _ = model.beam_search(src, sp.bos_id(), sp.eos_id(), beam=4,
                                  max_len=min(250, 2 * len(src) + 10), alpha=ck["decoding"]["alpha"])
print(sp.decode(tokens))
```

## Limits

- Trained on about {{PAIRS_SHORT}} pairs, much of it religious text and software strings; FLORES-200 is news, travel
  and general-knowledge text, so names, numbers and rare words are often wrong.
- A small LSTM trained from scratch; it is expected to score far below NLLB-200.
- Nobody on our team speaks Uzbek; our human checks used the professional FLORES-200 reference.

## License and credits

{{LICENSE_TEXT}}

{{DATA_CREDIT}}
- Bahdanau, Cho and Bengio (2015). Neural Machine Translation by Jointly Learning to Align and Translate. ICLR.
- Johnson et al. (2017). Google's Multilingual Neural Machine Translation System. TACL.
- FLORES-200 (NLLB Team et al., 2022), CC BY-SA 4.0: used only for choosing settings and for testing.
