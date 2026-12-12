# Akif Kul

- Student ID: 220901590
- GitHub: [akifkulll](https://github.com/akifkulll)

My parts of Project 4 (Uzbek ↔ Turkish machine translation):

- two fine-tuned versions of NLLB-200 600M: one model per direction, and one model for both directions;
- their outputs, and the Hugging Face models with model cards;
- the judge council: a second LLM judge next to Enes's, with the agreement (kappa) between the two judges.

I also took over three systems from Serhat on 11 Dec, after he could not continue for health reasons (section 6):

- M2M100 418M, direct and through English;
- opus-mt through English, in both directions.

Enes and I agreed on this split with the team.

The team's file names use short ids for the systems:

| System | Short id |
|---|---|
| Fine-tuned NLLB, one model per direction | `D2` |
| Fine-tuned NLLB, both directions in one model | `M` |
| NLLB-200 600M direct / through English | `D1` / `P1` |
| M2M100 418M direct / through English | `M2M-D` / `M2M-P` |
| opus-mt through English | `P2` |

They appear here only in file names.

## 1. Fine-tuning code (`finetune/`)

- **`finetune/train.py`** fine-tunes `facebook/nllb-200-distilled-600M` on `data/clean/train.tsv` in one of three modes: `uz-tr`, `tr-uz` or `both`.
  - In `both` mode every pair is used twice, once per direction.
  - Each copy is tokenized with its own language tags.
- **Checkpoint selection** uses FLORES-200 dev chrF with greedy decoding.
  - It evaluates at step 0 (the model before fine-tuning), then every 500 steps (1000 for the two-direction model).
  - Early stopping ends a run after 4 evaluations without improvement. Only the best checkpoint is kept.
  - Every evaluation is logged in `finetune/logs/`.
- **`finetune/translate.py`** translates with beam 4 and writes outputs in the `outputs/README.md` format. It refuses devtest input unless `--devtest` is given.
- **`finetune/push_to_hub.py`** uploads a model and writes its model card.
- **`finetune/colab.ipynb`** runs the whole pipeline on an A100.
- The settings and the reasons for them are in `finetune/README.md`.

## 2. Training runs

The runs were on Google Colab, 9–10 December 2026. Logs are in `finetune/logs/`.

| Setting | Value |
|---|---|
| Optimizer | AdamW, lr 5e-5, 500 warmup steps |
| Label smoothing | 0.1 |
| Effective batch | 32 (16 × 2) |
| Epochs | at most 3, early stopping with patience 4 evaluations |
| Precision, seed | bf16, seed 42 |

| Run | GPU | Time | Steps | Best step | dev chrF step 0 → best |
|---|---|---|---:|---:|---|
| One model per direction, uz→tr | A100 40 GB | 23.7 min | 3,500 | 1,500 | 46.35 → 48.08 |
| One model per direction, tr→uz | A100 40 GB | 57.3 min | 8,500 | 6,500 | 45.83 → 49.11 |
| Both directions in one model | A100 40 GB | 47.9 min | 7,000 | 3,000 | uz→tr 46.35 → 47.86, tr→uz 45.83 → 48.45 |

Problems along the way:

- **Crash at step 0 on the 40 GB card.** The dev-loss pass computed full-vocabulary logits (256k tokens) for 64 sentences at once. I gave that pass its own, smaller batch and used 16 × 2 gradient accumulation.
- **transformers 5.27 changes.**
  - With label smoothing on, the library no longer builds NLLB's decoder inputs from the labels. A CPU smoke test caught this, and a small data collator now does it.
  - The translation pipeline was removed, so the model cards use `generate()`.
- **No A100 for translation.** A100s were often unavailable on Colab Pro, so the devtest translations ran on an L4. They ran in fp32, so the GPU type does not change the result.

## 3. Outputs and models

- **FLORES-200 devtest:** `outputs/D2_uz-tr.txt`, `outputs/D2_tr-uz.txt`, `outputs/M_uz-tr.txt`, `outputs/M_tr-uz.txt`.
- **Contrast tests:** `contrast/outputs/D2.txt`, `contrast/outputs/M.txt`.
- **Run records:** each output has a JSON file next to it (`outputs/D2_uz-tr.json` etc.). It records:
  - the Hugging Face model id and revision (the commit hash);
  - the Colab checkpoint folder the weights came from;
  - decoding settings, seed, date and GPU.
- **Checking the uploaded models.** On 12 Dec I re-translated the 40 contrast sentences on CPU with the models downloaded from Hugging Face. All 40 lines match the committed outputs for both models, so the uploaded weights are the ones that made the outputs.
- **Hugging Face models.** Each model card gives the data, settings, dev and devtest scores, and limitations.

| Model | Hugging Face repository | Revision |
|---|---|---|
| One model per direction, uz→tr | [akifkulll/nllb-600m-uz-tr-opus](https://huggingface.co/akifkulll/nllb-600m-uz-tr-opus) | `39c9a20` |
| One model per direction, tr→uz | [akifkulll/nllb-600m-tr-uz-opus](https://huggingface.co/akifkulll/nllb-600m-tr-uz-opus) | `cce2b4f` |
| Both directions in one model | [akifkulll/nllb-600m-uz-tr-bidirectional](https://huggingface.co/akifkulll/nllb-600m-uz-tr-bidirectional) | `e17fad5` |

## 4. Results

FLORES-200 devtest, beam 4, run once per system. Scored with sacreBLEU 2.6.0; the team's table is `results/scores.md`.

| System | uz→tr BLEU | uz→tr chrF | tr→uz BLEU | tr→uz chrF |
|---|---:|---:|---:|---:|
| Fine-tuned NLLB, one model per direction | 15.11 | 48.83 | 13.47 | 50.27 |
| Fine-tuned NLLB, both directions in one model | 14.75 | 48.49 | 12.58 | 49.78 |

- **Fine-tuning helps.** It raised FLORES dev chrF by 1.7 (uz→tr) and 3.3 (tr→uz).
  - On devtest, the gain over NLLB-200 600M direct is +1.0 chrF (uz→tr) and +1.8 chrF (tr→uz).
  - In Elif's paired bootstrap test (`results/significance.md`) the gain is significant in both directions, p = 0.001.
- **One model is almost as good as two.** The two-direction model stays within 0.5 chrF of the per-direction models.
- **Contrast tests.** The per-direction model passes 18 of 20 pairs, the two-direction model 17.
  - Both lose the tense in *U kitobni o'qimaydi* (→ *okumamıştır*).
  - Both translate *akam* (elder brother) as *kardeşim*.
  - The two-direction model also loses one *siz/sen* difference.
- More detail is in `finetune/README.md`.

## 5. Judge council

- **Plan:** a council of judges from different companies next to Enes's Gemma judge (`judge/`). All judges use the same frozen prompt and 3 rounds, on the items that compare NLLB direct with NLLB through English and go to human review.
- **Which judges.** Mistral's free plan has no API access (it answers 403/402). Cerebras's free tier offers only `gpt-oss-120b` and Qwen, and Qwen is excluded because it is one of our translators.
- **The final council has three judges from two companies**, and its verdict is their majority vote:
  - `gemma-4-31b-it` (Google), the main judge, run by Enes;
  - `gemini-3.5-flash-lite` (Google), the second judge, run by Enes;
  - `gpt-oss-120b` (OpenAI), run by me on the Cerebras API with `--rpm 5`.
- **The run.** The gpt-oss run took three sessions (11–12 Dec) because of Cerebras's daily token limit; the judge script resumes where it stopped. All 600 calls were answered (200 items × 3 rounds), with no errors.
- **Agreement between my judge and the main judge** (gpt-oss vs Gemma), final run, from `judge/results/agreement/D1-P1/agreement.md` (`judge/agreement.py`). Identical pairs are left out; the intervals are 95% bootstrap intervals over articles.

| Direction | Items | Raw agreement | Kappa, 4 labels | Items both decided | Kappa, decided only |
|---|---:|---:|---:|---:|---:|
| uz→tr | 100 | 0.56 | 0.383 [0.263, 0.500] | 54 | 0.865 [0.731, 0.966] |
| tr→uz | 99 | 0.54 | 0.351 [0.229, 0.481] | 54 | 0.698 [0.527, 0.866] |

- **What the agreement shows.**
  - When both judges pick a winner, they rarely contradict each other: A against B in 1 uz→tr item and 5 tr→uz items.
  - Most disagreements are one judge deciding while the other answers "review". gpt-oss answers "review" more often.
  - So the "review" items are the ones to send to human voters.
- **FLORES text stays out of the repository.** The logs and disagreement lists contain FLORES-200 text, so they went to Enes in a password-protected zip.
- **My human votes.** I voted on the 100 Uzbek → Turkish items on Enes's voting page. 99 votes count: on item 5 I used a translation tool, so that vote was left out. The results tables name this voter `Serhat`, the voting-page slot planned before Serhat left; the votes are mine (`judge/README.md`).

## 6. Ready-made models taken over from Serhat

### Code and runs

- **`systems/m2m_translate.py`**: M2M100 418M (`facebook/m2m100_418M`, MIT), direct and through English.
  - The target language is forced with its language token.
  - The run through English keeps the English step.
- **`systems/opus_translate.py`**: opus-mt through English, with four MarianMT models.
  - uz→tr: `opus-mt-trk-en` + `opus-mt-tc-big-en-tr`.
  - tr→uz: `opus-mt-tr-en` + `opus-mt-en-trk`. This multi-target model needs the `>>uzb_Latn<<` tag in front of every sentence.
  - License: Apache-2.0, except `opus-mt-tc-big-en-tr` (CC BY 4.0).
- **`systems/hf_mt.py`**: shared code for both scripts.
  - The decoding settings are the same as for NLLB direct and NLLB through English: beam 4, no sampling, at most 256 new tokens, inputs truncated at 256, batch 16, float32.
  - It runs devtest only once per system, and writes run records with the model revisions.
  - The records say `"seed": null`: beam search without sampling is deterministic, so no seed is set. A check on 12 Dec ran M2M100 with seeds 0, 42 and 12345; all three gave the committed contrast output, 40 of 40 lines.
  - `--split contrast` translates the contrast sentences.
- **`systems/colab_m2m_p2.ipynb`**: the run on a Colab A100 on 11 Dec.
  - First a 20-sentence dev check, then devtest once per system.
  - Each M2M100 run took 4–5 min, each opus-mt run 1–1.5 min.
- **Outputs:**
  - devtest: `outputs/M2M-D_<dir>.txt`, `outputs/M2M-P_<dir>.txt` (+ `.en.txt`), `outputs/P2_<dir>.txt` (+ `.en.txt`), with run records in `results/meta/`;
  - contrast: `contrast/outputs/M2M-D.*`, `M2M-P.*`, `P2.*`.

### Results

| System | uz→tr BLEU | uz→tr chrF | tr→uz BLEU | tr→uz chrF | Contrast (of 20) |
|---|---:|---:|---:|---:|---:|
| M2M100 418M, direct | 0.64 | 13.75 | 0.61 | 13.08 | 0 |
| M2M100 418M, through English | 0.89 | 15.02 | 0.64 | 13.99 | 0 |
| opus-mt, through English | 0.56 | 18.10 | 2.14 | 27.81 | 1 |

### Why the scores are so low: weak models, not a bug

These scores are far below every NLLB system (chrF 47.9–50.3), so we checked for a bug first:

- The outputs have 1,012 lines each and are aligned with the source.
- The settings in `systems/m2m_translate.py` and `systems/opus_translate.py` match the NLLB runs.
- **The pipeline works.** On 12 Dec I translated the 40 expected Turkish sentences of the contrast tests into English with the same M2M100 code and settings. Every translation was correct, for example:
  - *Bugün okula gittim / gitmedim* → *I went / did not go to school today*;
  - *Onlar yarın gelecek / gelmeyecek* → *They will / will not come tomorrow*.

So the problem is the models' Uzbek. The examples below use the contrast-test sentences, which Ata wrote for this project and which are not FLORES-200 text. FLORES lines are cited by number only.

**M2M100 418M** has almost no Uzbek.

- **In the devtest outputs:**
  - `results/lang_check.md` finds that 815 of 1,012 direct tr→uz lines are not Uzbek (801 through English); the most common labels are Turkish and Azerbaijani.
  - Many outputs repeat a phrase until the 256-token limit. For example, line 1 of `outputs/M2M-D_uz-tr.txt` repeats one Turkish phrase about diabetes over and over.

1. **Uzbek → Turkish: it does not understand the source.**
   - Source: *Ular ertaga keladi.* ("They will come tomorrow.")
   - Direct output: *Yılan yılan yılan yılan yılan.* ("Snake snake snake snake snake.")
   - Through English: the English step is already *The serpent is wicked.*
   - What went wrong: the model misreads the Uzbek words, then falls into a repetition loop. The Turkish step only translates the wrong English, so the error comes from the first step.
2. **Turkish → Uzbek: it does not write Uzbek.** This example was re-run on CPU with the same settings; it is not a committed output.
   - Source: *Bugün okula gittim.*
   - Expected: *Men bugun maktabga bordim.*
   - Output: *Bugün okula gittim.*
   - A second source: *Evi sattılar.* Expected: *Ular uyni sotishdi.* Output: *Evini satlardi.*
   - What went wrong: the first output copies the Turkish source, and the second keeps the Turkish stem and adds an Uzbek-like ending. This is why OpenLID labels most tr→uz lines as Turkish or Azerbaijani.

**opus-mt through English.** The first step, `Helsinki-NLP/opus-mt-trk-en`, covers many Turkic languages and writes unrelated English for Uzbek (`outputs/P2_uz-tr.en.txt`). The second step, English → Turkish, translates that English faithfully. So the low uz→tr score comes from step 1.

1. **The sentence loses its verb and tense.**
   - Source: *Men bugun maktabga bordim.* ("I went to school today.")
   - English step: *I got this school right now.*
   - Output: *Şu anda bu okul var.* ("There is this school right now.")
   - What went wrong: "went" and "today" are lost in step 1. Step 2 translates the wrong English correctly.
2. **It invents a different meaning.**
   - Source: *Biz kitob sotib oldik.* ("We bought a book.")
   - English step: *We've got a test.*
   - Output: *Bir testimiz var.* ("We have a test.")
   - What went wrong: step 1 makes up a new sentence, and nothing of the source meaning reaches the Turkish output.

**What this means:**

- tr→uz is better (chrF 27.81) and in the right language: 1,006 of 1,012 lines are Uzbek. There the two English-side models (`opus-mt-tr-en`, `opus-mt-en-trk`) are stronger, but the quality is still far below NLLB.
- The settings were fixed before devtest, so no repetition penalty or other change was added afterwards.
- In M2M100, translating through English beats direct translation by chrF in both directions (about 1 chrF; p = 0.001 in `results/significance.md`), as it does for NLLB in uz→tr. For NLLB in tr→uz the two routes are not significantly different by chrF. Gemma significantly prefers direct (net preference 0.150 [0.030, 0.266]); Flash-Lite (0.130 [−0.030, 0.284]) and gpt-oss (0.050 [−0.098, 0.202]) lean the same way, but not significantly. Both M2M100 routes are far below NLLB.

## 7. Tests

- **`tests/test_finetune.py`** covers:
  - reading the data;
  - the directions and language codes in `both` mode;
  - the length filter and output line counts;
  - length-ordered batching and early stopping;
  - the evaluation log and the model card.
- **`tests/test_hf_mt.py`** covers M2M100 and opus-mt with fake models on CPU:
  - M2M100 direct and through English;
  - opus-mt's target tag and its two models;
  - the devtest-once guard and the dev-only `--limit` guard;
  - contrast outputs (uz→tr only);
  - an unknown language code.
