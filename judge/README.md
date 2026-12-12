# LLM judge and human review (Enes)

The professor's three-round LLM judge, the human check of the judge, and Cohen's kappa, for every comparison
and both directions.

1. **Round 1:** the judge sees the source and two translations, A and B, without system names, and answers
   A, B, tie or review (needs a human).
2. **Round 2:** a fresh call with A and B swapped. A verdict counts only if both orders agree.
3. **Round 3:** the FLORES-200 reference is shown too. Every conflict with rounds 1–2 is flagged for human review.

Before any translation is seen, the judge lists the facts of every source sentence (who does what, numbers,
negation, names); the verdicts must name the facts a translation loses. Trust tests (probes) check the judge
on FLORES-200 dev: a swapped role, a corrupted reference, a hidden fact.

| File | What it does |
|---|---|
| `flores.py` | Downloads the FLORES-200 release (no account), checks its SHA-256, writes `dev.tsv`/`devtest.tsv` (id = line number, URL, domain, topic, three languages) |
| `freeze_items.py` | Freezes 200 random devtest items (the same in both directions) and the 100 human items among them (seed 20261210), before anyone looks at outputs |
| `extract_facts.py` | The fact list of every source sentence |
| `make_pairs.py` | A/B pairs from `outputs/`; the A/B key is sealed (only its hash is public until scoring) |
| `run_judge.py`, `runner.py`, `prompts.py`, `verdicts.py` | The three rounds; stops cleanly at a daily limit and continues next time |
| `probes.py` | Trust tests |
| `human_sheet.py` | One Excel review sheet per reviewer, with the reference and the English original |
| `unseal_and_score.py`, `stats.py` | Opens the key and scores: wins, ties, review share, 95% intervals from a bootstrap by article |
| `agreement.py` | Cohen's kappa: human–human, human–judge, judge–judge; coverage and the disagreements to read |
| `providers/` | Gemini/Gemma (Google AI Studio), OpenAI-compatible APIs (Cerebras, Groq, Mistral), Jev, a mock judge for tests |
| `frozen/items.json` | The frozen items (committed before any system output was looked at) |
| `pairs/`, `logs/`, `results/`, `sealed/` | Manifests, judge-log manifests, scores and kappa tables, A/B keys (each added after its comparison is scored) |

## Judges

- **Main judge:** Gemma 4 31B (`gemma-4-31b-it`, open weights) on every comparison, on a free Google AI Studio key.
- **Second judge:** Gemini 3.5 Flash-Lite on the 100 human items per direction of NLLB direct vs NLLB through English, so there are two
  judges to compare with the humans and with each other. It is shown the main judge's fact lists
  (`FACTS_BY = "gemma-4-31b-it"`), so both judges see the same facts and only the verdicts differ; this also
  keeps it inside its small free daily quota.
- Default temperature. Identical translations count as a tie without a call.
- **Third judge (council, Akif):** `gpt-oss-120b` (OpenAI open weights) on the free Cerebras API, on the same
  100 human items per direction, with the same prompt version, pairs file and Gemma fact lists (checked by hash).
  Mistral was planned too, but its free plan has no API access. Other judges use the same code:
  `PROVIDER = "cerebras"`, `"groq"` or `"mistral"` with that provider's key.

## Rules we keep

- The items are frozen before anyone looks at system outputs; the A/B key is sealed until all judgments and
  votes are in. Enes is also a reviewer, so he never opens `sealed/` or `human/*.json`.
- FLORES-200 text stays off GitHub, as in the repository's `.gitignore`. Only IDs, hashes and scores are
  committed. Pairs, judge logs, review sheets and disagreement lists go in `flores_text_locked.zip`, locked with
  the team's `ZIP_PASSWORD`.
- Reviewers get only their own sheet, privately; no translation tools, a dictionary for single words is fine.

## Run it on Kaggle (no GPU)

Import `notebooks/kaggle_judge.ipynb`. Add Input → **p4-enes-code**. Add-ons → Secrets → `GEMINI_API_KEY` and
`ZIP_PASSWORD` on. Accelerator **None** (the judge only sends text to Google; a GPU would sit idle and use the
weekly GPU hours the LSTM needs). Internet **on**. Each step after `freeze` needs the last version's output as input
(Add Input → Notebook Output). The `pairs` step reads the system outputs from this repository's `outputs/`.
Settings use the short ids of those files: `D1` = NLLB-200 600M direct, `P1` = the same model through English,
`D2` = fine-tuned NLLB, `D3` = our LSTM.

| `STEP` | Settings | What happens |
|---|---|---|
| `freeze` | | Downloads FLORES-200, freezes the items. Commit `judge/frozen/items.json` at once |
| `facts`, then `probes` | main judge | Fact lists for the 200 items; trust tests on FLORES-200 dev |
| `pairs` | `COMPARISON = "D1:P1"` | Builds the A/B pairs, seals the key, makes the two review sheets |
| `judge` | `D1:P1`, main judge | The three rounds on all 200 items per direction |
| `judge`, then `probes` | `D1:P1`, second judge | `MODEL = "gemini-3.5-flash-lite"`, `ONLY_HUMAN = True`, `FACTS_BY = "gemma-4-31b-it"`; can run at the same time as the main judge, from the same `pairs` output; small probe set |
| `votes` | `D1:P1` | Inputs: both judges' outputs and the two filled sheets as a private dataset (same file names); the outputs are merged |
| `score` | `D1:P1`, both judges | Opens the key; refuses before the votes are in |
| `pairs+judge` | `COMPARISON = "D1:D2,D2:D3"` | Pairs and main judge for several comparisons in one run |
| `judge+probes` | second judge | Finishes its judging (after a daily-quota stop), then its small trust test |
| `final` | | Asks unusable answers once more (the first answers stay in the logs), reads the votes for `D1:P1`, scores every judged comparison for every judge |

Kaggle mounts only one version of a notebook as input. To bring in a run that ran beside the chain (e.g. the
main judge on `D1:P1` while the second judge ran), upload that run's `to_commit.zip` and `flores_text_locked.zip`
as a private dataset (a prefix such as `A_` is fine): the notebook unpacks them (the locked one with
`ZIP_PASSWORD`) and keeps the bigger copy of each file, since logs only grow.

After each step, download `to_commit.zip` (its folders match this repository, under `judge/`) and
`flores_text_locked.zip` (keep it private).

## Results (final run, 12 December 2026)

Systems in the comparisons: **NLLB direct** = NLLB-200 600M (`facebook/nllb-200-distilled-600M`) translating
in one step; **NLLB through English** = the same model, source → English → target (pivot); **fine-tuned NLLB** =
the same model fine-tuned on our OPUS data (one model per direction); **our LSTM** = the LSTM with Bahdanau
attention trained from scratch (`d3/`). Settings, file and folder names use the short ids of the `outputs/`
files: `D1`, `P1`, `D2` and `D3`, in the same order. The files: `results/<judge>/<comparison>/summary.md`, `results/agreement/D1-P1/agreement.md`. Every
pair was judged in 3 rounds; "review" means the rounds disagreed or the judge was unsure. 95% intervals are a
bootstrap over articles.

Abdurakhmon's Turkish → Uzbek votes arrived on 12 December, after the Kaggle final run. We ran
`agreement.py` again on the same final judge logs (it first reproduced the Kaggle table exactly) with the new
vote file added, so the agreement files now also hold the `Abdurakhmon` rows; every other number is unchanged.

### Which system wins (main judge, Gemma 4 31B, 200 items per direction)

| Comparison | Direction | 1st wins | 2nd wins | Ties | Review | Net preference for the 1st [95% CI] |
|---|---|---:|---:|---:|---:|---|
| NLLB direct vs NLLB through English | uz → tr | 76 | 79 | 6 | 39 | −0.015 [−0.140, 0.117] |
| NLLB direct vs NLLB through English | tr → uz | 98 | 68 | 4 | 30 | **+0.150 [0.030, 0.266]** |
| NLLB direct vs fine-tuned NLLB | uz → tr | 56 | 93 | 14 | 37 | **−0.185 [−0.302, −0.066]** |
| NLLB direct vs fine-tuned NLLB | tr → uz | 52 | 108 | 8 | 32 | **−0.280 [−0.395, −0.166]** |
| Fine-tuned NLLB vs our LSTM | uz → tr | 193 | 1 | 0 | 6 | **+0.960 [0.927, 0.985]** |
| Fine-tuned NLLB vs our LSTM | tr → uz | 194 | 2 | 0 | 4 | **+0.960 [0.916, 0.990]** |

- **Direct vs pivot depends on the direction.** Uzbek → Turkish: no difference. Turkish → Uzbek: the direct
  route wins, and the interval stays above 0. The other two judges lean the same way on the 100 human items
  (direct vs through English, tr → uz: Flash-Lite 39 vs 26, gpt-oss 29 vs 24), but their intervals include 0.
- Fine-tuning NLLB on our data beats the untouched model in both directions.
- Our LSTM loses almost every pair to the fine-tuned NLLB: a 42M-parameter LSTM trained on 109K pairs is far behind a pretrained
  600M model.
- "Kept every critical fact" (the judge's round-3 notes): 18–35% of the NLLB direct and through-English translations and 30–49%
  of the fine-tuned NLLB translations keep all critical facts, so every system still loses names, numbers or roles
  often. Our LSTM: under 2%.

### Human votes (NLLB direct vs NLLB through English)

Every voter voted alone, without any judge verdict, with the reference and the English original shown.
Uzbek → Turkish: two Turkish native speakers, Enes (100 items) and Akif (99 items; the sheet slot is named
`Serhat`, from the plan made before Serhat left the team; Akif's vote on item 5 was removed because he used a
translator there). Turkish → Uzbek: Abdurakhmon (99 items), a volunteer introduced to the team as a native Uzbek
speaker, using the same voting page (the `Serhat` slot's Turkish → Uzbek items, so the same order and swaps).

| Voter | Direction | NLLB direct | NLLB through English | Tie | Review |
|---|---|---:|---:|---:|---:|
| Enes | uz → tr | 28 | 42 | 30 | 0 |
| Akif | uz → tr | 37 | 43 | 18 | 1 |
| Abdurakhmon | tr → uz | 42 | 33 | 10 | 14 |

Into Turkish, both voters lean slightly toward the pivot, while the judges see no difference. Into Uzbek, the
voter leans toward the direct route, the same way as all three judges.

### Agreement (Cohen's kappa, 4 labels A / B / tie / review)

| Raters | Direction | Items | Agreement | Kappa [95% CI] |
|---|---|---:|---:|---|
| Enes vs Akif | uz → tr | 99 | 0.57 | 0.342 [0.204, 0.480] |
| Enes vs Gemma / Flash-Lite / gpt-oss / majority | uz → tr | 100 | 0.41–0.53 | 0.252–0.339 |
| Akif vs Gemma / Flash-Lite / gpt-oss / majority | uz → tr | 99 | 0.42–0.54 | 0.239–0.325 |
| Judge vs judge (Gemma, Flash-Lite, gpt-oss: 3 pairs) | uz → tr | 100 | 0.54–0.56 | 0.341–0.383 |
| Abdurakhmon vs Gemma / Flash-Lite / gpt-oss / majority | tr → uz | 99 | 0.35–0.46 | 0.083–0.186 |
| Judge vs judge (3 pairs) | tr → uz | 99 | 0.54–0.60 | 0.351–0.404 |

- Kappa 0.34 between the two humans is "fair". Most disagreements are about ties: on the 99 shared items Enes
  voted tie 29 times, Akif 18, and on 20 of Enes's ties Akif picked a winner. When both picked a winner, they chose the same system
  48 times out of 60 (80%).
- The judges agree with each other strongly when both pick a winner (kappa on decided items 0.77–0.92 for
  uz → tr, 0.70–0.87 for tr → uz), but they often disagree on *whether* to decide: Flash-Lite and gpt-oss send
  30–39% of pairs to review, Gemma 15–20%. This is the "review" column doing its job, not random verdicts.
- Humans vs judges: when a judge decides an item, it agrees with the human 64–75% of the time into Turkish and
  57–61% into Uzbek; Gemma decides the most items (coverage 0.84–0.87). On the items both decided, Abdurakhmon vs
  the judges is kappa 0.25–0.34 (Enes and Akif vs the judges: 0.42–0.58). Turkish → Uzbek has
  one voter, so it has no human–human kappa.

### Trust tests (FLORES-200 dev probes; final = the 3 rounds combined)

| Judge | Direction | Probes | Correct | Notes |
|---|---|---:|---:|---|
| Gemma 4 31B | uz → tr | 74 | 0.97 | number, negation, corrupted reference 1.00 |
| Gemma 4 31B | tr → uz | 85 | 0.89 | hidden role 0.20 (see limits) |
| Flash-Lite | uz → tr | 25 | 0.88 | negation 0.40 (3 of 5 ended as review) |
| Flash-Lite | tr → uz | 30 | 0.83 | hidden role 0.00 |

The judges catch a changed number, a removed negation, a cut ending and a wrong reference almost every time.

## Limits to state in the report

- Nobody on the team speaks Uzbek. The reviewers are Turkish speakers who vote with the professional FLORES-200
  reference and the English original shown; tr→uz is the weaker side.
- On the free tier, Google may use what we send to improve its products
  ([Gemini API terms](https://ai.google.dev/gemini-api/terms)). A paid key avoids this; the team has no budget.
- FLORES-200 sentences were translated from English, which may favour the pivot route.
- Turkish → Uzbek has one human voter (Abdurakhmon), introduced to us as a native Uzbek speaker; we could not
  check this ourselves. One voter gives no human–human kappa in that direction. These votes were cast after the
  A/B keys were published; the voter only had the voting page, which never shows which system is A or B.
- Two of the three judges are from Google (Gemma, Flash-Lite); gpt-oss-120b is from another company. The
  professor warns that judges which agree too much are of little use; ours agree on 54–60% of all items.
- Hidden-role probes: the expected answer is "review" (both translations lose the same role), but our rubric
  says "equally bad = tie", so the judges answer tie. The probe and the rubric conflict; we report it as is.
- After the final retry, 14 Gemma pairs on direct vs through English (3 on direct vs fine-tuned, 4 on fine-tuned vs LSTM) still had an unusable answer
  and count as review (`failed_answers` in each `summary.json`).
- The results tables name the second voter `Serhat` (the sheet slot); the votes are Akif's.
