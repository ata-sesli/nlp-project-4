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
- **Second judge:** Gemini 3.5 Flash-Lite on the 100 human items per direction of D1 vs P1, so there are two
  judges to compare with the humans and with each other.
- Default temperature. Identical translations count as a tie without a call.
- Other judges for a council (different companies) use the same code: `PROVIDER = "cerebras"`, `"groq"` or
  `"mistral"` with that provider's key.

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
weekly GPU hours D3 needs). Internet **on**. Each step after `freeze` needs the last version's output as input
(Add Input → Notebook Output). The `pairs` step reads the system outputs from this repository's `outputs/`.

| `STEP` | Settings | What happens |
|---|---|---|
| `freeze` | | Downloads FLORES-200, freezes the items. Commit `judge/frozen/items.json` at once |
| `facts`, then `probes` | main judge | Fact lists for the 200 items; trust tests on FLORES-200 dev |
| `probes`, then `facts` | second judge | `MODEL = "gemini-3.5-flash-lite"`, `ONLY_HUMAN = True` (small probe set) |
| `pairs` | `COMPARISON = "D1:P1"` | Builds the A/B pairs, seals the key, makes the two review sheets |
| `judge` | D1:P1, both judges | The three rounds |
| `votes` | D1:P1 | The two filled sheets as a private dataset (same file names), added as input |
| `score` | D1:P1, both judges | Opens the key; refuses before the votes are in |
| `pairs`, `judge`, `score` | D1:D2, then D2:D3 | Main judge only |

After each step, download `to_commit.zip` (its folders match this repository, under `judge/`) and
`flores_text_locked.zip` (keep it private).

## Limits to state in the report

- Nobody on the team speaks Uzbek. The reviewers are Turkish speakers who vote with the professional FLORES-200
  reference and the English original shown; tr→uz is the weaker side.
- On the free tier, Google may use what we send to improve its products
  ([Gemini API terms](https://ai.google.dev/gemini-api/terms)). A paid key avoids this; the team has no budget.
- FLORES-200 sentences were translated from English, which may favour the pivot route.
