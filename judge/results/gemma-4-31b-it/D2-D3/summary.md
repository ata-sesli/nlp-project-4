# LLM judge results: gemma-4-31b-it

Prompt version `74423394a54a`, rounds [1, 2, 3], logs `logs/gemma-4-31b-it/D2-D3`.

Net preference = (first system wins - second system wins) / pairs; > 0 favours the first system. Share of wins = first system's wins / (wins of both). 95% intervals: bootstrap over articles (URL), 2000 resamples. Coverage = decided (A, B or tie) / pairs.

| comparison | direction | pairs | identical | 1st wins | 2nd wins | ties | review | coverage | net preference [95% CI] | 1st share of wins [95% CI] | order consistent | reference conflicts | order errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D2 vs D3 | tr-uz | 200 | 0 | 194 | 2 | 0 | 4 | 0.98 | 0.960 [0.916, 0.990] | 0.990 [0.974, 1.000] | 0.98 | 1 | 3 |
| D2 vs D3 | uz-tr | 200 | 0 | 193 | 1 | 0 | 6 | 0.97 | 0.960 [0.927, 0.985] | 0.995 [0.984, 1.000] | 0.97 | 1 | 5 |

## Kept every critical fact (binary pass, judge's round 3 notes)

| comparison | direction | system | pairs | share kept all | 95% CI |
|---|---|---|---|---|---|
| D2 vs D3 | tr-uz | D2 | 200 | 0.410 | [0.345, 0.476] |
| D2 vs D3 | tr-uz | D3 | 200 | 0.005 | [0.000, 0.016] |
| D2 vs D3 | uz-tr | D2 | 199 | 0.487 | [0.419, 0.556] |
| D2 vs D3 | uz-tr | D3 | 199 | 0.015 | [0.000, 0.035] |

10 pairs need a human look: `review_queue.tsv`.
