# LLM judge results: gemma-4-31b-it

Prompt version `74423394a54a`, rounds [1, 2, 3], logs `logs/gemma-4-31b-it/D1-P1`.

Net preference = (first system wins - second system wins) / pairs; > 0 favours the first system. Share of wins = first system's wins / (wins of both). 95% intervals: bootstrap over articles (URL), 2000 resamples. Coverage = decided (A, B or tie) / pairs.

| comparison | direction | pairs | identical | 1st wins | 2nd wins | ties | review | coverage | net preference [95% CI] | 1st share of wins [95% CI] | order consistent | reference conflicts | order errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D1 vs P1 | tr-uz | 200 | 3 | 98 | 68 | 4 | 30 | 0.85 | 0.150 [0.030, 0.266] | 0.590 [0.518, 0.660] | 0.90 | 11 | 19 |
| D1 vs P1 | uz-tr | 200 | 1 | 76 | 79 | 6 | 39 | 0.81 | -0.015 [-0.140, 0.117] | 0.490 [0.409, 0.575] | 0.87 | 13 | 26 |

## Kept every critical fact (binary pass, judge's round 3 notes)

| comparison | direction | system | pairs | share kept all | 95% CI |
|---|---|---|---|---|---|
| D1 vs P1 | tr-uz | D1 | 197 | 0.218 | [0.163, 0.277] |
| D1 vs P1 | tr-uz | P1 | 197 | 0.183 | [0.135, 0.235] |
| D1 vs P1 | uz-tr | D1 | 195 | 0.236 | [0.176, 0.300] |
| D1 vs P1 | uz-tr | P1 | 195 | 0.221 | [0.163, 0.281] |

69 pairs need a human look: `review_queue.tsv`.
