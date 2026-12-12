# LLM judge results: gemma-4-31b-it

Prompt version `74423394a54a`, rounds [1, 2, 3], logs `logs/gemma-4-31b-it/D1-D2`.

Net preference = (first system wins - second system wins) / pairs; > 0 favours the first system. Share of wins = first system's wins / (wins of both). 95% intervals: bootstrap over articles (URL), 2000 resamples. Coverage = decided (A, B or tie) / pairs.

| comparison | direction | pairs | identical | 1st wins | 2nd wins | ties | review | coverage | net preference [95% CI] | 1st share of wins [95% CI] | order consistent | reference conflicts | order errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D1 vs D2 | tr-uz | 200 | 2 | 52 | 108 | 8 | 32 | 0.84 | -0.280 [-0.395, -0.166] | 0.325 [0.256, 0.397] | 0.90 | 13 | 19 |
| D1 vs D2 | uz-tr | 200 | 4 | 56 | 93 | 14 | 37 | 0.81 | -0.185 [-0.302, -0.066] | 0.376 [0.295, 0.455] | 0.87 | 12 | 25 |

## Kept every critical fact (binary pass, judge's round 3 notes)

| comparison | direction | system | pairs | share kept all | 95% CI |
|---|---|---|---|---|---|
| D1 vs D2 | tr-uz | D1 | 198 | 0.182 | [0.130, 0.237] |
| D1 vs D2 | tr-uz | D2 | 198 | 0.303 | [0.240, 0.371] |
| D1 vs D2 | uz-tr | D1 | 195 | 0.205 | [0.150, 0.265] |
| D1 vs D2 | uz-tr | D2 | 195 | 0.338 | [0.269, 0.401] |

69 pairs need a human look: `review_queue.tsv`.
