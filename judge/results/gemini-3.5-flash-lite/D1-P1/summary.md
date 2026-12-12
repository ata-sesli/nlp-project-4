# LLM judge results: gemini-3.5-flash-lite

Prompt version `74423394a54a`, rounds [1, 2, 3], logs `logs/gemini-3.5-flash-lite/D1-P1`.

Net preference = (first system wins - second system wins) / pairs; > 0 favours the first system. Share of wins = first system's wins / (wins of both). 95% intervals: bootstrap over articles (URL), 2000 resamples. Coverage = decided (A, B or tie) / pairs.

| comparison | direction | pairs | identical | 1st wins | 2nd wins | ties | review | coverage | net preference [95% CI] | 1st share of wins [95% CI] | order consistent | reference conflicts | order errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D1 vs P1 | tr-uz | 100 | 1 | 39 | 26 | 5 | 30 | 0.70 | 0.130 [-0.030, 0.284] | 0.600 [0.476, 0.721] | 0.80 | 7 | 20 |
| D1 vs P1 | uz-tr | 100 | 0 | 27 | 31 | 3 | 39 | 0.61 | -0.040 [-0.202, 0.113] | 0.466 [0.323, 0.600] | 0.74 | 11 | 26 |

## Kept every critical fact (binary pass, judge's round 3 notes)

| comparison | direction | system | pairs | share kept all | 95% CI |
|---|---|---|---|---|---|
| D1 vs P1 | tr-uz | D1 | 99 | 0.293 | [0.206, 0.380] |
| D1 vs P1 | tr-uz | P1 | 99 | 0.242 | [0.162, 0.333] |
| D1 vs P1 | uz-tr | D1 | 100 | 0.350 | [0.265, 0.446] |
| D1 vs P1 | uz-tr | P1 | 100 | 0.320 | [0.230, 0.415] |

69 pairs need a human look: `review_queue.tsv`.
