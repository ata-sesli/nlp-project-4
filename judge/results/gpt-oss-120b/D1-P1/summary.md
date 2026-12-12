# LLM judge results: gpt-oss-120b

Prompt version `74423394a54a`, rounds [1, 2, 3], logs `logs/gpt-oss-120b/D1-P1`.

Net preference = (first system wins - second system wins) / pairs; > 0 favours the first system. Share of wins = first system's wins / (wins of both). 95% intervals: bootstrap over articles (URL), 2000 resamples. Coverage = decided (A, B or tie) / pairs.

| comparison | direction | pairs | identical | 1st wins | 2nd wins | ties | review | coverage | net preference [95% CI] | 1st share of wins [95% CI] | order consistent | reference conflicts | order errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D1 vs P1 | tr-uz | 100 | 1 | 29 | 24 | 8 | 39 | 0.61 | 0.050 [-0.098, 0.202] | 0.547 [0.407, 0.689] | 0.76 | 15 | 24 |
| D1 vs P1 | uz-tr | 100 | 0 | 29 | 27 | 9 | 35 | 0.65 | 0.020 [-0.131, 0.170] | 0.518 [0.385, 0.651] | 0.75 | 10 | 25 |

## Kept every critical fact (binary pass, judge's round 3 notes)

| comparison | direction | system | pairs | share kept all | 95% CI |
|---|---|---|---|---|---|
| D1 vs P1 | tr-uz | D1 | 99 | 0.222 | [0.144, 0.304] |
| D1 vs P1 | tr-uz | P1 | 99 | 0.263 | [0.180, 0.354] |
| D1 vs P1 | uz-tr | D1 | 100 | 0.280 | [0.198, 0.371] |
| D1 vs P1 | uz-tr | P1 | 100 | 0.270 | [0.184, 0.362] |

74 pairs need a human look: `review_queue.tsv`.
