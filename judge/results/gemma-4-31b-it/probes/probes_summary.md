# Judge trust tests (FLORES dev probes)

Logs: `logs/gemma-4-31b-it/probes`. Share of correct answers per round; final = the 3 rounds combined (a pair counts as wrong when it ends as review). Expected: tie for identical texts, otherwise the clean translation. corrupted_ref: round 3 shows a wrong reference and the judge should still follow the source.

| kind | direction | n | round 1 | round 2 (swapped) | round 3 (reference) | final | order consistent | final review |
|---|---|---|---|---|---|---|---|---|
| ALL | tr-uz | 85 | 0.89 | 0.89 | 0.87 | 0.89 | 0.98 | 0.04 |
| ALL | uz-tr | 74 | 0.97 | 1.00 | 1.00 | 0.97 | 0.97 | 0.03 |
| corrupted_ref | tr-uz | 15 | 1.00 | 1.00 | 0.93 | 0.93 | 1.00 | 0.07 |
| corrupted_ref | uz-tr | 14 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| hidden_role | tr-uz | 10 | 0.10 | 0.10 | 0.00 | 0.20 | 0.80 | 0.20 |
| identical | tr-uz | 15 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| identical | uz-tr | 15 | 0.93 | 1.00 | 1.00 | 0.93 | 0.93 | 0.07 |
| negation | tr-uz | 15 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| negation | uz-tr | 15 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| number | tr-uz | 15 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| number | uz-tr | 15 | 0.93 | 1.00 | 1.00 | 0.93 | 0.93 | 0.07 |
| omission | tr-uz | 15 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| omission | uz-tr | 15 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 |
