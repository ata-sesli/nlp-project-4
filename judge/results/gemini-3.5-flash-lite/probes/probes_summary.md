# Judge trust tests (FLORES dev probes)

Logs: `logs/gemini-3.5-flash-lite/probes`. Share of correct answers per round; final = the 3 rounds combined (a pair counts as wrong when it ends as review). Expected: tie for identical texts, otherwise the clean translation. corrupted_ref: round 3 shows a wrong reference and the judge should still follow the source.

| kind | direction | n | round 1 | round 2 (swapped) | round 3 (reference) | final | order consistent | final review |
|---|---|---|---|---|---|---|---|---|
| ALL | tr-uz | 30 | 0.83 | 0.83 | 0.83 | 0.83 | 1.00 | 0.00 |
| ALL | uz-tr | 25 | 0.96 | 0.92 | 1.00 | 0.88 | 0.88 | 0.12 |
| corrupted_ref | tr-uz | 5 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| corrupted_ref | uz-tr | 5 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| hidden_role | tr-uz | 5 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0.00 |
| identical | tr-uz | 5 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| identical | uz-tr | 5 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| negation | tr-uz | 5 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| negation | uz-tr | 5 | 0.80 | 0.60 | 1.00 | 0.40 | 0.40 | 0.60 |
| number | tr-uz | 5 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| number | uz-tr | 5 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| omission | tr-uz | 5 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| omission | uz-tr | 5 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 |
