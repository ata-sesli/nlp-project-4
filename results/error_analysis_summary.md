Error analysis: 36 FLORES-200 devtest sentences, uz → tr (hand labels, `results/error_analysis.tsv`)

| Error type | P1 (pivot) | D1 (direct) |
|---|---:|---:|
| negation | 1 | 0 |
| gender | 0 | 0 |
| siz/sen | 0 | 0 |
| suffix | 5 | 3 |
| omission | 14 | 7 |
| hallucination | 3 | 3 |
| wrong_language | 0 | 0 |
| proper_noun | 3 | 6 |
| other | 9 | 20 |
| sentences with at least one error | 25 | 27 |

The sentences were chosen by the sentence-level chrF gap between P1 and D1, by low chrF and by the language check, so the counts show which errors occur in these sentences, not how often they occur in the test set.
