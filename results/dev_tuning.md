# Dev Hyperparameter Selection (FLORES-200 dev, 997 sentences, uz→tr)

| beams | D1 chrF | P1 chrF | average chrF |
|---:|---:|---:|---:|
| 1 | 46.37 | 46.95 | 46.66 |
| 4 | 48.18 | 48.69 | 48.44 |
| 5 | 48.28 | 48.71 | 48.50 |

Selected: beams=4 (same for P1 and D1; beam search with 4 beams, the same for both routes). Beams=4 was adopted based on the required constraints, and all reported devtest results were obtained using beams=4.
The selection was made without consulting the devtest set.
The settings were not retuned for the tr→uz direction; the same value was used.

Model: facebook/nllb-200-distilled-600M, GPU: Tesla T4