# Dev Hyperparameter Selection (FLORES-200 dev, 997 sentences, uz→tr)

| beams | D1 chrF | P1 chrF | average chrF |
|---:|---:|---:|---:|
| 1 | 46.37 | 46.95 | 46.66 |
| 4 | 48.18 | 48.69 | 48.44 |
| 5 | 48.28 | 48.71 | 48.50 |

Selected: beams=5 (same for P1 and D1). The selection was made without consulting the devtest set.
The settings were not retuned for the tr→uz direction; the same value was used.

Model: facebook/nllb-200-distilled-600M, GPU: Tesla T4