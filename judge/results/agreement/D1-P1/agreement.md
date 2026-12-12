# Agreement: D1 vs P1

Identical pairs left out. Kappa (4 labels) uses A, B, tie and review; kappa (decided) only items both raters decided. 95% intervals: bootstrap over articles, 2000 resamples.

## uz-tr

| rater 1 | rater 2 | items | agreement | kappa (4 labels) [95% CI] | items both decided | kappa (decided) [95% CI] |
|---|---|---|---|---|---|---|
| Enes | Serhat | 99 | 0.57 | 0.342 [0.204, 0.480] | 98 | 0.346 [0.210, 0.488] |
| Enes | Abdurakhmon | 0 | n/a | n/a n/a | 0 | n/a n/a |
| Enes | gemini-3.5-flash-lite | 100 | 0.41 | 0.252 [0.168, 0.336] | 61 | 0.466 [0.297, 0.633] |
| Enes | gemma-4-31b-it | 100 | 0.53 | 0.339 [0.239, 0.437] | 83 | 0.441 [0.313, 0.572] |
| Enes | gpt-oss-120b | 100 | 0.45 | 0.291 [0.197, 0.385] | 65 | 0.516 [0.357, 0.665] |
| Enes | majority | 100 | 0.49 | 0.329 [0.235, 0.424] | 69 | 0.544 [0.399, 0.690] |
| Serhat | Abdurakhmon | 0 | n/a | n/a n/a | 0 | n/a n/a |
| Serhat | gemini-3.5-flash-lite | 99 | 0.42 | 0.239 [0.142, 0.338] | 61 | 0.462 [0.280, 0.637] |
| Serhat | gemma-4-31b-it | 99 | 0.54 | 0.305 [0.194, 0.426] | 81 | 0.416 [0.271, 0.559] |
| Serhat | gpt-oss-120b | 99 | 0.49 | 0.325 [0.215, 0.440] | 64 | 0.584 [0.400, 0.750] |
| Serhat | majority | 99 | 0.49 | 0.304 [0.197, 0.413] | 68 | 0.503 [0.326, 0.672] |
| Abdurakhmon | gemini-3.5-flash-lite | 0 | n/a | n/a n/a | 0 | n/a n/a |
| Abdurakhmon | gemma-4-31b-it | 0 | n/a | n/a n/a | 0 | n/a n/a |
| Abdurakhmon | gpt-oss-120b | 0 | n/a | n/a n/a | 0 | n/a n/a |
| Abdurakhmon | majority | 0 | n/a | n/a n/a | 0 | n/a n/a |
| gemini-3.5-flash-lite | gemma-4-31b-it | 100 | 0.54 | 0.341 [0.220, 0.461] | 50 | 0.922 [0.800, 1.000] |
| gemini-3.5-flash-lite | gpt-oss-120b | 100 | 0.54 | 0.345 [0.204, 0.481] | 43 | 0.765 [0.586, 0.915] |
| gemini-3.5-flash-lite | majority | 100 | 0.75 | 0.638 [0.517, 0.751] | 53 | 0.966 [0.887, 1.000] |
| gemma-4-31b-it | gpt-oss-120b | 100 | 0.56 | 0.383 [0.263, 0.500] | 54 | 0.865 [0.731, 0.966] |
| gemma-4-31b-it | majority | 100 | 0.78 | 0.678 [0.554, 0.784] | 65 | 1.000 [1.000, 1.000] |
| gpt-oss-120b | majority | 100 | 0.77 | 0.673 [0.556, 0.783] | 57 | 0.908 [0.807, 1.000] |

With the human as the reference:

| human | judge | items the human decided | coverage | agrees/decided | correct/all |
|---|---|---|---|---|---|
| Enes | gemini-3.5-flash-lite | 100 | 0.61 | 0.67 | 0.41 |
| Enes | gemma-4-31b-it | 100 | 0.83 | 0.64 | 0.53 |
| Enes | gpt-oss-120b | 100 | 0.65 | 0.69 | 0.45 |
| Enes | majority | 100 | 0.69 | 0.71 | 0.49 |
| Serhat | gemini-3.5-flash-lite | 98 | 0.62 | 0.67 | 0.42 |
| Serhat | gemma-4-31b-it | 98 | 0.83 | 0.65 | 0.54 |
| Serhat | gpt-oss-120b | 98 | 0.65 | 0.75 | 0.49 |
| Serhat | majority | 98 | 0.69 | 0.71 | 0.49 |

Confusion matrices (rows = rater 1, columns = rater 2, order A, B, tie, review):

- Enes vs Serhat: [[21, 6, 7, 0], [6, 27, 3, 0], [8, 12, 8, 1], [0, 0, 0, 0]]
- Enes vs Abdurakhmon: [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
- Enes vs gemini-3.5-flash-lite: [[20, 5, 0, 9], [5, 18, 0, 13], [7, 3, 3, 17], [0, 0, 0, 0]]
- Enes vs gemma-4-31b-it: [[24, 5, 0, 5], [3, 27, 0, 6], [14, 8, 2, 6], [0, 0, 0, 0]]
- Enes vs gpt-oss-120b: [[15, 5, 1, 13], [1, 24, 2, 9], [5, 6, 6, 13], [0, 0, 0, 0]]
- Enes vs majority: [[21, 4, 0, 9], [2, 24, 0, 10], [7, 7, 4, 12], [0, 0, 0, 0]]
- Serhat vs Abdurakhmon: [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
- Serhat vs gemini-3.5-flash-lite: [[17, 3, 0, 15], [9, 21, 0, 15], [6, 2, 3, 7], [0, 0, 0, 1]]
- Serhat vs gemma-4-31b-it: [[22, 8, 0, 5], [8, 29, 0, 8], [9, 3, 2, 4], [1, 0, 0, 0]]
- Serhat vs gpt-oss-120b: [[15, 7, 1, 12], [4, 26, 1, 14], [1, 2, 7, 8], [0, 0, 0, 1]]
- Serhat vs majority: [[18, 7, 0, 10], [6, 26, 0, 13], [5, 2, 4, 7], [0, 0, 0, 1]]
- Abdurakhmon vs gemini-3.5-flash-lite: [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
- Abdurakhmon vs gemma-4-31b-it: [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
- Abdurakhmon vs gpt-oss-120b: [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
- Abdurakhmon vs majority: [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
- gemini-3.5-flash-lite vs gemma-4-31b-it: [[26, 1, 0, 5], [1, 21, 0, 4], [0, 0, 1, 2], [14, 18, 1, 6]]
- gemini-3.5-flash-lite vs gpt-oss-120b: [[17, 3, 3, 9], [0, 17, 0, 9], [0, 0, 3, 0], [4, 15, 3, 17]]
- gemini-3.5-flash-lite vs majority: [[27, 1, 0, 4], [0, 22, 0, 4], [0, 0, 3, 0], [3, 12, 1, 23]]
- gemma-4-31b-it vs gpt-oss-120b: [[19, 1, 3, 18], [0, 29, 0, 11], [0, 0, 2, 0], [2, 5, 4, 6]]
- gemma-4-31b-it vs majority: [[29, 0, 0, 12], [0, 34, 0, 6], [0, 0, 2, 0], [1, 1, 2, 13]]
- gpt-oss-120b vs majority: [[20, 0, 0, 1], [0, 30, 0, 5], [3, 0, 4, 2], [7, 5, 0, 23]]

## tr-uz

| rater 1 | rater 2 | items | agreement | kappa (4 labels) [95% CI] | items both decided | kappa (decided) [95% CI] |
|---|---|---|---|---|---|---|
| Enes | Serhat | 0 | n/a | n/a n/a | 0 | n/a n/a |
| Enes | Abdurakhmon | 0 | n/a | n/a n/a | 0 | n/a n/a |
| Enes | gemini-3.5-flash-lite | 0 | n/a | n/a n/a | 0 | n/a n/a |
| Enes | gemma-4-31b-it | 0 | n/a | n/a n/a | 0 | n/a n/a |
| Enes | gpt-oss-120b | 0 | n/a | n/a n/a | 0 | n/a n/a |
| Enes | majority | 0 | n/a | n/a n/a | 0 | n/a n/a |
| Serhat | Abdurakhmon | 0 | n/a | n/a n/a | 0 | n/a n/a |
| Serhat | gemini-3.5-flash-lite | 0 | n/a | n/a n/a | 0 | n/a n/a |
| Serhat | gemma-4-31b-it | 0 | n/a | n/a n/a | 0 | n/a n/a |
| Serhat | gpt-oss-120b | 0 | n/a | n/a n/a | 0 | n/a n/a |
| Serhat | majority | 0 | n/a | n/a n/a | 0 | n/a n/a |
| Abdurakhmon | gemini-3.5-flash-lite | 99 | 0.35 | 0.083 [-0.043, 0.208] | 57 | 0.290 [0.077, 0.492] |
| Abdurakhmon | gemma-4-31b-it | 99 | 0.46 | 0.186 [0.057, 0.311] | 74 | 0.246 [0.056, 0.426] |
| Abdurakhmon | gpt-oss-120b | 99 | 0.36 | 0.133 [0.017, 0.249] | 51 | 0.344 [0.102, 0.560] |
| Abdurakhmon | majority | 99 | 0.37 | 0.115 [-0.001, 0.240] | 56 | 0.253 [0.013, 0.467] |
| gemini-3.5-flash-lite | gemma-4-31b-it | 99 | 0.60 | 0.404 [0.280, 0.529] | 59 | 0.868 [0.723, 0.968] |
| gemini-3.5-flash-lite | gpt-oss-120b | 99 | 0.57 | 0.381 [0.246, 0.521] | 47 | 0.704 [0.508, 0.867] |
| gemini-3.5-flash-lite | majority | 99 | 0.81 | 0.720 [0.610, 0.820] | 58 | 0.968 [0.895, 1.000] |
| gemma-4-31b-it | gpt-oss-120b | 99 | 0.54 | 0.351 [0.229, 0.481] | 54 | 0.698 [0.527, 0.866] |
| gemma-4-31b-it | majority | 99 | 0.76 | 0.644 [0.519, 0.761] | 63 | 1.000 [1.000, 1.000] |
| gpt-oss-120b | majority | 99 | 0.73 | 0.606 [0.476, 0.729] | 51 | 0.858 [0.717, 0.965] |

With the human as the reference:

| human | judge | items the human decided | coverage | agrees/decided | correct/all |
|---|---|---|---|---|---|
| Abdurakhmon | gemini-3.5-flash-lite | 85 | 0.67 | 0.58 | 0.39 |
| Abdurakhmon | gemma-4-31b-it | 85 | 0.87 | 0.58 | 0.51 |
| Abdurakhmon | gpt-oss-120b | 85 | 0.60 | 0.61 | 0.36 |
| Abdurakhmon | majority | 85 | 0.66 | 0.57 | 0.38 |

Confusion matrices (rows = rater 1, columns = rater 2, order A, B, tie, review):

- Enes vs Serhat: [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
- Enes vs Abdurakhmon: [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
- Enes vs gemini-3.5-flash-lite: [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
- Enes vs gemma-4-31b-it: [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
- Enes vs gpt-oss-120b: [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
- Enes vs majority: [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
- Serhat vs Abdurakhmon: [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
- Serhat vs gemini-3.5-flash-lite: [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
- Serhat vs gemma-4-31b-it: [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
- Serhat vs gpt-oss-120b: [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
- Serhat vs majority: [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
- Abdurakhmon vs gemini-3.5-flash-lite: [[15, 8, 1, 16], [8, 16, 0, 11], [3, 4, 2, 1], [6, 5, 1, 2]]
- Abdurakhmon vs gemma-4-31b-it: [[20, 16, 0, 4], [9, 22, 0, 4], [4, 2, 1, 3], [9, 2, 0, 3]]
- Abdurakhmon vs gpt-oss-120b: [[15, 9, 0, 16], [7, 12, 3, 13], [0, 1, 4, 5], [6, 3, 0, 5]]
- Abdurakhmon vs majority: [[14, 10, 0, 16], [9, 16, 0, 10], [3, 2, 2, 3], [7, 2, 0, 5]]
- gemini-3.5-flash-lite vs gemma-4-31b-it: [[29, 2, 0, 1], [2, 25, 0, 6], [0, 0, 1, 3], [11, 15, 0, 4]]
- gemini-3.5-flash-lite vs gpt-oss-120b: [[20, 2, 0, 10], [2, 17, 3, 11], [1, 0, 2, 1], [5, 6, 2, 17]]
- gemini-3.5-flash-lite vs majority: [[29, 0, 0, 3], [1, 26, 0, 6], [0, 0, 2, 2], [3, 4, 0, 23]]
- gemma-4-31b-it vs gpt-oss-120b: [[24, 3, 1, 14], [2, 20, 3, 17], [0, 0, 1, 0], [2, 2, 2, 8]]
- gemma-4-31b-it vs majority: [[33, 0, 0, 9], [0, 29, 0, 13], [0, 0, 1, 0], [0, 1, 1, 12]]
- gpt-oss-120b vs majority: [[24, 0, 0, 4], [2, 21, 0, 2], [0, 2, 2, 3], [7, 7, 0, 25]]

