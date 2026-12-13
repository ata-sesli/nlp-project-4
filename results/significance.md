Paired bootstrap resampling (1000 samples, seed 12345), FLORES-200 devtest. Δ = second system minus first. p < 0.05 is marked with *.

| Direction | Comparison | Metric | First | Second | Δ | p |
|---|---|---|---:|---:|---:|---:|
| uz → tr | P1 vs D1 | BLEU | 14.90 | 13.97 | -0.93 | 0.006* |
| uz → tr | P1 vs D1 | chrF | 48.32 | 47.85 | -0.47 | 0.047* |
| uz → tr | P1 vs P2 | BLEU | 14.90 | 0.56 | -14.34 | 0.001* |
| uz → tr | P1 vs P2 | chrF | 48.32 | 18.10 | -30.22 | 0.001* |
| uz → tr | L1-P vs L1-D | BLEU | 18.38 | 18.31 | -0.07 | 0.340 |
| uz → tr | L1-P vs L1-D | chrF | 53.34 | 52.87 | -0.47 | 0.024* |
| uz → tr | M2M-P vs M2M-D | BLEU | 0.89 | 0.64 | -0.25 | 0.001* |
| uz → tr | M2M-P vs M2M-D | chrF | 15.02 | 13.75 | -1.27 | 0.001* |
| uz → tr | D1 vs D2 | BLEU | 13.97 | 15.11 | +1.14 | 0.001* |
| uz → tr | D1 vs D2 | chrF | 47.85 | 48.83 | +0.98 | 0.001* |
| uz → tr | D2 vs D3 | BLEU | 15.11 | 5.55 | -9.56 | 0.001* |
| uz → tr | D2 vs D3 | chrF | 48.83 | 35.07 | -13.76 | 0.001* |
| uz → tr | D2 vs M | BLEU | 15.11 | 14.75 | -0.36 | 0.097 |
| uz → tr | D2 vs M | chrF | 48.83 | 48.49 | -0.34 | 0.048* |
| uz → tr | D1 vs M | BLEU | 13.97 | 14.75 | +0.78 | 0.004* |
| uz → tr | D1 vs M | chrF | 47.85 | 48.49 | +0.63 | 0.004* |
| uz → tr | P1 vs D2 | BLEU | 14.90 | 15.11 | +0.20 | 0.213 |
| uz → tr | P1 vs D2 | chrF | 48.32 | 48.83 | +0.51 | 0.040* |
| uz → tr | D2 vs L1-D | BLEU | 15.11 | 18.31 | +3.21 | 0.001* |
| uz → tr | D2 vs L1-D | chrF | 48.83 | 52.87 | +4.04 | 0.001* |
| tr → uz | P1 vs D1 | BLEU | 11.14 | 11.55 | +0.42 | 0.069 |
| tr → uz | P1 vs D1 | chrF | 48.67 | 48.46 | -0.21 | 0.150 |
| tr → uz | P1 vs P2 | BLEU | 11.14 | 2.14 | -9.00 | 0.001* |
| tr → uz | P1 vs P2 | chrF | 48.67 | 27.81 | -20.86 | 0.001* |
| tr → uz | L1-P vs L1-D | BLEU | 14.05 | 13.73 | -0.32 | 0.139 |
| tr → uz | L1-P vs L1-D | chrF | 52.52 | 51.98 | -0.54 | 0.014* |
| tr → uz | M2M-P vs M2M-D | BLEU | 0.64 | 0.61 | -0.03 | 0.208 |
| tr → uz | M2M-P vs M2M-D | chrF | 13.99 | 13.08 | -0.91 | 0.001* |
| tr → uz | D1 vs D2 | BLEU | 11.55 | 13.47 | +1.91 | 0.001* |
| tr → uz | D1 vs D2 | chrF | 48.46 | 50.27 | +1.81 | 0.001* |
| tr → uz | D2 vs D3 | BLEU | 13.47 | 5.47 | -7.99 | 0.001* |
| tr → uz | D2 vs D3 | chrF | 50.27 | 36.45 | -13.82 | 0.001* |
| tr → uz | D2 vs M | BLEU | 13.47 | 12.58 | -0.88 | 0.001* |
| tr → uz | D2 vs M | chrF | 50.27 | 49.78 | -0.48 | 0.020* |
| tr → uz | D1 vs M | BLEU | 11.55 | 12.58 | +1.03 | 0.001* |
| tr → uz | D1 vs M | chrF | 48.46 | 49.78 | +1.33 | 0.001* |
| tr → uz | P1 vs D2 | BLEU | 11.14 | 13.47 | +2.33 | 0.001* |
| tr → uz | P1 vs D2 | chrF | 48.67 | 50.27 | +1.60 | 0.001* |
| tr → uz | D2 vs L1-D | BLEU | 13.47 | 13.73 | +0.26 | 0.188 |
| tr → uz | D2 vs L1-D | chrF | 50.27 | 51.98 | +1.71 | 0.001* |
