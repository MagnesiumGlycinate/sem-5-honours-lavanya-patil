| effect | per-query contrast | nDCG@10 [95% CI] | Recall@100 [95% CI] | label (nDCG@10) | label (Recall@100) | n | runs |
|---|---|---|---|---|---|---|---|
| main effect: upper levels (k-means − A) | (F + C5 − B − E) / 2 | -8.44 [-14.05, -3.32]* | -14.94 [-22.68, -7.17]* | established | established | 76 | B, E, F, C5, C |
| main effect: leaf groups (k-means − A) | (E + C5 − B − F) / 2 | -3.06 [-6.86, +0.46] | -3.34 [-10.14, +3.56] | suggestive | no difference, bounded (loss > 9.2 ruled out) | 76 | B, E, F, C5, C |
| interaction: upper × leaf groups | C5 − F − E + B | -6.49 [-13.92, +0.27] | -1.80 [-13.97, +10.42] | suggestive | no difference, bounded (loss > 12.0 ruled out) | 76 | B, E, F, C5, C |
| depth 4 → 5, same k-means leaf groups | C5 − C | +1.35 [-6.61, +9.46] | +3.79 [-7.39, +14.65] | no difference, bounded (loss > 5.4 ruled out) | no difference, bounded (loss > 5.5 ruled out) | 76 | B, E, F, C5, C |

Per-query contrast vector bootstrapped (paired_diff(zeros, contrast)); identical to results/round3/summary.json (asserted). Caveat (round 3): F and C5 also change the upper-level shape (22/252/738/2,162 nodes per level vs A's irregular shape).
