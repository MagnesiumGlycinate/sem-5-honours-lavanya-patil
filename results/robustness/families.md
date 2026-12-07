### Family X: LLM walker on the released tree vs no-tree baselines, all queries (6 comparisons)

| comparison | what | metric | diff [95% CI] | loss ruled out beyond | p | p Holm | label |
|---|---|---|---|---|---|---|---|
| biology LLM walker (HY) − flat dense (Qwen3-Embedding-0.6B) | LLM walker on the released tree vs a no-tree baseline, all queries | nDCG@10 | +46.81 [+38.99, +54.51] | 0.0 | 0.0001 | 0.0006 | **established** |
| biology LLM walker (HY) − flat dense (Qwen3-Embedding-0.6B) | LLM walker on the released tree vs a no-tree baseline, all queries | Recall@100 | +33.25 [+24.70, +41.92] | 0.0 | 0.0001 | 0.0006 | **established** |
| biology LLM walker (HY) − BM25 (Pyserini BoW) | LLM walker on the released tree vs a no-tree baseline, all queries | nDCG@10 | +41.31 [+32.77, +49.53] | 0.0 | 0.0001 | 0.0006 | **established** |
| biology LLM walker (HY) − BM25 (Pyserini BoW) | LLM walker on the released tree vs a no-tree baseline, all queries | Recall@100 | +34.44 [+24.07, +44.55] | 0.0 | 0.0001 | 0.0006 | **established** |
| robotics LLM walker (HY) − flat dense (Qwen3-Embedding-0.6B) | LLM walker on the released tree vs a no-tree baseline, all queries | nDCG@10 | +24.69 [+17.59, +32.33] | 0.0 | 0.0001 | 0.0006 | **established** |
| robotics LLM walker (HY) − flat dense (Qwen3-Embedding-0.6B) | LLM walker on the released tree vs a no-tree baseline, all queries | Recall@100 | +21.92 [+12.17, +31.44] | 0.0 | 0.0002 | 0.0006 | **established** |
| robotics LLM walker (HY) − BM25 (Pyserini BoW) | LLM walker on the released tree vs a no-tree baseline, all queries | nDCG@10 | +26.15 [+18.58, +34.12] | 0.0 | 0.0001 | 0.0006 | **established** |
| robotics LLM walker (HY) − BM25 (Pyserini BoW) | LLM walker on the released tree vs a no-tree baseline, all queries | Recall@100 | +19.04 [+7.82, +29.94] | 0.0 | 0.0010 | 0.0020 | **established** |
| theoremqa_theorems LLM walker (A) − flat dense (Qwen3-Embedding-0.6B) | LLM walker on the released tree vs a no-tree baseline, all queries | nDCG@10 | +7.19 [-0.33, +14.76] | 0.0 | 0.0670 | 0.0670 | **suggestive** |
| theoremqa_theorems LLM walker (A) − flat dense (Qwen3-Embedding-0.6B) | LLM walker on the released tree vs a no-tree baseline, all queries | Recall@100 | +3.21 [-6.11, +12.75] | 4.6 | 0.5183 | 0.5183 | **no difference, bounded** |
| theoremqa_theorems LLM walker (A) − BM25 (Pyserini BoW) | LLM walker on the released tree vs a no-tree baseline, all queries | nDCG@10 | +36.84 [+29.01, +44.95] | 0.0 | 0.0001 | 0.0006 | **established** |
| theoremqa_theorems LLM walker (A) − BM25 (Pyserini BoW) | LLM walker on the released tree vs a no-tree baseline, all queries | Recall@100 | +51.00 [+40.48, +60.98] | 0.0 | 0.0001 | 0.0006 | **established** |

### Family E: embedding walkers, iteration 20 (21 comparisons)

| comparison | what | metric | diff [95% CI] | loss ruled out beyond | p | p Holm | label |
|---|---|---|---|---|---|---|---|
| biology bottom-up − placebo (centroid) | coherent vs shuffled leaves | nDCG@10 | +13.85 [+9.33, +18.69] | 0.0 | 0.0001 | 0.0021 | **established** |
| biology bottom-up − placebo (centroid) | coherent vs shuffled leaves | Recall@100 | +47.64 [+38.53, +56.52] | 0.0 | 0.0001 | 0.0021 | **established** |
| biology hybrid − placebo (centroid) | coherent vs shuffled leaves | nDCG@10 | +12.70 [+8.04, +17.77] | 0.0 | 0.0001 | 0.0021 | **established** |
| biology hybrid − placebo (centroid) | coherent vs shuffled leaves | Recall@100 | +38.92 [+29.93, +47.74] | 0.0 | 0.0001 | 0.0021 | **established** |
| robotics bottom-up − placebo (centroid) | coherent vs shuffled leaves | nDCG@10 | +13.48 [+8.20, +19.15] | 0.0 | 0.0001 | 0.0021 | **established** |
| robotics bottom-up − placebo (centroid) | coherent vs shuffled leaves | Recall@100 | +39.16 [+30.01, +48.20] | 0.0 | 0.0001 | 0.0021 | **established** |
| robotics hybrid − placebo (centroid) | coherent vs shuffled leaves | nDCG@10 | +15.59 [+9.83, +21.82] | 0.0 | 0.0001 | 0.0021 | **established** |
| robotics hybrid − placebo (centroid) | coherent vs shuffled leaves | Recall@100 | +38.55 [+29.66, +47.51] | 0.0 | 0.0001 | 0.0021 | **established** |
| theoremqa_theorems top-down − placebo (centroid) | coherent vs shuffled leaves | nDCG@10 | +28.08 [+20.32, +36.20] | 0.0 | 0.0001 | 0.0021 | **established** |
| theoremqa_theorems top-down − placebo (centroid) | coherent vs shuffled leaves | Recall@100 | +49.78 [+40.24, +59.32] | 0.0 | 0.0001 | 0.0021 | **established** |
| theoremqa_theorems top-down-after-dynamic-updates − placebo (centroid) | coherent vs shuffled leaves | nDCG@10 | +28.12 [+20.53, +36.22] | 0.0 | 0.0001 | 0.0021 | **established** |
| theoremqa_theorems top-down-after-dynamic-updates − placebo (centroid) | coherent vs shuffled leaves | Recall@100 | +53.84 [+43.75, +63.71] | 0.0 | 0.0001 | 0.0021 | **established** |
| theoremqa_theorems top-down: desc − centroid | node vector: description embedding vs centroid | nDCG@10 | -8.61 [-16.87, -1.05] | 15.5 | 0.0345 | 0.3450 | **suggestive** |
| theoremqa_theorems top-down: desc − centroid | node vector: description embedding vs centroid | Recall@100 | -13.55 [-24.01, -3.62] | 22.4 | 0.0108 | 0.1080 | **suggestive** |
| theoremqa_theorems top-down-after-dynamic-updates: desc − centroid | node vector: description embedding vs centroid | nDCG@10 | -9.52 [-17.39, -2.29] | 16.2 | 0.0132 | 0.1584 | **suggestive** |
| theoremqa_theorems top-down-after-dynamic-updates: desc − centroid | node vector: description embedding vs centroid | Recall@100 | -16.29 [-25.85, -7.30] | 24.3 | 0.0007 | 0.0084 | **established** |
| biology hybrid − bottom-up (desc) | released tree pair | nDCG@10 | +0.62 [-2.89, +3.88] | 2.3 | 0.7326 | 1.0000 | **no difference, bounded** |
| biology hybrid − bottom-up (desc) | released tree pair | Recall@100 | -3.52 [-11.24, +3.98] | 10.0 | 0.3738 | 1.0000 | **no difference, bounded** |
| biology hybrid − bottom-up (centroid) | released tree pair | nDCG@10 | -1.15 [-3.79, +1.61] | 3.3 | 0.4321 | 1.0000 | **no difference, bounded** |
| biology hybrid − bottom-up (centroid) | released tree pair | Recall@100 | -8.72 [-16.26, -0.94] | 15.0 | 0.0299 | 0.2392 | **suggestive** |
| robotics hybrid − bottom-up (desc) | released tree pair | nDCG@10 | -0.98 [-3.23, +0.91] | 2.9 | 0.3946 | 1.0000 | **no difference, bounded** |
| robotics hybrid − bottom-up (desc) | released tree pair | Recall@100 | +1.75 [-6.59, +9.74] | 5.3 | 0.6768 | 1.0000 | **no difference, bounded** |
| robotics hybrid − bottom-up (centroid) | released tree pair | nDCG@10 | +2.12 [-1.71, +6.33] | 1.1 | 0.3215 | 1.0000 | **no difference, bounded** |
| robotics hybrid − bottom-up (centroid) | released tree pair | Recall@100 | -0.61 [-8.25, +6.94] | 7.1 | 0.8777 | 1.0000 | **no difference, bounded** |
| theoremqa_theorems top-down-after-dynamic-updates − top-down (desc) | released tree pair | nDCG@10 | -0.87 [-2.93, +1.00] | 2.6 | 0.4006 | 1.0000 | **no difference, bounded** |
| theoremqa_theorems top-down-after-dynamic-updates − top-down (desc) | released tree pair | Recall@100 | +1.32 [-3.95, +6.14] | 3.1 | 0.6900 | 1.0000 | **no difference, bounded** |
| theoremqa_theorems top-down-after-dynamic-updates − top-down (centroid) | released tree pair | nDCG@10 | +0.03 [-2.20, +2.40] | 1.8 | 0.9831 | 1.0000 | **no difference, bounded** |
| theoremqa_theorems top-down-after-dynamic-updates − top-down (centroid) | released tree pair | Recall@100 | +4.06 [-1.32, +9.43] | 0.2 | 0.1621 | 1.0000 | **no difference, bounded** |
| theoremqa_theorems B − A (desc) | Qwen3.5-4B vs released descriptions | nDCG@10 | +0.80 [-5.75, +7.66] | 4.6 | 0.8154 | 1.0000 | **no difference, bounded** |
| theoremqa_theorems B − A (desc) | Qwen3.5-4B vs released descriptions | Recall@100 | -1.21 [-10.42, +8.22] | 8.9 | 0.8057 | 1.0000 | **no difference, bounded** |
| theoremqa_theorems C − A (desc) | k-means tree vs released tree | nDCG@10 | -7.38 [-13.99, -1.30] | 12.8 | 0.0238 | 0.2618 | **suggestive** |
| theoremqa_theorems C − A (desc) | k-means tree vs released tree | Recall@100 | -14.58 [-23.79, -5.48] | 22.5 | 0.0021 | 0.0231 | **established** |
| theoremqa_theorems C − A (centroid) | k-means tree vs released tree | nDCG@10 | -12.55 [-19.84, -5.48] | 18.7 | 0.0013 | 0.0169 | **established** |
| theoremqa_theorems C − A (centroid) | k-means tree vs released tree | Recall@100 | -18.42 [-27.85, -9.21] | 26.4 | 0.0001 | 0.0021 | **established** |
| theoremqa_theorems H − B (desc) | k-means everywhere, A's shape | nDCG@10 | -2.98 [-10.24, +4.21] | 8.9 | 0.4226 | 1.0000 | **no difference, bounded** |
| theoremqa_theorems H − B (desc) | k-means everywhere, A's shape | Recall@100 | -8.60 [-19.45, +2.93] | 17.9 | 0.1456 | 1.0000 | **no difference, bounded** |
| theoremqa_theorems H − B (centroid) | k-means everywhere, A's shape | nDCG@10 | -5.93 [-13.21, +0.83] | 12.0 | 0.0914 | 0.8225 | **suggestive** |
| theoremqa_theorems H − B (centroid) | k-means everywhere, A's shape | Recall@100 | -13.82 [-24.34, -3.18] | 22.7 | 0.0129 | 0.1161 | **suggestive** |
| theoremqa_theorems R − B (desc) | random placement, A's shape | nDCG@10 | -20.27 [-27.94, -13.21] | 26.6 | 0.0001 | 0.0021 | **established** |
| theoremqa_theorems R − B (desc) | random placement, A's shape | Recall@100 | -35.03 [-44.39, -25.75] | 42.9 | 0.0001 | 0.0021 | **established** |
| theoremqa_theorems R − B (centroid) | random placement, A's shape | nDCG@10 | -24.59 [-33.20, -16.58] | 31.8 | 0.0001 | 0.0021 | **established** |
| theoremqa_theorems R − B (centroid) | random placement, A's shape | Recall@100 | -45.07 [-55.04, -35.20] | 53.5 | 0.0001 | 0.0021 | **established** |

### Family P: released trees on biology and robotics, LLM walker, all queries (4 comparisons)

| comparison | what | metric | diff [95% CI] | loss ruled out beyond | p | p Holm | label |
|---|---|---|---|---|---|---|---|
| biology BU − HY | released bottom-up − hybrid | nDCG@10 | -0.16 [-4.65, +4.33] | 3.9 | 0.9454 | 1.0000 | **no difference, bounded** |
| biology BU − HY | released bottom-up − hybrid | Recall@100 | +2.18 [-3.17, +7.65] | 2.3 | 0.4438 | 0.8875 | **no difference, bounded** |
| biology HY2 − HY | hybrid, run seed 1 − seed 0 (noise) | nDCG@10 | -2.78 [-6.62, +0.79] | 6.0 | 0.1425 | 0.5699 | **no difference, bounded** |
| biology HY2 − HY | hybrid, run seed 1 − seed 0 (noise) | Recall@100 | -1.84 [-6.34, +2.56] | 5.6 | 0.4507 | 0.8875 | **no difference, bounded** |
| robotics BU − HY | released bottom-up − hybrid | nDCG@10 | +0.74 [-5.67, +7.10] | 4.7 | 0.8241 | 1.0000 | **no difference, bounded** |
| robotics BU − HY | released bottom-up − hybrid | Recall@100 | +6.48 [-1.84, +15.02] | 0.7 | 0.1404 | 0.5615 | **no difference, bounded** |
| robotics HY2 − HY | hybrid, run seed 1 − seed 0 (noise) | nDCG@10 | -0.75 [-7.27, +5.79] | 6.3 | 0.8279 | 1.0000 | **no difference, bounded** |
| robotics HY2 − HY | hybrid, run seed 1 − seed 0 (noise) | Recall@100 | +4.13 [-2.52, +10.86] | 1.5 | 0.2382 | 0.7145 | **no difference, bounded** |

### Family Q: our all-query means vs the paper's Table 2 (Qwen3.5-4B; the paper's value treated as a constant) (6 comparisons)

| comparison | what | metric | diff [95% CI] | loss ruled out beyond | p | p Holm | label |
|---|---|---|---|---|---|---|---|
| biology HY − paper (53.3) | our mean minus the paper's Table 2 value (treated as a constant) | nDCG@10 | +6.46 [-1.25, +13.76] | 0.0 | 0.0946 | 0.5675 | **suggestive** |
| biology BU − paper (53.3) | our mean minus the paper's Table 2 value (treated as a constant) | nDCG@10 | +6.30 [-1.24, +13.82] | 0.0 | 0.1014 | 0.5675 | **no difference, bounded** |
| biology HY2 − paper (53.3) | our mean minus the paper's Table 2 value (treated as a constant) | nDCG@10 | +3.67 [-3.95, +11.10] | 2.7 | 0.3504 | 0.5675 | **no difference, bounded** |
| robotics HY − paper (31.8) | our mean minus the paper's Table 2 value (treated as a constant) | nDCG@10 | +5.27 [-2.33, +13.33] | 1.2 | 0.1838 | 0.5675 | **no difference, bounded** |
| robotics BU − paper (31.8) | our mean minus the paper's Table 2 value (treated as a constant) | nDCG@10 | +6.01 [-1.60, +14.03] | 0.5 | 0.1278 | 0.5675 | **no difference, bounded** |
| robotics HY2 − paper (31.8) | our mean minus the paper's Table 2 value (treated as a constant) | nDCG@10 | +4.52 [-2.98, +12.36] | 1.9 | 0.2498 | 0.5675 | **no difference, bounded** |

### Family R6: round 6, biology, LLM walker, all 103 queries (6 comparisons)

| comparison | what | metric | diff [95% CI] | loss ruled out beyond | p | p Holm | label |
|---|---|---|---|---|---|---|---|
| G-cen-bio − B-bio | placement: k-means on centroids vs HY's, HY's shape | nDCG@10 | -7.64 [-14.45, -0.95] | 13.4 | 0.0301 | 0.1204 | **suggestive** |
| G-cen-bio − B-bio | placement: k-means on centroids vs HY's, HY's shape | Recall@100 | -12.75 [-20.99, -4.58] | 19.6 | 0.0021 | 0.0084 | **established** |
| R-bio − G-cen-bio | random vs k-means placement, HY's shape | nDCG@10 | -20.21 [-29.36, -10.90] | 27.8 | 0.0002 | 0.0010 | **established** |
| R-bio − G-cen-bio | random vs k-means placement, HY's shape | Recall@100 | -29.50 [-39.69, -19.16] | 38.2 | 0.0001 | 0.0006 | **established** |
| R-bio − B-bio | random vs HY's placement, HY's shape | nDCG@10 | -27.84 [-36.30, -19.34] | 35.1 | 0.0001 | 0.0006 | **established** |
| R-bio − B-bio | random vs HY's placement, HY's shape | Recall@100 | -42.25 [-51.33, -32.93] | 49.9 | 0.0001 | 0.0006 | **established** |
| G-cen-bio − F-bio | shape: HY's vs regular, both k-means on centroids | nDCG@10 | -1.70 [-8.40, +4.88] | 7.3 | 0.6210 | 0.6210 | **no difference, bounded** |
| G-cen-bio − F-bio | shape: HY's vs regular, both k-means on centroids | Recall@100 | -1.83 [-10.31, +6.83] | 9.0 | 0.6845 | 1.0000 | **no difference, bounded** |
| F-bio − B-bio | regular shape with k-means placement vs reference | nDCG@10 | -5.94 [-11.60, -0.27] | 10.7 | 0.0400 | 0.1204 | **suggestive** |
| F-bio − B-bio | regular shape with k-means placement vs reference | Recall@100 | -10.93 [-18.28, -3.74] | 17.1 | 0.0040 | 0.0120 | **established** |
| B-bio − HY | upper descriptions: Qwen3.5-4B vs released | nDCG@10 | -3.50 [-8.10, +0.94] | 7.3 | 0.1335 | 0.2670 | **no difference, bounded** |
| B-bio − HY | upper descriptions: Qwen3.5-4B vs released | Recall@100 | -0.90 [-7.18, +5.05] | 6.1 | 0.7802 | 1.0000 | **no difference, bounded** |

### Family E6: round 6, biology, embedding walkers vs B-bio (6 comparisons)

| comparison | what | metric | diff [95% CI] | loss ruled out beyond | p | p Holm | label |
|---|---|---|---|---|---|---|---|
| biology G-cen-bio − B-bio (desc) | embedding walker, round-6 tree vs reference | nDCG@10 | -4.63 [-9.07, -0.42] | 8.4 | 0.0357 | 0.1428 | **suggestive** |
| biology G-cen-bio − B-bio (desc) | embedding walker, round-6 tree vs reference | Recall@100 | -14.57 [-22.92, -6.25] | 21.6 | 0.0006 | 0.0024 | **established** |
| biology G-cen-bio − B-bio (centroid) | embedding walker, round-6 tree vs reference | nDCG@10 | +1.96 [-1.65, +5.61] | 1.1 | 0.3094 | 0.9281 | **no difference, bounded** |
| biology G-cen-bio − B-bio (centroid) | embedding walker, round-6 tree vs reference | Recall@100 | -3.04 [-11.12, +4.76] | 9.9 | 0.4744 | 0.4744 | **no difference, bounded** |
| biology R-bio − B-bio (desc) | embedding walker, round-6 tree vs reference | nDCG@10 | -12.69 [-17.91, -7.87] | 17.0 | 0.0001 | 0.0006 | **established** |
| biology R-bio − B-bio (desc) | embedding walker, round-6 tree vs reference | Recall@100 | -36.01 [-44.97, -26.77] | 43.5 | 0.0001 | 0.0006 | **established** |
| biology R-bio − B-bio (centroid) | embedding walker, round-6 tree vs reference | nDCG@10 | -7.42 [-11.99, -3.18] | 11.3 | 0.0011 | 0.0055 | **established** |
| biology R-bio − B-bio (centroid) | embedding walker, round-6 tree vs reference | Recall@100 | -29.26 [-37.73, -20.96] | 36.4 | 0.0001 | 0.0006 | **established** |
| biology F-bio − B-bio (desc) | embedding walker, round-6 tree vs reference | nDCG@10 | +0.67 [-1.66, +3.06] | 1.3 | 0.5854 | 0.9281 | **no difference, bounded** |
| biology F-bio − B-bio (desc) | embedding walker, round-6 tree vs reference | Recall@100 | -10.26 [-17.53, -3.11] | 16.4 | 0.0059 | 0.0177 | **established** |
| biology F-bio − B-bio (centroid) | embedding walker, round-6 tree vs reference | nDCG@10 | +1.42 [-1.45, +4.55] | 1.0 | 0.3769 | 0.9281 | **no difference, bounded** |
| biology F-bio − B-bio (centroid) | embedding walker, round-6 tree vs reference | Recall@100 | -6.17 [-14.50, +1.83] | 13.1 | 0.1449 | 0.2898 | **no difference, bounded** |

### Family W: ThT wrong turns at depth 1 vs B (exact McNemar) (7 comparisons)

| comparison | queries with a depth-1 wrong turn (tree / B) | discordant (tree only / B only) | p | p Holm | label |
|---|---|---|---|---|---|
| C − B: queries with a wrong turn at depth 1 | 17 / 2 | 16 / 1 | 0.00027 | 0.00165 | **established** |
| C5 − B: queries with a wrong turn at depth 1 | 8 / 2 | 8 / 2 | 0.10938 | 0.54688 | **suggestive** |
| F − B: queries with a wrong turn at depth 1 | 2 / 2 | 2 / 2 | 1.00000 | 1.00000 | **no difference, bounded (excess > 3.0 of 76 queries ruled out)** |
| G-cen − B: queries with a wrong turn at depth 1 | 3 / 2 | 3 / 2 | 1.00000 | 1.00000 | **no difference, bounded (excess > 5.0 of 76 queries ruled out)** |
| G-desc − B: queries with a wrong turn at depth 1 | 7 / 2 | 6 / 1 | 0.12500 | 0.54688 | **suggestive** |
| H − B: queries with a wrong turn at depth 1 | 5 / 2 | 4 / 1 | 0.37500 | 1.00000 | **no difference, bounded (excess > 7.0 of 76 queries ruled out)** |
| R − B: queries with a wrong turn at depth 1 | 18 / 2 | 16 / 0 | 0.00003 | 0.00021 | **established** |

### Family W6: round 6, biology wrong turns at depth 1 vs B-bio (exact McNemar) (3 comparisons)

| comparison | queries with a depth-1 wrong turn (tree / B) | discordant (tree only / B only) | p | p Holm | label |
|---|---|---|---|---|---|
| G-cen-bio − B-bio: queries with a wrong turn at depth 1 | 4 / 5 | 3 / 4 | 1.00000 | 1.00000 | **no difference, bounded (excess > 3.0 of 103 queries ruled out)** |
| R-bio − B-bio: queries with a wrong turn at depth 1 | 29 / 5 | 28 / 4 | 0.00002 | 0.00006 | **established** |
| F-bio − B-bio: queries with a wrong turn at depth 1 | 3 / 5 | 2 / 4 | 0.68750 | 1.00000 | **no difference, bounded (excess > 2.0 of 103 queries ruled out)** |
