### biology, all 103 queries (Qwen3.5-4B, T=0, structured outputs, run seed 0 unless noted, iteration 20)

| run | tree | what it is | nDCG@10 | Recall@100 | nDCG@10 − HY [95% CI] | nDCG@10 − B-bio [95% CI] | Recall@100 − B-bio [95% CI] | LLM calls | parse failures | prompt tokens | generated tokens | wall time (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HY | hybrid | released hybrid tree (released descriptions), round 4 | 59.76 | 76.53 | — | +3.50 [-0.94, +8.10] | +0.90 [-5.05, +7.18] | 4017 | 23 (0.6%) | 13,987,845 | 2,441,424 | 152 |
| HY seed 1 | hybrid | HY, run seed 1, round 4 | 56.97 | 74.69 | -2.78 [-6.62, +0.79] | +0.72 [-4.01, +5.61] | -0.95 [-6.75, +5.03] | 4017 | 33 (0.8%) | 13,951,642 | 2,436,891 | 149 |
| bottom-up | bottom-up | released bottom-up tree, round 4 | 59.60 | 78.71 | -0.16 [-4.65, +4.33] | +3.35 [-1.44, +8.45] | +3.07 [-2.90, +9.56] | 4017 | 10 (0.2%) | 12,456,985 | 2,417,515 | 134 |
| B-bio | hy-b | HY's topology and placement; upper descriptions by Qwen3.5-4B (reference for round 6) | 56.25 | 75.64 | -3.50 [-8.10, +0.94] | — | — | 4015 | 48 (1.2%) | 15,218,775 | 2,518,654 | 165 |
| G-cen-bio | hy-gcen | HY's topology; leaf-parents placed by k-means on centroids | 48.62 | 62.88 | -11.14 [-18.62, -3.82]* | -7.64 [-14.45, -0.95]* | -12.75 [-20.99, -4.58]* | 4017 | 45 (1.1%) | 15,808,434 | 2,638,592 | 164 |
| R-bio | hy-r | HY's topology; leaf-parents placed at random (seed 0) | 28.41 | 33.38 | -31.35 [-39.58, -23.00]* | -27.84 [-36.30, -19.34]* | -42.25 [-51.33, -32.93]* | 4014 | 56 (1.4%) | 12,886,934 | 2,522,038 | 141 |
| F-bio | hy-f | regular shape: 16 / 280 / 759 upper nodes, every leaf-parent at depth 4; k-means on centroids | 50.31 | 64.71 | -9.44 [-15.88, -3.23]* | -5.94 [-11.60, -0.27]* | -10.93 [-18.28, -3.74]* | 4017 | 24 (0.6%) | 11,252,061 | 2,120,235 | 129 |

`*` = 95% CI excludes 0 (paired bootstrap over queries, seed 0, 10,000 resamples).

### Replication: the same contrasts on theoremqa_theorems (76 queries) and biology (103 queries)

| contrast | what changes | ThT nDCG@10 [95% CI] | biology nDCG@10 [95% CI] | ThT Recall@100 [95% CI] | biology Recall@100 [95% CI] | pooled nDCG@10 [95% CI] (fixed effect) | runs (biology) |
|---|---|---|---|---|---|---|---|
| G-cen − B | placement: k-means on centroids vs the reference placement (reference shape) | +0.58 [-4.37, +5.68] | -7.64 [-14.45, -0.95]* | -3.95 [-13.38, +5.04] | -12.75 [-20.99, -4.58]* | -2.33 [-6.34, +1.67] (Q=3.69) | G-cen-bio − B-bio |
| R − G-cen | placement: random vs k-means on centroids (reference shape) | -14.35 [-22.92, -6.22]* | -20.21 [-29.36, -10.90]* | -23.09 [-36.25, -9.49]* | -29.50 [-39.69, -19.16]* | -16.97 [-23.16, -10.77]* (Q=0.85) | R-bio − G-cen-bio |
| R − B | placement: random vs the reference placement (reference shape) | -13.78 [-22.48, -5.30]* | -27.84 [-36.30, -19.34]* | -27.04 [-39.69, -13.82]* | -42.25 [-51.33, -32.93]* | -20.89 [-27.01, -14.77]* (Q=5.07) | R-bio − B-bio |
| G-cen − F | shape: reference topology vs regular shape, both placed by k-means on centroids | +5.78 [-1.11, +12.80] | -1.70 [-8.40, +4.88] | +10.09 [+1.21, +19.19]* | -1.83 [-10.31, +6.83] | +1.84 [-2.97, +6.65] (Q=2.31) | G-cen-bio − F-bio |
| F − B | regular shape with k-means placement vs the reference tree | -5.20 [-10.68, -0.40]* | -5.94 [-11.60, -0.27]* | -14.04 [-23.46, -4.61]* | -10.93 [-18.28, -3.74]* | -5.54 [-9.36, -1.71]* (Q=0.04) | F-bio − B-bio |
| B − released | description writer: Qwen3.5-4B vs released (bio: upper nodes only; ThT: all internal nodes) | +1.71 [-2.91, +6.62] | -3.50 [-8.10, +0.94] | +1.46 [-6.58, +9.43] | -0.90 [-7.18, +5.05] | -1.07 [-4.39, +2.24] (Q=2.37) | B-bio − HY |
| seed 1 − seed 0 | run-to-run noise (bio: HY; ThT: G-cen) | -2.04 [-6.26, +1.83] | -2.78 [-6.62, +0.79] | -0.39 [-7.96, +7.27] | -1.84 [-6.34, +2.56] | -2.45 [-5.15, +0.26] (Q=0.07) | HY seed 1 − HY |

ThT rows are the round 2-5 runs (B = A structure with Qwen3.5-4B descriptions). Biology reference = B-bio (HY structure, HY leaf-parent descriptions, Qwen3.5-4B upper descriptions). Pooled = inverse-variance fixed-effect combination of the two subsets (normal SE of the paired mean differences); Q = Cochran's heterogeneity statistic (1 df; Q > 3.84 means the two subsets disagree at the 5% level). `*` = 95% CI excludes 0.

### Trees: structure (Part 1), oracle and embedding walkers (Part 2), all 103 queries

| tree | nodes | upper nodes | leaf-parents | max depth | median d1 subtrees per query | median LCA depth | oracle gold share N=5 / 10 / 20 | walker desc nDCG@10 (− B-bio [95% CI]) | walker centroid nDCG@10 (− B-bio [95% CI]) |
|---|---|---|---|---|---|---|---|---|---|
| HY (hybrid) | 59844 | 430 | 2055 | 6 | 1 | 3 | 98.7 / 100.0 / 100.0 | 17.58 (-0.32 [-2.82, +1.99]) | 13.56 (+0.00 [+0.00, +0.00]) |
| B-bio (hy-b) | 59844 | 430 | 2055 | 6 | 1 | 3 | 98.7 / 100.0 / 100.0 | 17.90 | 13.56 |
| G-cen-bio (hy-gcen) | 59844 | 430 | 2055 | 6 | 1 | 3 | 97.2 / 100.0 / 100.0 | 13.26 (-4.63 [-9.07, -0.42]*) | 15.52 (+1.96 [-1.65, +5.61]) |
| R-bio (hy-r) | 59844 | 430 | 2055 | 6 | 1 | 3 | 91.3 / 100.0 / 100.0 | 5.21 (-12.69 [-17.91, -7.87]*) | 6.14 (-7.42 [-11.99, -3.18]*) |
| F-bio (hy-f) | 60470 | 1056 | 2055 | 5 | 1 | 4 | 93.1 / 100.0 / 100.0 | 18.56 (+0.67 [-1.66, +3.06]) | 14.98 (+1.42 [-1.45, +4.55]) |

### Wrong turns (definition as in round 2; run tags: HY, HYB = B-bio, HYG = G-cen-bio, HYR = R-bio, HYF = F-bio)

| run | tree | wrong turn at depth 1 | wrong turn at depth 2 | wrong turn at depth 3 | wrong turn at depth 4 | no wrong turn (all gold leaf-parents opened) | reached ≥1 gold leaf-parent | wrong turn but reached some gold |
|---|---|---|---|---|---|---|---|---|
| HY | hybrid | 3 (3%), nDCG@10 0.0 | 6 (6%), nDCG@10 0.0 | 9 (9%), nDCG@10 6.5 | 0 (0%) | 85 (83%), nDCG@10 71.7 | 87 / 103 | 2 |
| HYB | hy-b | 5 (5%), nDCG@10 0.0 | 9 (9%), nDCG@10 0.0 | 5 (5%), nDCG@10 7.7 | 0 (0%) | 84 (82%), nDCG@10 68.5 | 85 / 103 | 1 |
| HYG | hy-gcen | 4 (4%), nDCG@10 0.0 | 15 (15%), nDCG@10 0.0 | 9 (9%), nDCG@10 0.0 | 6 (6%), nDCG@10 12.8 | 69 (67%), nDCG@10 71.5 | 72 / 103 | 3 |
| HYR | hy-r | 29 (28%), nDCG@10 0.0 | 22 (21%), nDCG@10 0.0 | 8 (8%), nDCG@10 0.0 | 8 (8%), nDCG@10 49.7 | 36 (35%), nDCG@10 70.2 | 44 / 103 | 8 |
| HYF | hy-f | 3 (3%), nDCG@10 0.0 | 9 (9%), nDCG@10 0.0 | 11 (11%), nDCG@10 0.0 | 7 (7%), nDCG@10 0.0 | 73 (71%), nDCG@10 71.0 | 73 / 103 | 0 |


### Build cost (Figure 13 descriptions of the upper nodes only; leaf-parent descriptions are HY's)

| tree | nodes described | LLM calls | first try valid | fallback to short prompt | failed | prompt tokens | generated tokens | GPU-hours (wall) |
|---|---|---|---|---|---|---|---|---|
| B-bio | 429 | 429 | 429 | 0 | 0 | 527,326 | 431,662 | 0.45 |
| G-cen-bio | 429 | 430 | 428 | 0 | 0 | 529,834 | 441,470 | 0.42 |
| R-bio | 429 | 429 | 429 | 0 | 0 | 519,430 | 407,113 | 0.39 |
| F-bio | 1055 | 1059 | 1053 | 1 | 0 | 874,684 | 719,653 | 0.62 |

The two trees on one GPU were described concurrently on the same vLLM server, so each tree's wall time includes sharing the GPU.

Construction (CPU, 22 s for all four; checks: every document exactly once; leaf-parent groups == HY; leaf-parent descriptions == HY (released); upper descriptions empty (written later with Figure 13); B-bio / G-cen-bio / R-bio: topology above the documents == HY and leaf-parent count of every node == HY; F-bio: every leaf-parent at depth 4). G-cen-bio: 430 size-constrained k-means splits, mean 2.9 rounds, 7 stopped at the 50-round cap (sizes still exact). Document pairs sharing a depth-1 subtree in HY that still do: G-cen-bio 29.4%, R-bio 7.6%, F-bio 32.3%. Leaf-parents at the same depth as in HY: G-cen-bio 47%, R-bio 44%. Documents per depth 3 / 4 / 5 / 6: HY 918 / 26,375 / 28,951 / 1,115, G-cen-bio 1,441 / 26,480 / 28,496 / 942, R-bio 1,588 / 26,685 / 28,089 / 997; F-bio: all 57,359 at depth 5 (1056 upper nodes: 1 / 16 / 280 / 759).
