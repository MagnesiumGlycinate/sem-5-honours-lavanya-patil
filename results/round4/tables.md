### (A) theoremqa_theorems, all 76 queries: shape control (Qwen3.5-4B, T=0, structured outputs, --run_seed 0, iteration 20)

| run | tree | what it is | nDCG@10 | Recall@100 | nDCG@10 − B [95% CI] | Recall@100 − B [95% CI] | LLM calls | parse failures | prompt tokens | generated tokens | wall time (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B | top-down-redesc | A's topology and leaf-parents, A's placement (B descriptions) | 40.69 | 65.84 | — | — | 2964 | 8 (0.3%) | 15,990,653 | 1,899,135 | 146 |
| F | kmupper-tdleaves | A's leaf-parents, k-means upper levels, regular depth-5 shape | 35.49 | 51.80 | -5.20 [-10.68, -0.40]* | -14.04 [-23.46, -4.61]* | 2963 | 14 (0.5%) | 9,999,026 | 1,591,552 | 105 |
| G-cen | g-cen | A's topology and leaf-parents, placement by k-means on leaf-parent centroids | 41.27 | 61.89 | +0.58 [-4.37, +5.68] | -3.95 [-13.38, +5.04] | 2964 | 20 (0.7%) | 15,749,954 | 1,904,358 | 144 |
| G-desc | g-desc | A's topology and leaf-parents, placement by k-means on B leaf-parent description embeddings | 29.09 | 45.44 | -11.60 [-20.09, -3.88]* | -20.39 [-31.14, -9.76]* | 2963 | 12 (0.4%) | 15,215,736 | 1,902,164 | 140 |

`*` = 95% CI excludes 0 (paired bootstrap over queries, seed 0, 10,000 resamples). B and F are the round-2/3 runs.

### (A) Contrasts (LLM walker, paired 95% CI, second minus first)

| what changes | runs | nDCG@10 diff [95% CI] | Recall@100 diff [95% CI] |
|---|---|---|---|
| placement by k-means, A's shape kept (grouping at fixed shape) | G-cen − B | +0.58 [-4.37, +5.68] | -3.95 [-13.38, +5.04] |
| shape, with a k-means top: A's irregular shape vs F's regular depth-5 shape | G-cen − F | +5.78 [-1.11, +12.80] | +10.09 [+1.21, +19.19]* |
| clustering vectors: description embeddings vs centroids | G-desc − G-cen | -12.18 [-20.87, -4.10]* | -16.45 [-27.30, -5.92]* |

### (A) Trees: structure (Part 1) and embedding walker (Part 2), theoremqa_theorems, all queries

| tree | nodes | leaf-parents | max depth | median d1 subtrees | median LCA depth | oracle gold share N=5 / 10 / 20 | walker desc nDCG@10 (− B [95% CI]) | walker centroid nDCG@10 (− B [95% CI]) |
|---|---|---|---|---|---|---|---|---|
| B (top-down-redesc) | 26260 | 2162 | 5 | 1 | 3 | 93.4 / 100.0 / 100.0 | 22.90 | 30.72 |
| F (kmupper-tdleaves) | 27014 | 2162 | 5 | 1 | 4 | 87.4 / 98.7 / 100.0 | 16.83 (-6.08 [-13.37, +1.03]) | 17.65 (-13.07 [-20.04, -6.65]*) |
| G-cen (g-cen) | 26260 | 2162 | 5 | 1 | 3 | 90.7 / 100.0 / 100.0 | 14.38 (-8.52 [-15.54, -2.14]*) | 24.75 (-5.97 [-10.79, -1.76]*) |
| G-desc (g-desc) | 26260 | 2162 | 5 | 1 | 3 | 89.4 / 100.0 / 100.0 | 10.60 (-12.30 [-19.17, -6.34]*) | 20.07 (-10.65 [-17.39, -4.42]*) |

### (A) Wrong turns (definition as in round 2)

| run | tree | wrong turn at depth 1 | wrong turn at depth 2 | wrong turn at depth 3 | wrong turn at depth 4 | no wrong turn (all gold leaf-parents opened) | reached ≥1 gold leaf-parent | wrong turn but reached some gold |
|---|---|---|---|---|---|---|---|---|
| B | top-down-redesc | 2 (3%), nDCG@10 0.0 | 6 (8%), nDCG@10 0.0 | 9 (12%), nDCG@10 13.6 | 0 (0%) | 59 (78%), nDCG@10 50.3 | 62 / 76 | 3 |
| F | kmupper-tdleaves | 2 (3%), nDCG@10 0.0 | 9 (12%), nDCG@10 0.0 | 7 (9%), nDCG@10 0.0 | 10 (13%), nDCG@10 0.0 | 48 (63%), nDCG@10 56.2 | 48 / 76 | 0 |
| Gcen | g-cen | 3 (4%), nDCG@10 0.0 | 9 (12%), nDCG@10 0.0 | 5 (7%), nDCG@10 0.0 | 5 (7%), nDCG@10 8.8 | 54 (71%), nDCG@10 57.3 | 59 / 76 | 5 |
| Gdesc | g-desc | 7 (9%), nDCG@10 0.0 | 11 (14%), nDCG@10 0.0 | 16 (21%), nDCG@10 6.8 | 5 (7%), nDCG@10 17.0 | 37 (49%), nDCG@10 54.5 | 43 / 76 | 6 |


### (A) Build cost: Figure 13 descriptions for the upper nodes only (leaf-parent descriptions reused from B)

| tree | upper nodes described | LLM calls | fallback to short prompt | failed | prompt tokens | generated tokens | GPU-hours |
|---|---|---|---|---|---|---|---|
| G-cen | 258 | 258 | 0 | 0 | 551,459 | 381,788 | 0.24 |
| G-desc | 258 | 261 | 1 | 0 | 554,912 | 399,634 | 0.32 |

Placement (CPU, 15 s for both): share of leaf-parent pairs under the same depth-1 node in A that stay together: G-cen 47%, G-desc 43%; leaf-parents at the same depth as in A: 78% / 76%. Documents per depth 3 / 4 / 5: A 1,139 / 20,588 / 2,112, G-cen 655 / 20,477 / 2,707, G-desc 661 / 20,558 / 2,620.

### (B) biology, all 103 queries: released bottom-up vs hybrid (round-2 protocol: Qwen3.5-4B, T=0, structured outputs)

| run | tree | seed | nDCG@10 | Recall@100 | − hybrid seed 0: nDCG@10 [95% CI] | Recall@100 [95% CI] | LLM calls | parse failures | prompt tokens | generated tokens | wall time (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| HY | hybrid | 0 | 59.76 | 76.53 | — | — | 4017 | 23 (0.6%) | 13,987,845 | 2,441,424 | 152 |
| BU | bottom-up | 0 | 59.60 | 78.71 | -0.16 [-4.65, +4.33] | +2.18 [-3.17, +7.65] | 4017 | 10 (0.2%) | 12,456,985 | 2,417,515 | 134 |
| HY2 | hybrid | 1 | 56.97 | 74.69 | -2.78 [-6.62, +0.79] | -1.84 [-6.34, +2.56] | 4017 | 33 (0.8%) | 13,951,642 | 2,436,891 | 149 |

Seed-1 rule (NEXT.md, fixed before the runs): bottom-up − hybrid = -0.16 [-4.65, +4.33] → seed-1 run **yes** (yes if |difference| < 4 nDCG@10, or the CI excludes 0 with its nearest bound within 1 point of 0).

Context: Part 3 (T=1, unconstrained JSON, first 50 queries): bottom-up 55.81, hybrid 59.39; paper Table 2, Qwen3.5-4B: 53.3; embedding walker bottom-up desc / centroid 16.96 / 14.71; embedding walker hybrid desc / centroid 17.58 / 13.56.

### (B) robotics, all 101 queries: released bottom-up vs hybrid (round-2 protocol: Qwen3.5-4B, T=0, structured outputs)

| run | tree | seed | nDCG@10 | Recall@100 | − hybrid seed 0: nDCG@10 [95% CI] | Recall@100 [95% CI] | LLM calls | parse failures | prompt tokens | generated tokens | wall time (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| HY | hybrid | 0 | 37.07 | 56.15 | — | — | 3939 | 39 (1.0%) | 12,478,523 | 2,705,733 | 242 |
| BU | bottom-up | 0 | 37.81 | 62.63 | +0.74 [-5.67, +7.10] | +6.48 [-1.84, +15.02] | 3939 | 68 (1.7%) | 13,319,849 | 2,447,559 | 182 |
| HY2 | hybrid | 1 | 36.32 | 60.28 | -0.75 [-7.27, +5.79] | +4.13 [-2.52, +10.86] | 3938 | 30 (0.8%) | 12,394,031 | 2,684,356 | 244 |

Seed-1 rule (NEXT.md, fixed before the runs): bottom-up − hybrid = +0.74 [-5.67, +7.10] → seed-1 run **yes** (yes if |difference| < 4 nDCG@10, or the CI excludes 0 with its nearest bound within 1 point of 0).

Context: Part 3 (T=1, unconstrained JSON, first 50 queries): bottom-up 35.53, hybrid 29.52; paper Table 2, Qwen3.5-4B: 31.8; embedding walker bottom-up desc / centroid 16.15 / 14.09; embedding walker hybrid desc / centroid 15.17 / 16.20.
