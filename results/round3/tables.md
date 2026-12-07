### LLM walker, theoremqa_theorems, all 76 queries (Qwen3.5-4B, temperature 0, structured outputs, --run_seed 0, iteration 20)

| run | tree | upper levels | leaf groups | doc depth | nDCG@10 | Recall@100 | nDCG@10 − B [95% CI] | Recall@100 − B [95% CI] | LLM calls | parse failures | prompt tokens | generated tokens | wall time (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B | top-down-redesc | A | A | A (2-5) | 40.69 | 65.84 | — | — | 2964 | 8 (0.3%) | 15,990,653 | 1,899,135 | 146 |
| C | kmeans | k-means | k-means | 4 | 27.84 | 43.77 | -12.85 [-21.14, -4.88]* | -22.07 [-33.11, -11.03]* | 2963 | 29 (1.0%) | 14,446,531 | 1,886,922 | 139 |
| C5 | kmeans-d5 | k-means | k-means (= C) | 5 | 29.19 | 47.56 | -11.50 [-18.60, -4.95]* | -18.28 [-29.79, -6.66]* | 2963 | 19 (0.6%) | 10,121,564 | 1,718,915 | 122 |
| E | td-kmleaves | A | k-means | A (2-5) | 40.88 | 63.39 | +0.19 [-3.85, +3.93] | -2.44 [-10.84, +5.70] | 2964 | 15 (0.5%) | 16,342,645 | 1,854,178 | 133 |
| F | kmupper-tdleaves | k-means | A | 5 | 35.49 | 51.80 | -5.20 [-10.68, -0.40]* | -14.04 [-23.46, -4.61]* | 2963 | 14 (0.5%) | 9,999,026 | 1,591,552 | 105 |

`*` = 95% CI excludes 0. Paired bootstrap over the 76 queries (seed 0, 10,000 resamples). B and C are the round-2 runs.

### 2×2 contrasts (LLM walker, paired 95% CI, second minus first)

| what changes | runs | nDCG@10 diff [95% CI] | Recall@100 diff [95% CI] |
|---|---|---|---|
| leaf groups, under A upper levels | E − B | +0.19 [-3.85, +3.93] | -2.44 [-10.84, +5.70] |
| leaf groups, under k-means upper levels (depth 5) | C5 − F | -6.30 [-12.64, -0.57]* | -4.24 [-14.36, +5.66] |
| upper levels, with A leaf groups | F − B | -5.20 [-10.68, -0.40]* | -14.04 [-23.46, -4.61]* |
| upper levels, with k-means leaf groups | C5 − E | -11.69 [-19.39, -4.47]* | -15.84 [-25.97, -6.01]* |
| depth 4 → 5, same k-means leaf groups | C5 − C | +1.35 [-6.61, +9.46] | +3.79 [-7.39, +14.65] |

### 2×2 main effects, interaction, and depth (LLM walker, per-query contrasts, paired 95% CI)

| effect | per-query contrast | nDCG@10 [95% CI] | Recall@100 [95% CI] |
|---|---|---|---|
| main effect: upper levels (k-means − A) | [(F + C5) − (B + E)] / 2 | -8.44 [-14.05, -3.32]* | -14.94 [-22.68, -7.17]* |
| main effect: leaf groups (k-means − A) | [(E + C5) − (B + F)] / 2 | -3.06 [-6.86, +0.46] | -3.34 [-10.14, +3.56] |
| interaction: upper × leaf groups | (C5 − F) − (E − B) | -6.49 [-13.92, +0.27] | -1.80 [-13.97, +10.42] |
| depth 4 → 5 (same k-means leaf groups) | C5 − C | +1.35 [-6.61, +9.46] | +3.79 [-7.39, +14.65] |

Reading rule (agreed before the results): C5 − C = +1.35 nDCG@10, under the ~4-point noise level, so the upper-levels main effect is read as an effect of **grouping**.

Shape caveat: F and C5 do not only swap in k-means upper levels; they also change the *shape* of the upper levels. Their upper levels are regular, 22 / 252 / 738 / 2,162 (F) or 2,201 (C5) nodes at depths 1–4 with every document at depth 5, while A's (B, E) are irregular: 22 / 252 nodes at depths 1–2, then leaf-parents at depths 2, 3 and 4 (64 / 1,876 / 222) and documents at depths 3, 4 and 5 (1,139 / 20,588 / 2,112). The depth-3 count 738 is the geometric mean of 252 and 2,162, so F and C5 have ~2.9 children per node at depths 2→3 and 3→4, where A's depth-2 nodes have ~12 children and most of its depth-3 nodes are already leaf-parents. The 'upper levels' main effect therefore mixes how the upper levels group things with their shape and with narrower slates near the bottom.

### Trees B, C, C5, E, F: structure (Part 1) and embedding walker (Part 2), theoremqa_theorems, all queries

| tree | nodes | internal | leaf-parents | max depth | median d1 subtrees | median LCA depth | oracle gold share N=5 / 10 / 20 | walker desc nDCG@10 (− B [95% CI]) | walker centroid nDCG@10 (− B [95% CI]) |
|---|---|---|---|---|---|---|---|---|---|
| B (top-down-redesc) | 26260 | 2421 | 2162 | 5 | 1 | 3 | 93.4 / 100.0 / 100.0 | 22.90 | 30.72 |
| C (kmeans) | 26315 | 2476 | 2201 | 4 | 1 | 3 | 94.0 / 100.0 / 100.0 | 14.73 (-8.18 [-14.99, -1.86]*) | 18.17 (-12.55 [-19.84, -5.48]*) |
| C5 (kmeans-d5) | 27053 | 3214 | 2201 | 5 | 1 | 4 | 88.1 / 100.0 / 100.0 | 5.93 (-16.98 [-24.80, -10.07]*) | 16.98 (-13.73 [-20.28, -7.91]*) |
| E (td-kmleaves) | 26260 | 2421 | 2162 | 5 | 1 | 3 | 93.4 / 100.0 / 100.0 | 29.79 (+6.89 [+0.69, +13.44]*) | 31.09 (+0.37 [-4.04, +4.93]) |
| F (kmupper-tdleaves) | 27014 | 3175 | 2162 | 5 | 1 | 4 | 87.4 / 98.7 / 100.0 | 16.83 (-6.08 [-13.37, +1.03]) | 17.65 (-13.07 [-20.04, -6.65]*) |

### Wrong turns (shallowest depth where the walker opened no node on any gold path; definition in results/round2/wrong_turn.json)

| run | tree | wrong turn at depth 1 | wrong turn at depth 2 | wrong turn at depth 3 | wrong turn at depth 4 | no wrong turn (all gold leaf-parents opened) | reached ≥1 gold leaf-parent | wrong turn but reached some gold |
|---|---|---|---|---|---|---|---|---|
| B | top-down-redesc | 2 (3%), nDCG@10 0.0 | 6 (8%), nDCG@10 0.0 | 9 (12%), nDCG@10 13.6 | 0 (0%) | 59 (78%), nDCG@10 50.3 | 62 / 76 | 3 |
| C | kmeans | 17 (22%), nDCG@10 0.0 | 9 (12%), nDCG@10 0.0 | 6 (8%), nDCG@10 0.0 | 0 (0%) | 44 (58%), nDCG@10 48.1 | 44 / 76 | 0 |
| C5 | kmeans-d5 | 8 (11%), nDCG@10 0.0 | 8 (11%), nDCG@10 0.0 | 10 (13%), nDCG@10 0.0 | 5 (7%), nDCG@10 0.0 | 45 (59%), nDCG@10 49.3 | 45 / 76 | 0 |
| E | td-kmleaves | 2 (3%), nDCG@10 0.0 | 7 (9%), nDCG@10 0.0 | 10 (13%), nDCG@10 12.3 | 0 (0%) | 57 (75%), nDCG@10 52.4 | 60 / 76 | 3 |
| F | kmupper-tdleaves | 2 (3%), nDCG@10 0.0 | 9 (12%), nDCG@10 0.0 | 7 (9%), nDCG@10 0.0 | 10 (13%), nDCG@10 0.0 | 48 (63%), nDCG@10 56.2 | 48 / 76 | 0 |


### Build cost of the node descriptions (Qwen3.5-4B, 1× RTX A4000, Figure 13 prompt)

| tree | internal nodes described | LLM calls | fallback to short prompt | failed | prompt tokens | generated tokens | GPU-hours | per 100K docs (scaled linearly) |
|---|---|---|---|---|---|---|---|---|
| B | 2420 | 2458 | 5 | 0 | 6,127,372 | 3,514,985 | 2.20 | 9.2 GPU-h, 25.7M in / 14.7M out |
| C | 2475 | 2534 | 8 | 0 | 6,227,103 | 3,661,662 | 2.23 | 9.4 GPU-h, 26.1M in / 15.4M out |
| C5 | 3213 | 3267 | 9 | 0 | 6,625,445 | 3,983,537 | 2.33 | 9.8 GPU-h, 27.8M in / 16.7M out |
| E | 2420 | 2462 | 5 | 0 | 6,151,013 | 3,519,081 | 2.24 | 9.4 GPU-h, 25.8M in / 14.8M out |
| F | 3174 | 3230 | 12 | 0 | 6,592,581 | 3,983,691 | 2.46 | 10.3 GPU-h, 27.7M in / 16.7M out |

k-means grouping for E, F, C5: 8 s on CPU in total (C: 17 s). Paper reference: about 6 h per 100K documents for its top-down build.
