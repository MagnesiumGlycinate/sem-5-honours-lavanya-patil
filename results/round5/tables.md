### theoremqa_theorems, all 76 queries (Qwen3.5-4B, T=0, structured outputs, iteration 20)

| run | tree | what it is | run seed | nDCG@10 | Recall@100 | nDCG@10 − B [95% CI] | Recall@100 − B [95% CI] | LLM calls | parse failures | prompt tokens | generated tokens | wall time (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B | top-down-redesc | A's topology, groups and placement; Qwen3.5-4B descriptions (reference) | 0 | 40.69 | 65.84 | — | — | 2964 | 8 (0.3%) | 15,990,653 | 1,899,135 | 146 |
| G-cen | g-cen | A's topology and leaf-parent groups; placement by k-means on leaf-parent centroids (seed 0 run) | 0 | 41.27 | 61.89 | +0.58 [-4.37, +5.68] | -3.95 [-13.38, +5.04] | 2964 | 20 (0.7%) | 15,749,954 | 1,904,358 | 144 |
| G-cen2 | g-cen | G-cen, run seed 1 | 1 | 39.22 | 61.50 | -1.47 [-5.53, +2.39] | -4.34 [-14.14, +5.26] | 2964 | 32 (1.1%) | 16,066,249 | 1,964,732 | 157 |
| H | h | A's topology and document count per node; every grouping by k-means on document vectors | 0 | 37.19 | 60.71 | -3.50 [-11.18, +3.71] | -5.12 [-16.34, +6.03] | 2964 | 36 (1.2%) | 17,186,458 | 2,194,320 | 243 |
| R | r | A's topology and leaf-parent groups (B descriptions); random placement, seed 0 | 0 | 26.91 | 38.80 | -13.78 [-22.48, -5.30]* | -27.04 [-39.69, -13.82]* | 2963 | 36 (1.2%) | 12,467,777 | 2,051,596 | 134 |

`*` = 95% CI excludes 0 (paired bootstrap over queries, seed 0, 10,000 resamples). B and G-cen are the round-2/4 runs.

### Contrasts (LLM walker, paired 95% CI, second minus first)

| what changes | runs | nDCG@10 diff [95% CI] | Recall@100 diff [95% CI] |
|---|---|---|---|
| k-means bottom groups instead of A's, under a k-means top, A's shape (H: document counts matched; G-cen: leaf-parent counts) | H − G-cen | -4.08 [-12.64, +4.10] | -1.17 [-12.14, +9.65] |
| random vs k-means placement of A's leaf-parents, A's shape | R − G-cen | -14.35 [-22.92, -6.22]* | -23.09 [-36.25, -9.49]* |
| run seed 1 vs 0 on G-cen (noise) | G-cen2 − G-cen | -2.04 [-6.26, +1.83] | -0.39 [-7.96, +7.27] |
| fully cheap tree with A's shape vs reference | H − B | -3.50 [-11.18, +3.71] | -5.12 [-16.34, +6.03] |
| random placement vs A's placement | R − B | -13.78 [-22.48, -5.30]* | -27.04 [-39.69, -13.82]* |

### Trees: structure (Part 1) and embedding walker (Part 2), all queries

| tree | nodes | leaf-parents | max depth | median d1 subtrees | median LCA depth | oracle gold share N=5 / 10 / 20 | walker desc nDCG@10 (− B [95% CI]) | walker centroid nDCG@10 (− B [95% CI]) |
|---|---|---|---|---|---|---|---|---|
| B (top-down-redesc) | 26260 | 2162 | 5 | 1 | 3 | 93.4 / 100.0 / 100.0 | 22.90 | 30.72 |
| G-cen (g-cen) | 26260 | 2162 | 5 | 1 | 3 | 90.7 / 100.0 / 100.0 | 14.38 (-8.52 [-15.54, -2.14]*) | 24.75 (-5.97 [-10.79, -1.76]*) |
| H (h) | 26260 | 2162 | 5 | 1 | 3 | 94.7 / 100.0 / 100.0 | 19.92 (-2.98 [-10.24, +4.21]) | 24.79 (-5.93 [-13.21, +0.83]) |
| R (r) | 26260 | 2162 | 5 | 1 | 3 | 87.4 / 100.0 / 100.0 | 2.63 (-20.27 [-27.94, -13.21]*) | 6.12 (-24.59 [-33.20, -16.58]*) |

### Wrong turns (definition as in round 2)

| run | tree | wrong turn at depth 1 | wrong turn at depth 2 | wrong turn at depth 3 | wrong turn at depth 4 | no wrong turn (all gold leaf-parents opened) | reached ≥1 gold leaf-parent | wrong turn but reached some gold |
|---|---|---|---|---|---|---|---|---|
| B | top-down-redesc | 2 (3%), nDCG@10 0.0 | 6 (8%), nDCG@10 0.0 | 9 (12%), nDCG@10 13.6 | 0 (0%) | 59 (78%), nDCG@10 50.3 | 62 / 76 | 3 |
| Gcen | g-cen | 3 (4%), nDCG@10 0.0 | 9 (12%), nDCG@10 0.0 | 5 (7%), nDCG@10 0.0 | 5 (7%), nDCG@10 8.8 | 54 (71%), nDCG@10 57.3 | 59 / 76 | 5 |
| Gcen2 | g-cen | 3 (4%), nDCG@10 0.0 | 11 (14%), nDCG@10 0.0 | 3 (4%), nDCG@10 0.0 | 5 (7%), nDCG@10 9.3 | 54 (71%), nDCG@10 54.3 | 59 / 76 | 5 |
| H | h | 5 (7%), nDCG@10 0.0 | 8 (11%), nDCG@10 0.0 | 5 (7%), nDCG@10 0.0 | 4 (5%), nDCG@10 6.9 | 54 (71%), nDCG@10 51.8 | 55 / 76 | 1 |
| R | r | 18 (24%), nDCG@10 0.0 | 12 (16%), nDCG@10 0.0 | 6 (8%), nDCG@10 0.0 | 2 (3%), nDCG@10 19.3 | 38 (50%), nDCG@10 52.8 | 39 / 76 | 1 |


### Build cost (Figure 13 descriptions; H: all internal nodes; R: upper nodes only, leaf-parent descriptions from B)

| tree | nodes described | LLM calls | first try valid | fallback to short prompt | failed | prompt tokens | generated tokens | GPU-hours |
|---|---|---|---|---|---|---|---|---|
| H | 2420 | 2457 | 2398 | 4 | 0 | 6,156,699 | 3,518,041 | 2.17 |
| R | 258 | 258 | 258 | 0 | 0 | 547,089 | 361,835 | 0.22 |

Construction (CPU, 594 s for both; checks: every document exactly once (H, R); topology above the documents == A (H, R); H: document count of every internal node == A; R: leaf-parent count of every internal node == G-cen == A; R: leaf-parent groups == A, leaf-parent descriptions == B's). H: 259 size-constrained k-means splits, mean 3.5 rounds, max 30 (30 = cap reached without convergence); 0 of 2,162 leaf-parent groups identical to A's; 14.4% of document pairs that share a leaf-parent in A share one in H; 35.9% of document pairs sharing a depth-1 subtree in A still do (G-cen 46.5%, R 6.8%). Documents per depth 3 / 4 / 5: A 1,139 / 20,588 / 2,112, H 1,139 / 20,588 / 2,112, R 647 / 20,586 / 2,606; R: 77% of leaf-parents at the same depth as in A.
