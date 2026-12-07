### LLM walker, theoremqa_theorems, all queries (Qwen3.5-4B, temperature 0, structured outputs, iteration 20)

| run | setting | nDCG@10 | Recall@100 | nDCG@10 − A [95% CI] | Recall@100 − A [95% CI] | LLM calls | parse failures | prompt tokens | generated tokens | wall time (min) |
|---|---|---|---|---|---|---|---|---|---|---|
| A | released top-down, seed 0 | 38.98 | 64.38 | — | — | 2964 | 5 (0.2%) | 14,776,999 | 1,805,184 | 136 |
| A2 | released top-down, seed 1 (noise floor) | 39.90 | 61.64 | +0.92 [-2.70, +5.02] | -2.74 [-8.77, +3.07] | 2964 | 8 (0.3%) | 15,210,876 | 1,837,956 | 137 |
| B | top-down structure, descriptions rewritten by Qwen3.5-4B | 40.69 | 65.84 | +1.71 [-2.91, +6.62] | +1.46 [-6.58, +9.43] | 2964 | 8 (0.3%) | 15,990,653 | 1,899,135 | 146 |
| C | hierarchical k-means, descriptions by Qwen3.5-4B | 27.84 | 43.77 | -11.14 [-19.02, -3.86] | -20.61 [-31.36, -10.20] | 2963 | 29 (1.0%) | 14,446,531 | 1,886,922 | 139 |
| D | released top-down, calibrated beam, seed 0 | 38.04 | 64.38 | -0.93 [-3.61, +1.73] | +0.00 [-5.26, +5.05] | 2964 | 4 (0.1%) | 15,971,405 | 1,860,548 | 132 |

### Trees A, B, C: structure (Part 1) and embedding walker (Part 2), theoremqa_theorems, all queries

| tree | nodes | leaf-parents | max depth | median d1 subtrees | median LCA depth | oracle gold share N=5 / 10 / 20 | walker desc nDCG@10 (− A [95% CI]) | walker centroid nDCG@10 (− A [95% CI]) |
|---|---|---|---|---|---|---|---|---|
| A (top-down) | 26260 | 2162 | 5 | 1 | 3 | 93.4 / 100.0 / 100.0 | 22.11 | 30.72 |
| B (top-down-redesc) | 26260 | 2162 | 5 | 1 | 3 | 93.4 / 100.0 / 100.0 | 22.90 (+0.80 [-5.75, +7.66]) | 30.72 (+0.00 [+0.00, +0.00]) |
| C (kmeans) | 26315 | 2201 | 4 | 1 | 3 | 94.0 / 100.0 / 100.0 | 14.73 (-7.38 [-13.99, -1.30]) | 18.17 (-12.55 [-19.84, -5.48]) |

### Build cost of the node descriptions (Qwen3.5-4B, 1× RTX A4000, Figure 13 prompt)

| tree | internal nodes described | LLM calls | fallback to short prompt | failed | prompt tokens | generated tokens | GPU-hours | per 100K docs (scaled linearly) |
|---|---|---|---|---|---|---|---|---|
| B | 2420 | 2458 | 5 | 0 | 6,127,372 | 3,514,985 | 2.20 | 9.2 GPU-h, 25.7M in / 14.7M out |
| C | 2475 | 2534 | 8 | 0 | 6,227,103 | 3,661,662 | 2.23 | 9.4 GPU-h, 26.1M in / 15.4M out |

k-means grouping for C: 17 s on CPU. Paper reference: about 6 h per 100K documents for its top-down build.
