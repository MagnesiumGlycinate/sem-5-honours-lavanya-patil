### Tree shape

| subset | tree | nodes | leaves | max depth | root branching | median branching (internal) | leaf-depth histogram | leaf-parent nodes |
|---|---|---|---|---|---|---|---|---|
| biology | bottom-up | 59839 | 57359 | 6 | 8 | 32 | {'4': 2713, '5': 49404, '6': 5242} | 2055 |
| biology | hybrid | 59844 | 57359 | 6 | 16 | 32 | {'3': 918, '4': 26375, '5': 28951, '6': 1115} | 2055 |
| biology | placebo | 59844 | 57359 | 6 | 16 | 32 | {'3': 918, '4': 26375, '5': 28951, '6': 1115} | 2055 |
| robotics | bottom-up | 66713 | 61961 | 6 | 9 | 16 | {'4': 755, '5': 32585, '6': 28621} | 4114 |
| robotics | hybrid | 66715 | 61961 | 6 | 9 | 16 | {'3': 40, '4': 2621, '5': 32582, '6': 26718} | 4114 |
| robotics | placebo | 66715 | 61961 | 6 | 9 | 16 | {'3': 40, '4': 2621, '5': 32582, '6': 26718} | 4114 |
| theoremqa_theorems | top-down | 26260 | 23839 | 5 | 22 | 10 | {'3': 1139, '4': 20588, '5': 2112} | 2162 |
| theoremqa_theorems | top-down-after-dynamic-updates | 26260 | 23839 | 5 | 22 | 10 | {'3': 1138, '4': 20589, '5': 2112} | 2162 |
| theoremqa_theorems | placebo | 26260 | 23839 | 5 | 22 | 10 | {'3': 1139, '4': 20588, '5': 2112} | 2162 |

### Gold dispersion and structural bound

| subset | tree | queries | gold (unmapped) | median d1 subtrees | mean d1 | median d2 | median LCA depth | median min expansions | share of queries reachable by bound at N=5/10/20 |
|---|---|---|---|---|---|---|---|---|---|
| biology | bottom-up | 103 | 391 (0) | 1 | 1.07 | 1 | 3 | 4 | 99% / 100% / 100% |
| biology | hybrid | 103 | 391 (0) | 1 | 1.09 | 1 | 3 | 4 | 98% / 100% / 100% |
| biology | placebo | 103 | 391 (0) | 3 | 3.29 | 3 | 0 | 12 | 34% / 80% / 99% |
| robotics | bottom-up | 101 | 521 (0) | 1 | 1.02 | 1 | 3 | 4 | 99% / 100% / 100% |
| robotics | hybrid | 101 | 521 (0) | 1 | 1.01 | 1 | 3 | 4 | 99% / 100% / 100% |
| robotics | placebo | 101 | 521 (0) | 2 | 3.09 | 2 | 0 | 10 | 25% / 67% / 84% |
| theoremqa_theorems | top-down | 76 | 151 (0) | 1 | 1.25 | 1 | 3 | 4 | 96% / 100% / 100% |
| theoremqa_theorems | top-down-after-dynamic-updates | 76 | 151 (0) | 1 | 1.14 | 1 | 3 | 4 | 96% / 100% / 100% |
| theoremqa_theorems | placebo | 76 | 151 (0) | 2 | 1.93 | 2 | 0 | 7 | 83% / 99% / 100% |

### Oracle ceiling (share of gold docs in prediction set, micro)

| subset | tree | N=5 | N=10 | N=20 | N=40 | nDCG@10 at N=20 |
|---|---|---|---|---|---|---|
| biology | bottom-up | 98.5 | 100.0 | 100.0 | 100.0 | 100.0 |
| biology | hybrid | 98.7 | 100.0 | 100.0 | 100.0 | 100.0 |
| biology | placebo | 48.3 | 82.4 | 98.2 | 100.0 | 100.0 |
| robotics | bottom-up | 94.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| robotics | hybrid | 94.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| robotics | placebo | 18.2 | 47.6 | 73.5 | 95.0 | 99.4 |
| theoremqa_theorems | top-down | 93.4 | 100.0 | 100.0 | 100.0 | 100.0 |
| theoremqa_theorems | top-down-after-dynamic-updates | 94.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| theoremqa_theorems | placebo | 81.5 | 98.7 | 100.0 | 100.0 | 100.0 |

### nDCG@10 / Recall@100 (all queries)

| subset | method | nDCG@10 | Recall@100 |
|---|---|---|---|
| biology | BM25 (Pyserini BoW) | 18.45 | 42.09 |
| biology | flat dense (Qwen3-Emb-0.6B) | 12.95 | 43.28 |
| biology | emb walker, bottom-up, desc | 16.96 | 42.95 |
| biology | emb walker, bottom-up, centroid | 14.71 | 48.85 |
| biology | emb walker, hybrid, desc | 17.58 | 39.43 |
| biology | emb walker, hybrid, centroid | 13.56 | 40.14 |
| biology | emb walker, placebo, centroid | 0.86 | 1.21 |
| robotics | BM25 (Pyserini BoW) | 10.91 | 37.11 |
| robotics | flat dense (Qwen3-Emb-0.6B) | 12.38 | 34.23 |
| robotics | emb walker, bottom-up, desc | 16.15 | 46.02 |
| robotics | emb walker, bottom-up, centroid | 14.09 | 39.65 |
| robotics | emb walker, hybrid, desc | 15.17 | 47.76 |
| robotics | emb walker, hybrid, centroid | 16.20 | 39.05 |
| robotics | emb walker, placebo, centroid | 0.61 | 0.50 |
| theoremqa_theorems | BM25 (Pyserini BoW) | 2.14 | 13.38 |
| theoremqa_theorems | flat dense (Qwen3-Emb-0.6B) | 31.79 | 61.17 |
| theoremqa_theorems | emb walker, top-down, desc | 22.11 | 38.86 |
| theoremqa_theorems | emb walker, top-down, centroid | 30.72 | 52.41 |
| theoremqa_theorems | emb walker, top-down (dyn-upd), desc | 21.23 | 40.18 |
| theoremqa_theorems | emb walker, top-down (dyn-upd), centroid | 30.75 | 56.47 |
| theoremqa_theorems | emb walker, placebo, centroid | 2.63 | 2.63 |

### nDCG@10 / Recall@100 (first 50 queries)

| subset | method | nDCG@10 | Recall@100 |
|---|---|---|---|
| biology | BM25 (Pyserini BoW) | 17.94 | 37.68 |
| biology | flat dense (Qwen3-Emb-0.6B) | 16.35 | 45.21 |
| biology | emb walker, bottom-up, desc | 18.97 | 43.91 |
| biology | emb walker, bottom-up, centroid | 15.39 | 49.74 |
| biology | emb walker, hybrid, desc | 15.75 | 32.56 |
| biology | emb walker, hybrid, centroid | 12.86 | 34.45 |
| biology | emb walker, placebo, centroid | 0.00 | 0.00 |
| biology | LLM walker (Qwen3.5-4B, n=50), bottom-up | 55.81 | 77.11 |
| biology | LLM walker (Qwen3.5-4B, n=50), hybrid | 59.39 | 79.44 |
| robotics | BM25 (Pyserini BoW) | 7.61 | 34.43 |
| robotics | flat dense (Qwen3-Emb-0.6B) | 11.29 | 37.08 |
| robotics | emb walker, bottom-up, desc | 16.68 | 50.33 |
| robotics | emb walker, bottom-up, centroid | 13.53 | 44.25 |
| robotics | emb walker, hybrid, desc | 13.74 | 47.96 |
| robotics | emb walker, hybrid, centroid | 16.36 | 39.92 |
| robotics | emb walker, placebo, centroid | 1.23 | 1.00 |
| robotics | LLM walker (Qwen3.5-4B, n=50), bottom-up | 35.53 | 63.14 |
| robotics | LLM walker (Qwen3.5-4B, n=50), hybrid | 29.52 | 57.24 |
| theoremqa_theorems | BM25 (Pyserini BoW) | 0.00 | 14.67 |
| theoremqa_theorems | flat dense (Qwen3-Emb-0.6B) | 31.86 | 61.83 |
| theoremqa_theorems | emb walker, top-down, desc | 23.70 | 43.00 |
| theoremqa_theorems | emb walker, top-down, centroid | 28.74 | 50.50 |
| theoremqa_theorems | emb walker, top-down (dyn-upd), desc | 21.93 | 42.00 |
| theoremqa_theorems | emb walker, top-down (dyn-upd), centroid | 29.15 | 54.33 |
| theoremqa_theorems | emb walker, placebo, centroid | 2.77 | 3.00 |
| theoremqa_theorems | LLM walker (Qwen3.5-4B, n=50), top-down | 34.13 | 62.00 |
| theoremqa_theorems | LLM walker (Qwen3.5-4B, n=50), top-down (dyn-upd) | 38.44 | 65.00 |

### LATTICE run.py with the local LLM (iteration 20)

| subset | tree | model | queries | nDCG@10 | Recall@100 | LLM calls | parse failures | wall time (min) | prompt tokens | generated tokens |
|---|---|---|---|---|---|---|---|---|---|---|
| biology | bottom-up | Qwen/Qwen3.5-4B | 50 | 55.81 | 77.11 | 1948 | 101 (5.2%) | 77 | 6,279,557 | 1,197,345 |
| biology | hybrid | Qwen/Qwen3.5-4B | 50 | 59.39 | 79.44 | 1946 | 162 (8.3%) | 84 | 7,223,840 | 1,202,590 |
| biology | hybrid | Qwen/Qwen3.5-4B | 5 | 51.04 | 62.00 | 195 | 15 (7.7%) | 13 | 655,559 | 103,341 |
| robotics | bottom-up | Qwen/Qwen3.5-4B | 50 | 35.53 | 63.14 | 1946 | 157 (8.1%) | 87 | 6,319,340 | 1,229,146 |
| robotics | hybrid | Qwen/Qwen3.5-4B | 50 | 29.52 | 57.24 | 1947 | 164 (8.4%) | 85 | 6,295,974 | 1,271,780 |
| theoremqa_theorems | top-down-after-dynamic-updates | Qwen/Qwen3.5-4B | 50 | 38.44 | 65.00 | 1949 | 112 (5.7%) | 115 | 10,518,066 | 1,403,516 |
| theoremqa_theorems | top-down | Qwen/Qwen3.5-4B | 50 | 34.13 | 62.00 | 1949 | 114 (5.8%) | 118 | 10,757,921 | 1,429,242 |
