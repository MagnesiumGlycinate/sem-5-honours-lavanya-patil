1. Setup: theoremqa_theorems, all 76 queries, Qwen3.5-4B bf16 non-thinking on one RTX A4000 (vLLM 0.19.0), LATTICE defaults (N=20, B=2), plus T=0, vLLM structured outputs, --run_seed (A/B/C/D seed 0, A2 seed 1); parse failures fell from 5–8% (Part 3) to 0.1–1.0%.
2. LLM walker nDCG@10 / Recall@100: A (released top-down) 38.98 / 64.38; A2 (seed 1) 39.90 / 61.64; B (A, descriptions rewritten by Qwen3.5-4B) 40.69 / 65.84; C (hierarchical k-means) 27.84 / 43.77; D (calibrated beam) 38.04 / 64.38.
3. Noise floor A2 − A: +0.92 [−2.70, +5.02] nDCG@10 (paired bootstrap 95% CI, 10,000 resamples, seed 0); only 26 of 76 queries change.
4. Rewritten descriptions B − A: +1.71 [−2.91, +6.62]: Figure 13 summaries by a 4B model are as good as the released ones (embedding walker on them agrees: +0.80).
5. k-means tree C − A: −11.14 [−19.02, −3.86] nDCG@10, −20.61 [−31.36, −10.20] Recall@100, the only significant effect; both embedding walkers also lose on C (desc −7.38, centroid −12.55).
6. Not reachability: the oracle ceiling is identical (A 93.4/100/100, C 94.0/100/100% of gold at N=5/10/20; median 1 depth-1 subtree per query, LCA depth 3 in both).
7. Wrong turns (CPU, from saved search trees): the walker leaves the gold path at depth 1 on 17/76 queries in C vs 5 in A and 2 in B; it opens every gold leaf-parent on 44 (C) vs 63 (A) and 59 (B) queries.
8. Calibrated beam D − A: −0.93 [−3.61, +1.73]: building path relevance from calibrated scores changes nothing measurable.
9. Build cost (Figure 13 prompt, items cut to 300 tokens, T=0): B 2.20, C 2.23 GPU-h (6.1–6.2M in / 3.5–3.7M out tokens; 5 and 8 fallback nodes, 0 failed) ≈ 9.2–9.4 GPU-h per 100K docs vs the paper's ~6 h; k-means 17 s CPU.
10. Caveat: C has all documents at depth 4 while A is depth 5 (documents at depths 3–5), so A vs C mixes grouping and depth; round 3 (E, F, C5) separates them. Round 2 wall time 17.2 h incl. a 70-min crashed description attempt.
