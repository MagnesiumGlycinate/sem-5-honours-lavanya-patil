1. Setup: round-2 protocol (Qwen3.5-4B, T=0, structured outputs, all 76 ThT queries), vLLM on idle GPUs 1 and 2 (GPU 0 untouched); Dec 6 16:54 → 23:22 (6.5 h); H, R, G-cen2 LLM runs exit 0, parse failures 1.1–1.2%.
2. Trees (asserted): every document exactly once, topology == A. H: all groupings by size-constrained k-means on document vectors with A's document count per node (one of 259 splits hit the 30-round cap); R: A's leaf groups + B's descriptions, randomly placed (default_rng(0)) with G-cen's leaf-parent counts.
3. LLM walker nDCG@10 / Recall@100: B 40.69 / 65.84, G-cen 41.27 / 61.89, G-cen2 39.22 / 61.50, H 37.19 / 60.71, R 26.91 / 38.80 (paired bootstrap, 10,000 resamples, seed 0).
4. Fully cheap tree with A's shape: H − B = −3.50 [−11.18, +3.71] nDCG@10, −5.12 [−16.34, +6.03] Recall@100; not significant, but a loss up to ~11 points is not ruled out.
5. H − G-cen = −4.08 [−12.64, +4.10]: k-means leaf groups under a k-means top add no detectable loss; G-cen run-seed noise is G-cen2 − G-cen = −2.04 [−6.26, +1.83].
6. Placebo: R − G-cen = −14.35 [−22.92, −6.22], R − B = −13.78 [−22.48, −5.30] nDCG@10 (Recall@100 −23.09 / −27.04): placement matters; R falls to C's level (27.84).
7. Shape again (extra contrast, both trees all k-means): H − C5 = +8.00 [+1.81, +14.22] nDCG@10, +13.16 [+3.40, +22.92] Recall@100.
8. Wrong turns at depth 1: R 18/76 (B 2, G-cen 3, H 5); gold leaf-parent reached on R 39, H 55, G-cen 59, B 62 of 76; oracle 100% of gold by N=10 on all trees.
9. Embedding walkers agree in direction: H − B −2.98 (desc) / −5.93 (centroid), CIs include 0; R − B −20.27 / −24.59, CIs exclude 0.
10. Cost: H descriptions 2.17 GPU-h, R 0.22 GPU-h, CPU build 594 s; H's LLM run took 243 min vs 105–157 for all other ThT runs (cause not investigated); report_pack/ rebuilt with 13 ThT runs, 57 claims.
