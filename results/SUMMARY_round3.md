1. Setup: theoremqa_theorems, all 76 queries, round-2 protocol (Qwen3.5-4B, T=0, structured outputs, --run_seed 0, Figure 13 descriptions), one RTX A4000 (GPU 2); new trees E, F, C5 built by k-means on CPU in 8 s; every comparison is paired against B (A's structure, 4B-written descriptions).
2. Depth first: C5 − C = +1.35 [−6.61, +9.46] nDCG@10 (Recall@100 +3.79), under the ~4-point noise level, so by the agreed rule the upper-levels effect is read as grouping; caveats: the CI is wide, and C5 − C adds a level within the regular k-means shape rather than testing A's irregular shape.
3. LLM walker nDCG@10 / Recall@100: B 40.69 / 65.84, E 40.88 / 63.39, F 35.49 / 51.80, C5 29.19 / 47.56, C 27.84 / 43.77 (paired bootstrap 95% CIs, 10,000 resamples, seed 0).
4. Upper levels drive the loss: main effect of k-means upper levels −8.44 [−14.05, −3.32] nDCG@10 and −14.94 [−22.68, −7.17] Recall@100.
5. Leaf groups barely matter: main effect −3.06 [−6.86, +0.46]; under A's upper levels, k-means leaf groups change nothing (E − B +0.19 [−3.85, +3.93]).
6. Interaction −6.49 [−13.92, +0.27] (borderline): k-means leaf groups hurt only under k-means upper levels (C5 − F −6.30 [−12.64, −0.57]).
7. Reachability is not the issue: the oracle reaches 100% of gold by N=9–12 for every tree; the deeper F and C5 start slower (87–88% vs 93–94% at N=5).
8. Wrong turns: F leaves the gold path at depth 1 on only 2/76 queries (like B) but on 10 at depth 4, its leaf-parent level with ~2.9 siblings; C5 halves C's depth-1 losses (8 vs 17) but adds losses at depths 3–4.
9. Embedding walkers agree: E ≈ B on centroid vectors (31.09 vs 30.72), F and C5 lose 13–14 nDCG@10; E's description vectors are even better than B's (+6.89 [+0.69, +13.44]).
10. Cost: descriptions 2.24 (E), 2.46 (F), 2.33 (C5) GPU-h; F/C5 runs used ~37% fewer prompt tokens and 105/122 vs 146 min; round 3 wall time 13.3 h (Dec 4 21:00 → Dec 5 10:17), inside the 14–15.5 h estimate.
