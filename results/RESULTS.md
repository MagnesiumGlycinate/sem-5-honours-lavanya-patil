# RESULTS — What makes a good tree for LLM-guided hierarchical search? (LATTICE on BRIGHT)

All numbers below were computed in this pilot. Each one comes from a JSON under `results/` that stores the command that
produced it (`"command"` field); the full command list is at the end. Nothing is estimated unless it is labelled as an estimate.

**Provenance**
- Code: github.com/nilesh2797/llm-guided-hierarchical-search @ `d02ee66d6b573d6c19a6a5b330fc0c33a0077ac7` (`versions/lattice_commit.txt`)
- Trees: HF `quicktensor/lattice-bright-trees` @ `65694bf4756e802a9402e55eff4bd83240a4ab11`; sha256 in `versions/trees_sha256.txt`
- BRIGHT: `xlangai/BRIGHT` (`documents`, `examples` splits), loaded exactly as `run.py` does; `excluded_ids` dropped everywhere
- Envs: `lattice` (Python 3.11.18, torch 2.6.0, transformers 4.51.3, datasets 2.21.0, numpy 2.3.4, openai 3.62.2) and
  `vllm-lattice` (Python 3.12.16, vllm 0.19.0, torch 2.10.0+cu128, transformers 4.57.6). Full freezes in `versions/`.
  BM25 used the existing `pyserini` env (pyserini 2.3.0, pyjnius 1.7.0, OpenJDK 21.0.10).
- Hardware: RTX A4000 16 GB (one GPU per job; GPU 0 for embeddings, GPU 1 for vLLM), driver 550.67.
- Seeds: `versions/seeds.md`. `WANDB_MODE=disabled` for everything.

## Headline

- **The released trees are not what limits LATTICE's search.** With a perfect scorer, every released tree delivers 100% of the gold
  documents by N=10 iterations (default N=20). Gold for a query sits under a single depth-1 subtree (median), at LCA depth 3.
- **The released "bottom-up" vs "top-down/hybrid" trees are near-copies** in structure (same bottom-level groups in biology/robotics; 1% of
  leaves moved in ThT), and every structural metric is the same for both.
- **Semantic coherence matters, structure-as-reachability doesn't.** A placebo tree with the same shape but shuffled leaves still lets the
  oracle reach 98–100% of gold on biology/ThT at N=20, yet an embedding walker on it scores below 3 nDCG@10 (real trees: 13–31).
- **With Qwen3.5-4B on one A4000**, LATTICE reaches the paper's open-model level on the first 50 queries (biology 55.8–59.4 vs paper 53.3;
  robotics 29.5–35.5 vs 31.8; paper numbers are on all queries) and beats flat dense and BM25 by a wide margin on biology and robotics.
- **Between the released trees, the LLM walker cannot tell them apart at n=50:** the differences are 3.6–6.0 nDCG@10 in *mixed* directions
  (biology: hybrid better; robotics: bottom-up better), and every paired 95% CI includes 0. The paper's Table 4 gap is not reproduced here.
- **Rounds 2–3 (ThT, all 76 queries, T=0):** a hierarchical k-means tree loses 11–13 nDCG@10 to the released top-down tree (CI excludes 0)
  with the same oracle ceiling. Separating the parts, the loss comes from the **upper levels** (main effect −8.44 [−14.05, −3.32]); k-means
  leaf groups under A's upper levels cost nothing (+0.19 [−3.85, +3.93]); depth 4 vs 5 changes +1.35 [−6.61, +9.46]; seed-to-seed noise
  is +0.92 [−2.70, +5.02]; rewriting A's descriptions with a 4B model and using calibrated scores for the beam change nothing measurable.
- **Round 4 (shape control and all queries):** keeping A's exact shape but placing A's leaf-parents by k-means on their document centroids
  costs nothing (G-cen − B +0.58 [−4.37, +5.68]), and beats the regular-shape k-means tree F by +5.78 [−1.11, +12.80] nDCG@10 (+10.09
  [+1.21, +19.19] Recall@100): round 3's upper-levels loss was mostly **shape** (label: suggestive, see "Robustness and evidence labels"). Placing by description embeddings instead fails (G-desc −
  B −11.60 [−20.09, −3.88]). On biology and robotics (all queries), released bottom-up and hybrid trees tie (−0.16 and +0.74 nDCG@10),
  within the hybrid tree's own seed-to-seed change.
- **Round 5 (fully cheap tree, placebo):** a tree built entirely by k-means on document embeddings, with A's shape and document counts,
  is not significantly worse than B (H − B −3.50 [−11.18, +3.71] nDCG@10) and beats the regular-shape k-means tree C5 by +8.00
  [+1.81, +14.22]. Random placement of A's leaf groups into A's shape loses −13.78 [−22.48, −5.30] vs B, so placement matters and
  k-means on centroids gets it right; shape is what the earlier k-means trees got wrong (the shape contrasts are suggestive; R − B
  and R − G-cen are established; see "Robustness and evidence labels").
- **Round 6 (biology replication):** random placement of the released tree's groups loses on biology too (R-bio − B-bio −27.84,
  established); k-means placement on centroids, harmless on ThT, loses recall on biology (G-cen-bio − B-bio Recall@100 −12.75,
  established; nDCG@10 −7.64, suggestive); no shape effect on biology (G-cen-bio − F-bio −1.70, bounded).
- **Evidence labels (Dec 7, no new runs):** every finding is labelled established (survives Holm within its family),
  no difference with the largest loss bounded, or suggestive. Established: random placement (R) and plain regular k-means trees (C, C5)
  lose to B, and the upper levels carry the loss (main effect); G-desc loses on Recall@100. Bounded: G-cen − B (loss > 3.5 ruled out),
  E − B (3.2), A − B (5.8), D − A (3.2), H − B (9.9). Suggestive: the shape contrasts (G-cen − F, H − C5) and the iteration analyses.

---

## Part 1 — Tree diagnostics (no LLM)

Trees per subset: the two released trees plus a **placebo** (leaves of hybrid / top-down permuted across leaf slots with
`np.random.default_rng(0)`; internal nodes unchanged; shape signature asserted identical; 99.99% of leaves moved).

#### Tree shape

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

#### Gold dispersion and structural bound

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

#### Oracle ceiling (share of gold docs in prediction set, micro)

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

**What Part 1 says**
- The released trees within a subset are **structurally almost identical**. biology/robotics bottom-up vs hybrid share
  the same 2,055 / 4,114 leaf-parent groups and differ only above them; ThT top-down vs dyn-upd have identical internal
  descriptions (all 2,421) and differ in 242 / 23,839 leaf placements (1.0%) (`results/part1/treediff_*.json`).
- In every real tree the gold docs of a query sit together: median 1 depth-1 subtree, median gold-LCA depth 3,
  median 4 internal nodes to expand. 96–99% of queries are fully reachable within N=5 iterations by that bound.
- **Oracle ceiling** (LATTICE's own search with a perfect subtree scorer): every real tree puts 100% of gold docs
  into the prediction set by N=10, and 93–99% by N=5. At the default N=20 the tree's structure is not what limits
  recall on any released tree.
- The placebo shows the harness can tell trees apart: gold is spread over 2–3 depth-1 subtrees and the oracle needs
  far more iterations (robotics placebo: 73.5% at N=20, 95.0% at N=40).
- So the paper's bottom-up vs top-down gap (Table 4) cannot come from *reachability*: for the released trees it is
  the same within ±1 iteration. Whatever separates the trees must come from how well the scorer can read node
  descriptions — which is what Parts 2–3 measure.

![gold dispersion](figs/gold_dispersion.png)
![oracle ceiling](figs/oracle_vs_N.png)

## Part 2 — Embedding walker (Qwen3-Embedding-0.6B, no LLM) and flat baselines

Walker = LATTICE's `InferSample` search (B=2, N=20, ℓ=10, α=0.5, τ=5, defaults from `HyperParams`) with the LLM replaced
by `score = 100·clip(cos(q, v), 0, 1)`. Node vectors: **desc** = embedding of the node's `desc` text (real trees only);
**centroid** = normalised mean of the leaf (document) embeddings under the node (all trees). Leaves always use the document
embedding. Flat dense = exact cosine over all docs with the same embedder.
**BM25 = Pyserini bag-of-words BM25** on the prebuilt `bright-<subset>` index (Lucene defaults, k=1000). This is the BoW variant
whose numbers match the "Lighting the Way for BRIGHT" BoW results (and Pyserini's own 2cr reference, below), **not** BRIGHT's
original query-side BM25.
Metrics: `utils.compute_ndcg` / `utils.compute_recall` from the repo (walkers scored on paths, baselines on doc ids).
"First 50 queries" = `examples_df.iloc[:50]`, the exact queries `run.py --num_eval_samples 50` used (checked: same query text and
order as the Part 3 runs' sample dicts, for all three subsets).

#### nDCG@10 / Recall@100 (all queries)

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

#### nDCG@10 / Recall@100 (first 50 queries)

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

#### Paired comparisons with 95% bootstrap CIs

Per-query differences B − A on the same queries; bootstrap seed 0, 10,000 resamples; `*` = CI excludes 0
(`results/part2/paired_ci.json`, `python part2_paired.py`). LLM rows use the Part 3 runs (first 50 only).

| subset | scope | B − A | nDCG@10 B − A [95% CI] | Recall@100 B − A [95% CI] |
|---|---|---|---|---|
| biology | first50 | walker bottom-up desc − flat dense | +2.62 [-3.47, +8.87] | -1.31 [-12.38, +9.66] |
| biology | all | walker bottom-up desc − flat dense | +4.01 [+0.26, +7.93] * | -0.34 [-7.76, +7.21] |
| biology | first50 | walker bottom-up centroid − flat dense | -0.95 [-5.61, +2.75] | +4.52 [-4.16, +13.43] |
| biology | all | walker bottom-up centroid − flat dense | +1.76 [-1.38, +4.76] | +5.57 [-0.72, +11.99] |
| biology | first50 | walker hybrid desc − flat dense | -0.60 [-6.61, +5.01] | -12.65 [-23.89, -1.34] * |
| biology | all | walker hybrid desc − flat dense | +4.63 [+0.71, +8.31] * | -3.85 [-10.92, +3.10] |
| biology | first50 | walker hybrid centroid − flat dense | -3.49 [-8.19, +0.42] | -10.77 [-22.03, +0.24] |
| biology | all | walker hybrid centroid − flat dense | +0.61 [-2.59, +3.77] | -3.15 [-11.17, +5.05] |
| biology | first50 | walker bottom-up desc − walker bottom-up centroid | +3.57 [-1.18, +9.32] | -5.83 [-16.66, +4.00] |
| biology | all | walker bottom-up desc − walker bottom-up centroid | +2.25 [-1.45, +6.21] | -5.91 [-13.10, +1.19] |
| biology | first50 | walker hybrid desc − walker hybrid centroid | +2.90 [-1.57, +7.39] | -1.89 [-11.31, +7.48] |
| biology | all | walker hybrid desc − walker hybrid centroid | +4.01 [+0.77, +7.23] * | -0.71 [-8.78, +7.22] |
| biology | first50 | walker hybrid desc − walker bottom-up desc | -3.22 [-8.87, +1.17] | -11.34 [-22.80, -0.40] * |
| biology | all | walker hybrid desc − walker bottom-up desc | +0.62 [-2.89, +3.88] | -3.52 [-11.24, +3.98] |
| biology | first50 | walker hybrid centroid − walker bottom-up centroid | -2.54 [-5.54, +0.08] | -15.29 [-25.93, -5.95] * |
| biology | all | walker hybrid centroid − walker bottom-up centroid | -1.15 [-3.79, +1.61] | -8.72 [-16.26, -0.94] * |
| biology | first50 | walker bottom-up centroid − walker placebo centroid | +15.39 [+9.09, +22.42] * | +49.74 [+37.63, +61.79] * |
| biology | all | walker bottom-up centroid − walker placebo centroid | +13.85 [+9.33, +18.69] * | +47.64 [+38.53, +56.52] * |
| biology | first50 | walker hybrid centroid − walker placebo centroid | +12.86 [+6.47, +20.19] * | +34.45 [+23.08, +46.10] * |
| biology | all | walker hybrid centroid − walker placebo centroid | +12.70 [+8.04, +17.77] * | +38.92 [+29.93, +47.74] * |
| biology | first50 | LLM bottom-up − flat dense | +39.46 [+28.09, +50.92] * | +31.90 [+19.07, +44.30] * |
| biology | first50 | LLM hybrid − flat dense | +43.04 [+31.48, +54.29] * | +34.23 [+21.46, +47.09] * |
| robotics | first50 | walker bottom-up desc − flat dense | +5.39 [+0.76, +10.35] * | +13.25 [-1.51, +27.93] |
| robotics | all | walker bottom-up desc − flat dense | +3.77 [+0.72, +7.00] * | +11.78 [+2.71, +21.05] * |
| robotics | first50 | walker bottom-up centroid − flat dense | +2.23 [-4.17, +8.53] | +7.17 [-5.85, +19.82] |
| robotics | all | walker bottom-up centroid − flat dense | +1.71 [-2.92, +6.12] | +5.42 [-3.35, +14.17] |
| robotics | first50 | walker hybrid desc − flat dense | +2.45 [-2.56, +7.47] | +10.87 [-2.57, +24.40] |
| robotics | all | walker hybrid desc − flat dense | +2.79 [-0.32, +5.95] | +13.53 [+4.10, +22.93] * |
| robotics | first50 | walker hybrid centroid − flat dense | +5.07 [-0.46, +10.83] | +2.84 [-7.60, +12.72] |
| robotics | all | walker hybrid centroid − flat dense | +3.82 [+0.13, +7.50] * | +4.81 [-2.93, +12.41] |
| robotics | first50 | walker bottom-up desc − walker bottom-up centroid | +3.16 [-4.72, +11.20] | +6.08 [-9.35, +21.46] |
| robotics | all | walker bottom-up desc − walker bottom-up centroid | +2.06 [-2.79, +7.26] | +6.36 [-4.07, +17.04] |
| robotics | first50 | walker hybrid desc − walker hybrid centroid | -2.62 [-7.83, +2.04] | +8.04 [-3.09, +19.56] |
| robotics | all | walker hybrid desc − walker hybrid centroid | -1.03 [-4.64, +2.63] | +8.72 [+0.55, +17.08] * |
| robotics | first50 | walker hybrid desc − walker bottom-up desc | -2.94 [-7.23, +0.44] | -2.38 [-12.79, +8.16] |
| robotics | all | walker hybrid desc − walker bottom-up desc | -0.98 [-3.23, +0.91] | +1.75 [-6.59, +9.74] |
| robotics | first50 | walker hybrid centroid − walker bottom-up centroid | +2.84 [-2.51, +9.06] | -4.33 [-15.53, +6.52] |
| robotics | all | walker hybrid centroid − walker bottom-up centroid | +2.12 [-1.71, +6.33] | -0.61 [-8.25, +6.94] |
| robotics | first50 | walker bottom-up centroid − walker placebo centroid | +12.30 [+5.10, +20.49] * | +43.25 [+30.25, +57.13] * |
| robotics | all | walker bottom-up centroid − walker placebo centroid | +13.48 [+8.20, +19.15] * | +39.16 [+30.01, +48.20] * |
| robotics | first50 | walker hybrid centroid − walker placebo centroid | +15.14 [+6.93, +24.41] * | +38.92 [+25.96, +51.89] * |
| robotics | all | walker hybrid centroid − walker placebo centroid | +15.59 [+9.83, +21.82] * | +38.55 [+29.66, +47.51] * |
| robotics | first50 | LLM bottom-up − flat dense | +24.24 [+12.02, +36.66] * | +26.05 [+13.37, +39.06] * |
| robotics | first50 | LLM hybrid − flat dense | +18.23 [+7.89, +28.85] * | +20.16 [+4.40, +35.90] * |
| theoremqa_theorems | first50 | walker top-down desc − flat dense | -8.16 [-17.95, +1.01] | -18.83 [-31.00, -7.33] * |
| theoremqa_theorems | all | walker top-down desc − flat dense | -9.68 [-17.69, -2.31] * | -22.31 [-32.94, -12.05] * |
| theoremqa_theorems | first50 | walker top-down centroid − flat dense | -3.12 [-9.18, +1.99] | -11.33 [-22.83, -0.50] * |
| theoremqa_theorems | all | walker top-down centroid − flat dense | -1.08 [-5.67, +2.98] | -8.76 [-17.75, -0.11] * |
| theoremqa_theorems | first50 | walker top-down-after-dynamic-updates desc − flat dense | -9.92 [-19.85, -0.50] * | -19.83 [-34.00, -6.17] * |
| theoremqa_theorems | all | walker top-down-after-dynamic-updates desc − flat dense | -10.56 [-18.68, -3.06] * | -20.99 [-32.83, -9.04] * |
| theoremqa_theorems | first50 | walker top-down-after-dynamic-updates centroid − flat dense | -2.71 [-8.82, +2.43] | -7.50 [-20.33, +5.17] |
| theoremqa_theorems | all | walker top-down-after-dynamic-updates centroid − flat dense | -1.04 [-5.61, +3.03] | -4.70 [-14.69, +5.26] |
| theoremqa_theorems | first50 | walker top-down desc − walker top-down centroid | -5.04 [-14.67, +4.15] | -7.50 [-20.17, +5.00] |
| theoremqa_theorems | all | walker top-down desc − walker top-down centroid | -8.61 [-16.87, -1.05] * | -13.55 [-24.01, -3.62] * |
| theoremqa_theorems | first50 | walker top-down-after-dynamic-updates desc − walker top-down-after-dynamic-updates centroid | -7.22 [-16.54, +1.42] | -12.33 [-24.00, -1.33] * |
| theoremqa_theorems | all | walker top-down-after-dynamic-updates desc − walker top-down-after-dynamic-updates centroid | -9.52 [-17.39, -2.29] * | -16.29 [-25.85, -7.30] * |
| theoremqa_theorems | first50 | walker top-down-after-dynamic-updates desc − walker top-down desc | -1.77 [-4.80, +0.91] | -1.00 [-8.33, +5.33] |
| theoremqa_theorems | all | walker top-down-after-dynamic-updates desc − walker top-down desc | -0.87 [-2.93, +1.00] | +1.32 [-3.95, +6.14] |
| theoremqa_theorems | first50 | walker top-down-after-dynamic-updates centroid − walker top-down centroid | +0.41 [-2.70, +3.74] | +3.83 [-3.33, +10.84] |
| theoremqa_theorems | all | walker top-down-after-dynamic-updates centroid − walker top-down centroid | +0.03 [-2.20, +2.40] | +4.06 [-1.32, +9.43] |
| theoremqa_theorems | first50 | walker top-down centroid − walker placebo centroid | +25.96 [+16.32, +36.18] * | +47.50 [+35.50, +59.50] * |
| theoremqa_theorems | all | walker top-down centroid − walker placebo centroid | +28.08 [+20.32, +36.20] * | +49.78 [+40.24, +59.32] * |
| theoremqa_theorems | first50 | walker top-down-after-dynamic-updates centroid − walker placebo centroid | +26.37 [+16.91, +36.27] * | +51.33 [+38.33, +64.00] * |
| theoremqa_theorems | all | walker top-down-after-dynamic-updates centroid − walker placebo centroid | +28.12 [+20.53, +36.22] * | +53.84 [+43.75, +63.71] * |
| theoremqa_theorems | first50 | LLM top-down − flat dense | +2.27 [-8.73, +13.09] | +0.17 [-14.33, +14.67] |
| theoremqa_theorems | first50 | LLM top-down-after-dynamic-updates − flat dense | +6.58 [-4.32, +17.55] | +3.17 [-10.00, +16.50] |

**What Part 2 says**
- With a weak scorer the tree *does* matter: the placebo collapses every walker to nDCG@10 below 3 (0.86 / 0.61 / 2.63), even though its
  oracle ceiling at N=20 is 98–100% (biology, ThT). Real-tree centroid walkers beat their placebo by +12.7 to +28.1 nDCG@10, every CI
  excluding 0. Semantic coherence of internal nodes is what makes the tree searchable; reachability alone is not enough.
- Walker vs flat dense (same embedder), all queries: significantly better only for biology desc walkers (+4.0, +4.6), robotics
  bottom-up desc (+3.8) and robotics hybrid centroid (+3.8); significantly worse for ThT desc walkers (−9.7, −10.6). On the first 50
  queries only robotics bottom-up desc (+5.4) and ThT dyn-upd desc (−9.9) stay significant. Everything else is within noise.
- desc vs centroid: no consistent winner on biology/robotics (in nDCG@10 only biology hybrid is significant, desc +4.0 on all
  queries); on ThT centroid beats
  desc by 8.6 (top-down) and 9.5 (dyn-upd) nDCG@10 with CIs excluding 0, i.e. the ThT internal descriptions are a worse embedding
  target than the contents they summarise.
- bottom-up vs hybrid (biology, robotics) and top-down vs dyn-upd (ThT): no nDCG@10 difference has a CI excluding 0. The only
  significant tree differences are in Recall@100 on biology (hybrid below bottom-up), consistent with Part 1's finding that the trees
  are near-copies.
- BM25 vs Pyserini's own BRIGHT reference (`pyserini/2cr/bright.yaml`): robotics 0.1091 and ThT 0.0214 / 0.1338 match
  exactly; biology is 0.1845 / 0.4209 here vs 0.1824 / 0.4205 in 2cr (difference not investigated; possibly excluded-id
  handling or query text).

![nDCG bars](figs/ndcg_bars.png)

## Part 3 — LATTICE `run.py` with an open LLM (Qwen3.5-4B)

**Setup.** `Qwen/Qwen3.5-4B` @ `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, bf16, non-thinking
(`--default-chat-template-kwargs '{"enable_thinking": false}'`), one vLLM 0.19.0 server on GPU 1 (RTX A4000) at 127.0.0.1:8000 with
`--gpu-memory-utilization 0.85 --max-model-len 32768 --max-num-seqs 64 --max-num-batched-tokens 4096 --seed 0`.
`run.py` unchanged, default search settings (`--num_iters 20`, B=2, ℓ=10, α=0.5, τ=5), `VLLM_BASE_URL=http://localhost:8000/v1`,
`WANDB_MODE=disabled`. run.py caps the client at 20 concurrent calls and sends no temperature, so vLLM's default T=1.0 applies.
Tokens are vLLM `/metrics` counter deltas around each run (run.py's vLLM path records none).

**Smoke test** (biology, hybrid, `--num_eval_samples 5`): 195 LLM calls, 15 parse failures (**7.7%**, below the 10% limit), so the model
was kept. The failures seen were (a) `relevance_scores` wrapped in an extra list level (`[[[3, 95], …]]`) and (b) one ~3K-token runaway
output that did not parse. run.py treats both as "Error parsing relevance scores" and skips that slate's scores.

#### LATTICE run.py with the local LLM (iteration 20)

| subset | tree | model | queries | nDCG@10 | Recall@100 | LLM calls | parse failures | wall time (min) | prompt tokens | generated tokens |
|---|---|---|---|---|---|---|---|---|---|---|
| biology | bottom-up | Qwen/Qwen3.5-4B | 50 | 55.81 | 77.11 | 1948 | 101 (5.2%) | 77 | 6,279,557 | 1,197,345 |
| biology | hybrid | Qwen/Qwen3.5-4B | 50 | 59.39 | 79.44 | 1946 | 162 (8.3%) | 84 | 7,223,840 | 1,202,590 |
| biology | hybrid | Qwen/Qwen3.5-4B | 5 | 51.04 | 62.00 | 195 | 15 (7.7%) | 13 | 655,559 | 103,341 |
| robotics | bottom-up | Qwen/Qwen3.5-4B | 50 | 35.53 | 63.14 | 1946 | 157 (8.1%) | 87 | 6,319,340 | 1,229,146 |
| robotics | hybrid | Qwen/Qwen3.5-4B | 50 | 29.52 | 57.24 | 1947 | 164 (8.4%) | 85 | 6,295,974 | 1,271,780 |
| theoremqa_theorems | top-down-after-dynamic-updates | Qwen/Qwen3.5-4B | 50 | 38.44 | 65.00 | 1949 | 112 (5.7%) | 115 | 10,518,066 | 1,403,516 |
| theoremqa_theorems | top-down | Qwen/Qwen3.5-4B | 50 | 34.13 | 62.00 | 1949 | 114 (5.8%) | 118 | 10,757,921 | 1,429,242 |

**Paired tree comparison** (same 50 queries, per-query difference at iteration 20; bootstrap seed 0, 10,000 resamples;
`results/part3/paired_tree_diff.json`):

| subset | tree B − tree A | metric | mean A | mean B | B − A | SE | 95% CI (bootstrap) | queries B better / A better |
|---|---|---|---|---|---|---|---|---|
| biology | hybrid − bottom-up | nDCG@10 | 55.81 | 59.39 | +3.58 | 4.65 | -5.44 … +12.52 | 21 / 16 |
| biology | hybrid − bottom-up | Recall@100 | 77.11 | 79.44 | +2.33 | 4.27 | -5.73 … +10.70 | 9 / 6 |
| robotics | hybrid − bottom-up | nDCG@10 | 35.53 | 29.52 | -6.01 | 4.75 | -15.22 … +3.15 | 10 / 19 |
| robotics | hybrid − bottom-up | Recall@100 | 63.14 | 57.24 | -5.89 | 7.94 | -21.11 … +9.40 | 10 / 13 |
| theoremqa_theorems | top-down-after-dynamic-updates − top-down | nDCG@10 | 34.13 | 38.44 | +4.31 | 2.72 | -0.99 … +9.61 | 13 / 7 |
| theoremqa_theorems | top-down-after-dynamic-updates − top-down | Recall@100 | 62.00 | 65.00 | +3.00 | 4.85 | -6.67 … +12.33 | 9 / 6 |

**Next to the paper** (paper numbers are on the full query set; ours on the first 50 queries, so they are indicative only):

| subset | paper, Qwen3.5-4B (Table 2) | ours, Qwen3.5-4B, released tree A | ours, released tree B | paper, Gemini-3-Flash bottom-up / top-down (Table 4) |
|---|---|---|---|---|
| biology | 53.3 | 55.81 (bottom-up) | 59.39 (hybrid) | 67.6 / 69.4 |
| robotics | 31.8 | 35.53 (bottom-up) | 29.52 (hybrid) | — |
| theoremqa_theorems | not compared (not in my notes) | 34.13 (top-down) | 38.44 (top-down, dyn-upd) | 33.5 / 46.0 |

**What Part 3 says**
- The LLM walker is far above every no-LLM method on the same 50 queries: biology 55.8–59.4 vs ≤ 19.0 (best embedding walker) and
  17.9 (BM25); robotics 29.5–35.5 vs ≤ 16.7; ThT 34.1–38.4 vs 31.9 (flat dense) and ≤ 29.1 (embedding walker). So the scorer, not the tree,
  is where most of the quality comes from, consistent with Part 1's oracle ceiling being saturated.
- The bottom-up vs hybrid ordering flips between biology and robotics, and ThT's two near-identical trees (identical descriptions, 1% of
  leaves moved) differ by 4.3 nDCG@10. That last gap is a direct estimate of run-to-run + tiny-perturbation noise, and it is as large as
  the "tree effects".
- Parse-failure rates were 5.2–8.4% in all six 50-query runs; no call failed outright.
- **Full query set: not run.** Scaling the measured 50-query wall times linearly gives an estimated 2.6–3.0 h per run (≈ 17 h for all six on
  one GPU). Each run fits the 8 h limit, but I stopped at n=50 to deliver the report; this is the obvious next step (NEXT.md, protocol §3).
- GPU time for Part 3: 10.1 GPU-hours on one A4000 (server up 20:02–00:48 and 00:51–06:11, including the OOM start attempt and one run
  stopped part-way and discarded; see "Deviations"). The seven recorded runs total 9.65 h of wall time, 48.05M prompt tokens and
  7.84M generated tokens.

---

## Round 2 — theoremqa_theorems, all 76 queries: noise floor, rewritten descriptions, a k-means tree, calibrated beam

**Protocol (deviations from the paper and from Part 3, all deliberate).** Same model, server and search settings as Part 3, plus
four default-off flags patched into the repo (`versions/lattice_round2.patch`, 4 files, +21/−3; default runs keep their behaviour and
result filenames):
- `--structured_output`: the vLLM call constrains output to the traversal JSON schema from `prompts.py`. The repo sent it as
  `extra_body['guided_json']`, which vLLM 0.19 **silently ignores** (its request model accepts unknown keys); the patch uses the current
  key `structured_outputs: {json: schema}`. Parse failures fell from 5.2–8.4% (Part 3) to 0.1–1.0%. The remaining ones are the model
  citing a slate index that does not exist, which a schema cannot prevent.
- `--llm_temperature 0` (the repo sends no temperature, so vLLM's default T=1.0 applied in Part 3).
- `--run_seed s`: re-seeds numpy and torch after `run.py`'s own `np.random.seed(42)`. numpy drives the calibration-anchor sample
  (`np.random.choice` in `get_step_prompts`) and the prompt watermark id. Seeds: A, B, C, D seed 0; A2 seed 1.
- `--calibrated_beam` (run D only): after each calibration fit, a node's path relevance is rebuilt from **calibrated** scores along the
  root-to-node path (`chain_path_rel_fn(calibrated, parent.path_relevance, α)`), following the paper's "we accumulate latent scores along
  the root-to-node path into a path-relevance score". Without the flag the beam uses raw scores (mismatch 5).

**Trees.**
- **A**: released `top-down`. **B**: A's structure, every internal description rewritten bottom-up (leaf-parents first) by Qwen3.5-4B.
- **C**: hierarchical k-means on the Part 2 Qwen3-Embedding-0.6B document vectors (`scripts/build_kmeans_tree.py`, `KMeans(n_init=4,
  random_state=0)` on L2-normalised vectors), matched to A's node counts at depth 1 (22) and depth 2 (252) and to A's number of
  leaf-parents (2,162), child counts allocated in proportion to cluster size; leaf clusters larger than A's largest branching (31) were
  split again (12 splits → 2,201 leaf-parents). Leaves are A's own leaf objects; descriptions written exactly as for B.
- **C came out depth 4 (every document at depth 4), A is depth 5.** A's documents sit at depths 3, 4 and 5 (1,139 / 20,588 / 2,112);
  C has one leaf-parent level for all of them. So A vs C changes the grouping *and* the depth profile; round 3 separates the two.
- **Descriptions (B and C)**: the paper's Figure 13 (Appendix D) bottom-up prompt, verbatim, decoded with its JSON schema enforced;
  the node description is the `summary` field. Each child text cut to 300 Qwen3.5 tokens and listed with the repo's
  `get_desc_str_from_list`; temperature 0, `max_tokens` 6144, 24 concurrent requests. A 40-node pilot gave 39/40 valid JSON on the
  first try, so the approved 150-word fallback prompt was used only as a fallback: a node is retried up to 3 times with a new watermark
  id (greedy decoding otherwise repeats the same runaway output), then falls back to the short prompt. First try valid: B 2,396/2,420
  (99.0%), C 2,437/2,475 (98.5%); fallback nodes B 5, C 8; failed nodes 0. A's root description was kept for B (the root is never shown
  in a slate); C's root is "Root Node".
- The first B description attempt crashed after 70.6 min (a single request waited past the 900 s client timeout with 48 requests in
  flight and the KV cache full). It was restarted from scratch with 24 concurrent requests, a 3,600 s timeout, per-node checkpoints and
  API errors counted as failed tries. The 70.6 min are **not** in the build-cost table below (`logs/round2_attempt1.log`).

#### LLM walker, theoremqa_theorems, all queries (Qwen3.5-4B, temperature 0, structured outputs, iteration 20)

| run | setting | nDCG@10 | Recall@100 | nDCG@10 − A [95% CI] | Recall@100 − A [95% CI] | LLM calls | parse failures | prompt tokens | generated tokens | wall time (min) |
|---|---|---|---|---|---|---|---|---|---|---|
| A | released top-down, seed 0 | 38.98 | 64.38 | — | — | 2964 | 5 (0.2%) | 14,776,999 | 1,805,184 | 136 |
| A2 | released top-down, seed 1 (noise floor) | 39.90 | 61.64 | +0.92 [-2.70, +5.02] | -2.74 [-8.77, +3.07] | 2964 | 8 (0.3%) | 15,210,876 | 1,837,956 | 137 |
| B | top-down structure, descriptions rewritten by Qwen3.5-4B | 40.69 | 65.84 | +1.71 [-2.91, +6.62] | +1.46 [-6.58, +9.43] | 2964 | 8 (0.3%) | 15,990,653 | 1,899,135 | 146 |
| C | hierarchical k-means, descriptions by Qwen3.5-4B | 27.84 | 43.77 | -11.14 [-19.02, -3.86] | -20.61 [-31.36, -10.20] | 2963 | 29 (1.0%) | 14,446,531 | 1,886,922 | 139 |
| D | released top-down, calibrated beam, seed 0 | 38.04 | 64.38 | -0.93 [-3.61, +1.73] | +0.00 [-5.26, +5.05] | 2964 | 4 (0.1%) | 15,971,405 | 1,860,548 | 132 |

#### Trees A, B, C: structure (Part 1) and embedding walker (Part 2), theoremqa_theorems, all queries

| tree | nodes | leaf-parents | max depth | median d1 subtrees | median LCA depth | oracle gold share N=5 / 10 / 20 | walker desc nDCG@10 (− A [95% CI]) | walker centroid nDCG@10 (− A [95% CI]) |
|---|---|---|---|---|---|---|---|---|
| A (top-down) | 26260 | 2162 | 5 | 1 | 3 | 93.4 / 100.0 / 100.0 | 22.11 | 30.72 |
| B (top-down-redesc) | 26260 | 2162 | 5 | 1 | 3 | 93.4 / 100.0 / 100.0 | 22.90 (+0.80 [-5.75, +7.66]) | 30.72 (+0.00 [+0.00, +0.00]) |
| C (kmeans) | 26315 | 2201 | 4 | 1 | 3 | 94.0 / 100.0 / 100.0 | 14.73 (-7.38 [-13.99, -1.30]) | 18.17 (-12.55 [-19.84, -5.48]) |

#### Build cost of the node descriptions (Qwen3.5-4B, 1× RTX A4000, Figure 13 prompt)

| tree | internal nodes described | LLM calls | fallback to short prompt | failed | prompt tokens | generated tokens | GPU-hours | per 100K docs (scaled linearly) |
|---|---|---|---|---|---|---|---|---|
| B | 2420 | 2458 | 5 | 0 | 6,127,372 | 3,514,985 | 2.20 | 9.2 GPU-h, 25.7M in / 14.7M out |
| C | 2475 | 2534 | 8 | 0 | 6,227,103 | 3,661,662 | 2.23 | 9.4 GPU-h, 26.1M in / 15.4M out |

k-means grouping for C: 17 s on CPU. Paper reference: about 6 h per 100K documents for its top-down build.

![LLM walker](figs/round2_llm.png)
![Trees A, B, C](figs/round2_trees.png)

#### Wrong turns (CPU only, from the saved round-2 search trees)

`scripts/wrong_turn.py` reads run.py's `all_eval_sample_dicts-*.pkl`. A node counts as *opened* if the walker expanded it (the LLM
scored its children). For each query, the **wrong-turn depth** is the shallowest depth (1 = children of the root) at which the query
has gold-path internal nodes and the walker opened none of them; "no wrong turn" means the walker opened the leaf-parent of every gold
document. Because opening is prefix-closed, this equals 1 + the deepest depth reached along any gold path. Cell = queries (share),
mean nDCG@10 of those queries. Gold documents sit at depth 3 or 4 in A/B and at depth 4 in C, so the last possible wrong turn is at depth 3 in all three.

| run | tree | wrong turn at depth 1 | wrong turn at depth 2 | wrong turn at depth 3 | no wrong turn (all gold leaf-parents opened) | reached ≥1 gold leaf-parent | wrong turn but reached some gold |
|---|---|---|---|---|---|---|---|
| A | top-down | 5 (7%), nDCG@10 0.0 | 1 (1%), nDCG@10 0.0 | 7 (9%), nDCG@10 17.5 | 63 (83%), nDCG@10 45.1 | 65 / 76 | 2 |
| B | top-down-redesc | 2 (3%), nDCG@10 0.0 | 6 (8%), nDCG@10 0.0 | 9 (12%), nDCG@10 13.6 | 59 (78%), nDCG@10 50.3 | 62 / 76 | 3 |
| C | kmeans | 17 (22%), nDCG@10 0.0 | 9 (12%), nDCG@10 0.0 | 6 (8%), nDCG@10 0.0 | 44 (58%), nDCG@10 48.1 | 44 / 76 | 0 |

![Wrong turns](figs/wrong_turn_ABC.png)

**What round 2 says**
- **Noise floor (A2 − A):** with temperature 0 and structured outputs, changing only the numpy seed moves nDCG@10 by +0.92
  [−2.70, +5.02] (26 of 76 queries change). Part 3's 4.3-point gap between ThT's two near-identical trees was at T=1.
- **Rewritten descriptions (B − A): +1.71 [−2.91, +6.62]** nDCG@10, inside the noise floor. A 4B model with the Figure 13 prompt writes
  descriptions as useful to the walker as the released ones; the embedding walker on B's descriptions agrees (+0.80 [−5.75, +7.66]).
- **k-means tree (C − A): −11.14 [−19.02, −3.86] nDCG@10 and −20.61 [−31.36, −10.20] Recall@100**, the only significant effect in
  this round. The oracle ceiling is the same (94.0 / 100 / 100% of gold at N=5/10/20; median one depth-1 subtree per query, LCA depth 3),
  so C is not less *reachable*. It is less *navigable*: both embedding walkers also lose on C (desc −7.38, centroid −12.55, CIs exclude 0),
  and the LLM walker leaves the gold path at depth 1 on 17/76 queries vs 5 (A) and 2 (B).
- **Calibrated beam (D − A): −0.93 [−3.61, +1.73]**, no measurable effect; Recall@100 identical on average (+0.00 [−5.26, +5.05]).
- **Build cost:** 2.20 (B) and 2.23 (C) GPU-hours on one RTX A4000 for 23,839 documents, about 6.1–6.2M prompt and 3.5–3.7M generated
  tokens, i.e. ≈ 9.2–9.4 GPU-h per 100K documents if it scales linearly, next to the paper's ~6 h per 100K for its top-down build
  (different model, hardware and API, so this is a scale comparison, not a like-for-like one). C's k-means grouping took 17 s on CPU.

---

## Round 3 — theoremqa_theorems, all 76 queries: separating upper levels, leaf groups and depth

**Protocol** identical to round 2 (Qwen3.5-4B, `--llm_temperature 0 --structured_output --run_seed 0`, Figure 13 descriptions with the
same settings and fallback, one A4000: GPU 2 this time, since GPUs 0 and 1 were in use by other users). Comparisons are paired against
**B** (A's structure with 4B-written descriptions), so description writer and model are the same in every row.

**Trees** (`scripts/build_round3_trees.py`, `results/round3/build_round3_trees.json`; 8 s on CPU; every document present exactly once,
no node with more than 31 children, A's largest branching):
- **E**: A's upper levels. Inside each of A's 246 grandparents of leaves, the documents under its leaf-parent children are regrouped with
  k-means into the same number of leaf-parents A had there (2,162 in total). Only 44 of A's leaf groups survive unchanged, and 42% of
  document pairs that share a group in A still share one in E.
- **F**: A's 2,162 leaf groups unchanged (asserted). Upper levels rebuilt by hierarchical k-means on the leaf-parent centroids: 22 / 252 /
  738 nodes at depths 1–3, leaf-parents at depth 4, every document at depth 5.
- **C5**: C's 2,201 leaf groups unchanged (asserted), upper levels rebuilt exactly as for F.
- k-means: `KMeans(n_init=4, random_state=0)` on L2-normalised Qwen3-Embedding-0.6B vectors, with a greedy capacity-constrained
  assignment (≤ 31 per cluster; identical to nearest-centroid assignment when no capacity binds). Child counts per parent are allocated in
  proportion to size. 738 = round(√(252 × 2,162)), because A has no single depth-3 count to copy.
- **Shape caveat:** F and C5 change the *shape* of the upper levels as well as their grouping: regular 22 / 252 / 738 / ~2,200 nodes per
  level with ~2.9 children per node at depths 2→3 and 3→4, against A's irregular shape (leaf-parents at depths 2/3/4, documents at
  depths 3/4/5). C5 − C tests adding a level within the regular k-means shape; it does not test A's irregular shape against a regular one.

#### LLM walker, theoremqa_theorems, all 76 queries (Qwen3.5-4B, temperature 0, structured outputs, --run_seed 0, iteration 20)

| run | tree | upper levels | leaf groups | doc depth | nDCG@10 | Recall@100 | nDCG@10 − B [95% CI] | Recall@100 − B [95% CI] | LLM calls | parse failures | prompt tokens | generated tokens | wall time (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B | top-down-redesc | A | A | A (2-5) | 40.69 | 65.84 | — | — | 2964 | 8 (0.3%) | 15,990,653 | 1,899,135 | 146 |
| C | kmeans | k-means | k-means | 4 | 27.84 | 43.77 | -12.85 [-21.14, -4.88]* | -22.07 [-33.11, -11.03]* | 2963 | 29 (1.0%) | 14,446,531 | 1,886,922 | 139 |
| C5 | kmeans-d5 | k-means | k-means (= C) | 5 | 29.19 | 47.56 | -11.50 [-18.60, -4.95]* | -18.28 [-29.79, -6.66]* | 2963 | 19 (0.6%) | 10,121,564 | 1,718,915 | 122 |
| E | td-kmleaves | A | k-means | A (2-5) | 40.88 | 63.39 | +0.19 [-3.85, +3.93] | -2.44 [-10.84, +5.70] | 2964 | 15 (0.5%) | 16,342,645 | 1,854,178 | 133 |
| F | kmupper-tdleaves | k-means | A | 5 | 35.49 | 51.80 | -5.20 [-10.68, -0.40]* | -14.04 [-23.46, -4.61]* | 2963 | 14 (0.5%) | 9,999,026 | 1,591,552 | 105 |

`*` = 95% CI excludes 0. Paired bootstrap over the 76 queries (seed 0, 10,000 resamples). B and C are the round-2 runs.

#### 2×2 contrasts (LLM walker, paired 95% CI, second minus first)

| what changes | runs | nDCG@10 diff [95% CI] | Recall@100 diff [95% CI] |
|---|---|---|---|
| leaf groups, under A upper levels | E − B | +0.19 [-3.85, +3.93] | -2.44 [-10.84, +5.70] |
| leaf groups, under k-means upper levels (depth 5) | C5 − F | -6.30 [-12.64, -0.57]* | -4.24 [-14.36, +5.66] |
| upper levels, with A leaf groups | F − B | -5.20 [-10.68, -0.40]* | -14.04 [-23.46, -4.61]* |
| upper levels, with k-means leaf groups | C5 − E | -11.69 [-19.39, -4.47]* | -15.84 [-25.97, -6.01]* |
| depth 4 → 5, same k-means leaf groups | C5 − C | +1.35 [-6.61, +9.46] | +3.79 [-7.39, +14.65] |

#### 2×2 main effects, interaction, and depth (LLM walker, per-query contrasts, paired 95% CI)

| effect | per-query contrast | nDCG@10 [95% CI] | Recall@100 [95% CI] |
|---|---|---|---|
| main effect: upper levels (k-means − A) | [(F + C5) − (B + E)] / 2 | -8.44 [-14.05, -3.32]* | -14.94 [-22.68, -7.17]* |
| main effect: leaf groups (k-means − A) | [(E + C5) − (B + F)] / 2 | -3.06 [-6.86, +0.46] | -3.34 [-10.14, +3.56] |
| interaction: upper × leaf groups | (C5 − F) − (E − B) | -6.49 [-13.92, +0.27] | -1.80 [-13.97, +10.42] |
| depth 4 → 5 (same k-means leaf groups) | C5 − C | +1.35 [-6.61, +9.46] | +3.79 [-7.39, +14.65] |

Reading rule (agreed before the results): C5 − C = +1.35 nDCG@10, under the ~4-point noise level, so the upper-levels main effect is read as an effect of **grouping**.

Shape caveat: F and C5 do not only swap in k-means upper levels; they also change the *shape* of the upper levels. Their upper levels are regular, 22 / 252 / 738 / 2,162 (F) or 2,201 (C5) nodes at depths 1–4 with every document at depth 5, while A's (B, E) are irregular: 22 / 252 nodes at depths 1–2, then leaf-parents at depths 2, 3 and 4 (64 / 1,876 / 222) and documents at depths 3, 4 and 5 (1,139 / 20,588 / 2,112). The depth-3 count 738 is the geometric mean of 252 and 2,162, so F and C5 have ~2.9 children per node at depths 2→3 and 3→4, where A's depth-2 nodes have ~12 children and most of its depth-3 nodes are already leaf-parents. The 'upper levels' main effect therefore mixes how the upper levels group things with their shape and with narrower slates near the bottom.

#### Trees B, C, C5, E, F: structure (Part 1) and embedding walker (Part 2), theoremqa_theorems, all queries

| tree | nodes | internal | leaf-parents | max depth | median d1 subtrees | median LCA depth | oracle gold share N=5 / 10 / 20 | walker desc nDCG@10 (− B [95% CI]) | walker centroid nDCG@10 (− B [95% CI]) |
|---|---|---|---|---|---|---|---|---|---|
| B (top-down-redesc) | 26260 | 2421 | 2162 | 5 | 1 | 3 | 93.4 / 100.0 / 100.0 | 22.90 | 30.72 |
| C (kmeans) | 26315 | 2476 | 2201 | 4 | 1 | 3 | 94.0 / 100.0 / 100.0 | 14.73 (-8.18 [-14.99, -1.86]*) | 18.17 (-12.55 [-19.84, -5.48]*) |
| C5 (kmeans-d5) | 27053 | 3214 | 2201 | 5 | 1 | 4 | 88.1 / 100.0 / 100.0 | 5.93 (-16.98 [-24.80, -10.07]*) | 16.98 (-13.73 [-20.28, -7.91]*) |
| E (td-kmleaves) | 26260 | 2421 | 2162 | 5 | 1 | 3 | 93.4 / 100.0 / 100.0 | 29.79 (+6.89 [+0.69, +13.44]*) | 31.09 (+0.37 [-4.04, +4.93]) |
| F (kmupper-tdleaves) | 27014 | 3175 | 2162 | 5 | 1 | 4 | 87.4 / 98.7 / 100.0 | 16.83 (-6.08 [-13.37, +1.03]) | 17.65 (-13.07 [-20.04, -6.65]*) |

#### Wrong turns (shallowest depth where the walker opened no node on any gold path; definition in results/round2/wrong_turn.json)

| run | tree | wrong turn at depth 1 | wrong turn at depth 2 | wrong turn at depth 3 | wrong turn at depth 4 | no wrong turn (all gold leaf-parents opened) | reached ≥1 gold leaf-parent | wrong turn but reached some gold |
|---|---|---|---|---|---|---|---|---|
| B | top-down-redesc | 2 (3%), nDCG@10 0.0 | 6 (8%), nDCG@10 0.0 | 9 (12%), nDCG@10 13.6 | 0 (0%) | 59 (78%), nDCG@10 50.3 | 62 / 76 | 3 |
| C | kmeans | 17 (22%), nDCG@10 0.0 | 9 (12%), nDCG@10 0.0 | 6 (8%), nDCG@10 0.0 | 0 (0%) | 44 (58%), nDCG@10 48.1 | 44 / 76 | 0 |
| C5 | kmeans-d5 | 8 (11%), nDCG@10 0.0 | 8 (11%), nDCG@10 0.0 | 10 (13%), nDCG@10 0.0 | 5 (7%), nDCG@10 0.0 | 45 (59%), nDCG@10 49.3 | 45 / 76 | 0 |
| E | td-kmleaves | 2 (3%), nDCG@10 0.0 | 7 (9%), nDCG@10 0.0 | 10 (13%), nDCG@10 12.3 | 0 (0%) | 57 (75%), nDCG@10 52.4 | 60 / 76 | 3 |
| F | kmupper-tdleaves | 2 (3%), nDCG@10 0.0 | 9 (12%), nDCG@10 0.0 | 7 (9%), nDCG@10 0.0 | 10 (13%), nDCG@10 0.0 | 48 (63%), nDCG@10 56.2 | 48 / 76 | 0 |


#### Build cost of the node descriptions (Qwen3.5-4B, 1× RTX A4000, Figure 13 prompt)

| tree | internal nodes described | LLM calls | fallback to short prompt | failed | prompt tokens | generated tokens | GPU-hours | per 100K docs (scaled linearly) |
|---|---|---|---|---|---|---|---|---|
| B | 2420 | 2458 | 5 | 0 | 6,127,372 | 3,514,985 | 2.20 | 9.2 GPU-h, 25.7M in / 14.7M out |
| C | 2475 | 2534 | 8 | 0 | 6,227,103 | 3,661,662 | 2.23 | 9.4 GPU-h, 26.1M in / 15.4M out |
| C5 | 3213 | 3267 | 9 | 0 | 6,625,445 | 3,983,537 | 2.33 | 9.8 GPU-h, 27.8M in / 16.7M out |
| E | 2420 | 2462 | 5 | 0 | 6,151,013 | 3,519,081 | 2.24 | 9.4 GPU-h, 25.8M in / 14.8M out |
| F | 3174 | 3230 | 12 | 0 | 6,592,581 | 3,983,691 | 2.46 | 10.3 GPU-h, 27.7M in / 16.7M out |

k-means grouping for E, F, C5: 8 s on CPU in total (C: 17 s). Paper reference: about 6 h per 100K documents for its top-down build.

![LLM walker by tree](figs/round3_llm.png)
![Trees: oracle and embedding walker](figs/round3_trees.png)
![Wrong turns by tree](figs/round3_wrong_turn.png)

(In the oracle panel B's curve lies under E's: same structure.)

**What round 3 says** (C5 − C first, as agreed)
- **Depth: C5 − C = +1.35 [−6.61, +9.46] nDCG@10**, below the ~4-point seed-to-seed noise level, so by the rule fixed before the
  results the upper-levels effect below is read as **grouping**. The CI is wide (it does not exclude a depth effect of up to ~9 points),
  and the shape caveat above still applies.
- **Upper levels matter, leaf groups barely do.** Main effect of k-means upper levels: **−8.44 [−14.05, −3.32]** nDCG@10, −14.94
  [−22.68, −7.17] Recall@100. Main effect of k-means leaf groups: −3.06 [−6.86, +0.46]. Under A's upper levels, swapping in k-means leaf
  groups changes nothing (E − B +0.19 [−3.85, +3.93]).
- **Interaction −6.49 [−13.92, +0.27]** (borderline): k-means leaf groups hurt only under k-means upper levels (C5 − F −6.30
  [−12.64, −0.57]), i.e. the two cheap halves compound.
- **Reachability is still not the issue:** the oracle reaches 100% of gold by N=12 for every tree. F and C5, one level deeper, start slower
  (87–88% at N=5 vs 93–94%).
- **Where F and C5 lose:** F leaves the gold path at depth 1 on only 2/76 queries (as B), but on 9 at depth 2 and 10 at depth 4, its
  leaf-parent level, where it chooses among ~2.9 sibling leaf-parents. C5 halves C's depth-1 losses (8 vs 17) but adds losses at depths 3–4.
- **Embedding walkers point the same way:** E ≈ B on centroid vectors (31.09 vs 30.72; E's desc vectors are better, +6.89 [+0.69, +13.44]),
  while F and C5 lose ~13–14 nDCG@10 on centroid vectors.
- **Cost:** descriptions E 2.24, F 2.46, C5 2.33 GPU-h. F and C5 runs used ~37% fewer prompt tokens than B (10.0–10.1M vs 16.0M; smaller
  slates) and less time (105 / 122 vs 146 min). Round 3 took 13.3 h of wall time (Dec 4 21:00 → Dec 5 10:17), within the 14–15.5 h estimate.

---

## Round 4 — shape control on theoremqa_theorems; biology and robotics on all queries

**Protocol** identical to rounds 2–3 (Qwen3.5-4B @ 851bf6e8 on vLLM 0.19.0, `--llm_temperature 0 --structured_output`, `--run_seed 0`
unless noted, iteration 20, Figure 13 descriptions with the same settings and fallback). Two vLLM servers this time, one per idle
GPU: port 8000 on GPU 1 (`scripts/run_round4_gpuA.sh`: G descriptions, G runs, robotics hybrid, G embeddings/diagnostics/walkers,
report) and port 8001 on GPU 2 (`scripts/run_round4_gpuB.sh`: biology runs, robotics bottom-up). GPU 0 was left alone. Wall time
Dec 6 00:07 → 13:47 (13.7 h; GPU 2 finished at 10:37). Logs: `logs/round4_gpuA.log`, `logs/round4_gpuB.log`.

**(A) Trees G-cen and G-desc** (`scripts/build_round4_trees.py`, `results/round4/build_round4_trees.json`; 15 s on CPU). Both keep A's
(= B's) topology above the documents node for node (every upper node's child count and depth; leaf-parent slots 64 / 1,876 / 222 at
depths 2 / 3 / 4; asserted), A's 2,162 leaf-parent groups (asserted) and B's leaf-parent descriptions (asserted). Only which leaf-parent
sits in which slot changes. Placement is top-down: at each upper node, its leaf-parents are split among its children by size-constrained
k-means (exact sizes, solved as a linear assignment with each child's column repeated by its number of leaf-parent slots), so subtree
sizes match A's **in leaf-parents** at every node. Vectors: G-cen = centroid of the leaf-parent's document embeddings (as for F);
G-desc = Qwen3-Embedding-0.6B embedding of the leaf-parent's B description. The 258 upper nodes were then described from scratch with
Figure 13 (`describe_tree.py --keep_height1`, leaf-parent descriptions kept).
- **Deviation, reported:** sizes are matched in leaf-parents, not documents. A leaf-parent keeps its own size, so the document-depth
  histogram shifts: documents at depths 3 / 4 / 5 are A 1,139 / 20,588 / 2,112, G-cen 655 / 20,477 / 2,707, G-desc 661 / 20,558 / 2,620.
  Matching documents exactly as well is not possible without splitting A's groups.
- How far placement moved from A: 47% (G-cen) / 43% (G-desc) of leaf-parent pairs that share a depth-1 subtree in A still share one;
  78% / 76% of leaf-parents sit at the same depth as in A.

**(B) Biology and robotics**: the released `bottom-up` and `hybrid` trees, all queries (103 / 101), seed 0. The seed-1 rule from NEXT.md
(fixed before the runs: add a hybrid seed-1 run if |bottom-up − hybrid| < 4 nDCG@10, or if the CI excludes 0 with its nearest bound
within 1 point of 0; `scripts/seed1_rule.py`, `results/round4/seed1_rule_<subset>.json`) triggered on **both** subsets, so each has a
hybrid seed-1 run (HY2). Parse failures stayed at 0.2–1.7% of LLM calls.

#### (A) theoremqa_theorems, all 76 queries: shape control (Qwen3.5-4B, T=0, structured outputs, --run_seed 0, iteration 20)

| run | tree | what it is | nDCG@10 | Recall@100 | nDCG@10 − B [95% CI] | Recall@100 − B [95% CI] | LLM calls | parse failures | prompt tokens | generated tokens | wall time (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B | top-down-redesc | A's topology and leaf-parents, A's placement (B descriptions) | 40.69 | 65.84 | — | — | 2964 | 8 (0.3%) | 15,990,653 | 1,899,135 | 146 |
| F | kmupper-tdleaves | A's leaf-parents, k-means upper levels, regular depth-5 shape | 35.49 | 51.80 | -5.20 [-10.68, -0.40]* | -14.04 [-23.46, -4.61]* | 2963 | 14 (0.5%) | 9,999,026 | 1,591,552 | 105 |
| G-cen | g-cen | A's topology and leaf-parents, placement by k-means on leaf-parent centroids | 41.27 | 61.89 | +0.58 [-4.37, +5.68] | -3.95 [-13.38, +5.04] | 2964 | 20 (0.7%) | 15,749,954 | 1,904,358 | 144 |
| G-desc | g-desc | A's topology and leaf-parents, placement by k-means on B leaf-parent description embeddings | 29.09 | 45.44 | -11.60 [-20.09, -3.88]* | -20.39 [-31.14, -9.76]* | 2963 | 12 (0.4%) | 15,215,736 | 1,902,164 | 140 |

`*` = 95% CI excludes 0 (paired bootstrap over queries, seed 0, 10,000 resamples). B and F are the round-2/3 runs.

#### (A) Contrasts (LLM walker, paired 95% CI, second minus first)

| what changes | runs | nDCG@10 diff [95% CI] | Recall@100 diff [95% CI] |
|---|---|---|---|
| placement by k-means, A's shape kept (grouping at fixed shape) | G-cen − B | +0.58 [-4.37, +5.68] | -3.95 [-13.38, +5.04] |
| shape, with a k-means top: A's irregular shape vs F's regular depth-5 shape | G-cen − F | +5.78 [-1.11, +12.80] | +10.09 [+1.21, +19.19]* |
| clustering vectors: description embeddings vs centroids | G-desc − G-cen | -12.18 [-20.87, -4.10]* | -16.45 [-27.30, -5.92]* |

#### (A) Trees: structure (Part 1) and embedding walker (Part 2), theoremqa_theorems, all queries

| tree | nodes | leaf-parents | max depth | median d1 subtrees | median LCA depth | oracle gold share N=5 / 10 / 20 | walker desc nDCG@10 (− B [95% CI]) | walker centroid nDCG@10 (− B [95% CI]) |
|---|---|---|---|---|---|---|---|---|
| B (top-down-redesc) | 26260 | 2162 | 5 | 1 | 3 | 93.4 / 100.0 / 100.0 | 22.90 | 30.72 |
| F (kmupper-tdleaves) | 27014 | 2162 | 5 | 1 | 4 | 87.4 / 98.7 / 100.0 | 16.83 (-6.08 [-13.37, +1.03]) | 17.65 (-13.07 [-20.04, -6.65]*) |
| G-cen (g-cen) | 26260 | 2162 | 5 | 1 | 3 | 90.7 / 100.0 / 100.0 | 14.38 (-8.52 [-15.54, -2.14]*) | 24.75 (-5.97 [-10.79, -1.76]*) |
| G-desc (g-desc) | 26260 | 2162 | 5 | 1 | 3 | 89.4 / 100.0 / 100.0 | 10.60 (-12.30 [-19.17, -6.34]*) | 20.07 (-10.65 [-17.39, -4.42]*) |

#### (A) Wrong turns (definition as in round 2)

| run | tree | wrong turn at depth 1 | wrong turn at depth 2 | wrong turn at depth 3 | wrong turn at depth 4 | no wrong turn (all gold leaf-parents opened) | reached ≥1 gold leaf-parent | wrong turn but reached some gold |
|---|---|---|---|---|---|---|---|---|
| B | top-down-redesc | 2 (3%), nDCG@10 0.0 | 6 (8%), nDCG@10 0.0 | 9 (12%), nDCG@10 13.6 | 0 (0%) | 59 (78%), nDCG@10 50.3 | 62 / 76 | 3 |
| F | kmupper-tdleaves | 2 (3%), nDCG@10 0.0 | 9 (12%), nDCG@10 0.0 | 7 (9%), nDCG@10 0.0 | 10 (13%), nDCG@10 0.0 | 48 (63%), nDCG@10 56.2 | 48 / 76 | 0 |
| Gcen | g-cen | 3 (4%), nDCG@10 0.0 | 9 (12%), nDCG@10 0.0 | 5 (7%), nDCG@10 0.0 | 5 (7%), nDCG@10 8.8 | 54 (71%), nDCG@10 57.3 | 59 / 76 | 5 |
| Gdesc | g-desc | 7 (9%), nDCG@10 0.0 | 11 (14%), nDCG@10 0.0 | 16 (21%), nDCG@10 6.8 | 5 (7%), nDCG@10 17.0 | 37 (49%), nDCG@10 54.5 | 43 / 76 | 6 |


#### (A) Build cost: Figure 13 descriptions for the upper nodes only (leaf-parent descriptions reused from B)

| tree | upper nodes described | LLM calls | fallback to short prompt | failed | prompt tokens | generated tokens | GPU-hours |
|---|---|---|---|---|---|---|---|
| G-cen | 258 | 258 | 0 | 0 | 551,459 | 381,788 | 0.24 |
| G-desc | 258 | 261 | 1 | 0 | 554,912 | 399,634 | 0.32 |

Placement (CPU, 15 s for both): share of leaf-parent pairs under the same depth-1 node in A that stay together: G-cen 47%, G-desc 43%; leaf-parents at the same depth as in A: 78% / 76%. Documents per depth 3 / 4 / 5: A 1,139 / 20,588 / 2,112, G-cen 655 / 20,477 / 2,707, G-desc 661 / 20,558 / 2,620.

#### (B) biology, all 103 queries: released bottom-up vs hybrid (round-2 protocol: Qwen3.5-4B, T=0, structured outputs)

| run | tree | seed | nDCG@10 | Recall@100 | − hybrid seed 0: nDCG@10 [95% CI] | Recall@100 [95% CI] | LLM calls | parse failures | prompt tokens | generated tokens | wall time (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| HY | hybrid | 0 | 59.76 | 76.53 | — | — | 4017 | 23 (0.6%) | 13,987,845 | 2,441,424 | 152 |
| BU | bottom-up | 0 | 59.60 | 78.71 | -0.16 [-4.65, +4.33] | +2.18 [-3.17, +7.65] | 4017 | 10 (0.2%) | 12,456,985 | 2,417,515 | 134 |
| HY2 | hybrid | 1 | 56.97 | 74.69 | -2.78 [-6.62, +0.79] | -1.84 [-6.34, +2.56] | 4017 | 33 (0.8%) | 13,951,642 | 2,436,891 | 149 |

Seed-1 rule (NEXT.md, fixed before the runs): bottom-up − hybrid = -0.16 [-4.65, +4.33] → seed-1 run **yes** (yes if |difference| < 4 nDCG@10, or the CI excludes 0 with its nearest bound within 1 point of 0).

Context: Part 3 (T=1, unconstrained JSON, first 50 queries): bottom-up 55.81, hybrid 59.39; paper Table 2, Qwen3.5-4B: 53.3; embedding walker bottom-up desc / centroid 16.96 / 14.71; embedding walker hybrid desc / centroid 17.58 / 13.56.

#### (B) robotics, all 101 queries: released bottom-up vs hybrid (round-2 protocol: Qwen3.5-4B, T=0, structured outputs)

| run | tree | seed | nDCG@10 | Recall@100 | − hybrid seed 0: nDCG@10 [95% CI] | Recall@100 [95% CI] | LLM calls | parse failures | prompt tokens | generated tokens | wall time (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| HY | hybrid | 0 | 37.07 | 56.15 | — | — | 3939 | 39 (1.0%) | 12,478,523 | 2,705,733 | 242 |
| BU | bottom-up | 0 | 37.81 | 62.63 | +0.74 [-5.67, +7.10] | +6.48 [-1.84, +15.02] | 3939 | 68 (1.7%) | 13,319,849 | 2,447,559 | 182 |
| HY2 | hybrid | 1 | 36.32 | 60.28 | -0.75 [-7.27, +5.79] | +4.13 [-2.52, +10.86] | 3938 | 30 (0.8%) | 12,394,031 | 2,684,356 | 244 |

Seed-1 rule (NEXT.md, fixed before the runs): bottom-up − hybrid = +0.74 [-5.67, +7.10] → seed-1 run **yes** (yes if |difference| < 4 nDCG@10, or the CI excludes 0 with its nearest bound within 1 point of 0).

Context: Part 3 (T=1, unconstrained JSON, first 50 queries): bottom-up 35.53, hybrid 29.52; paper Table 2, Qwen3.5-4B: 31.8; embedding walker bottom-up desc / centroid 16.15 / 14.09; embedding walker hybrid desc / centroid 15.17 / 16.20.

![ThT: same topology, different placement](figs/round4_tht.png)
![Wrong turns, B / F / G-cen / G-desc](figs/round4_wrong_turn.png)
![Biology and robotics, bottom-up vs hybrid](figs/round4_bio_rob.png)

**What round 4 says** (labels added on Dec 7: G-cen − B no difference, bounded (loss > 3.5 ruled out); G-cen − F suggestive;
G-desc − B suggestive on nDCG@10, established on Recall@100; see "Robustness and evidence labels")
- **Placement by k-means on centroids, with A's shape kept, costs nothing:** G-cen − B = +0.58 [−4.37, +5.68] nDCG@10 (Recall@100
  −3.95 [−13.38, +5.04]), even though only 47% of A's depth-1 co-memberships survive and every upper description is new.
- **So round 3's upper-levels loss was mostly shape, not grouping:** G-cen − F = +5.78 [−1.11, +12.80] nDCG@10, +10.09 [+1.21, +19.19]
  Recall@100 (CI excludes 0). Both trees have k-means upper levels over the same leaf-parents; only A's irregular shape vs F's regular
  depth-5 shape differs. This revises the round-3 reading ("grouping"), which rested on C5 − C, a test within the regular shape.
- **The clustering vectors matter a lot:** G-desc − G-cen = −12.18 [−20.87, −4.10] nDCG@10; G-desc − B = −11.60 [−20.09, −3.88], as
  low as the k-means tree C (27.84). Placing leaf-parents by their 4B-written descriptions instead of their documents breaks the tree.
- **Wrong turns follow the scores:** G-desc leaves the gold path early far more often (depth 1–3: 34 of 76 queries vs B 17, G-cen 17)
  and reaches a gold leaf-parent on 43/76 queries (B 62, G-cen 59). The oracle still reaches 100% of gold by N=10 on all trees.
- **Embedding walkers disagree with the LLM walker on G-cen:** both centroid (−5.97 [−10.79, −1.76]) and description walkers (−8.52)
  score G-cen below B, while the LLM walker does not; the LLM recovers from placements a cosine walker cannot.
- **Biology and robotics: bottom-up and hybrid are indistinguishable on all queries.** Bottom-up − hybrid: biology −0.16 [−4.65, +4.33],
  robotics +0.74 [−5.67, +7.10] nDCG@10. Both are smaller than the seed-to-seed change of the hybrid run itself (HY2 − HY: biology −2.78
  [−6.62, +0.79], robotics −0.75 [−7.27, +5.79]). The paper's Table 4 direction (bottom-up worse) is not reproduced with the released
  trees and Qwen3.5-4B; note the paper's comparison is bottom-up vs *top-down*, which is not released for these subsets.
- **Against the paper's Table 2 (Qwen3.5-4B, all queries):** biology 56.97–59.76 vs 53.3; robotics 36.32–37.81 vs 31.8. T=0 with
  structured outputs is at or above the paper's open-model level.
- **Cost:** G upper-node descriptions 0.24 / 0.32 GPU-h (258 nodes each); LLM runs 140–144 min (ThT), 134–152 min (biology), 182–244
  min (robotics).

---

## Round 5 — fully cheap tree with A's shape (H) and a random-placement placebo (R), theoremqa_theorems

**Protocol** identical to rounds 2–4 (Qwen3.5-4B @ 851bf6e8 on vLLM 0.19.0, `--llm_temperature 0 --structured_output`, iteration 20,
all 76 queries, Figure 13 descriptions with the same settings and fallback). Two vLLM servers on idle GPUs 1 (port 8000, H) and 2
(port 8001, R, then G-cen run seed 1); GPU 0 left alone. Driver `scripts/run_round5_gpu.sh <gpu> <H|R>`; logs `logs/round5_H.log`,
`logs/round5_R.log`. Wall time Dec 6 16:54 (CPU tree build) → 23:22 (ALL DONE), inside the 23:30 target. All three LLM runs exit 0.

**Trees** (`scripts/build_round5_trees.py`, `results/round5/build_round5_trees.json`; 594 s on CPU for both). Checks, all asserted:
every one of the 23,839 documents appears exactly once (H, R); the topology above the documents equals A's node for node (H, R).
- **H (fully cheap, A's shape):** every grouping, from the root down to the leaf-parent groups, is size-constrained top-down k-means on
  the Qwen3-Embedding-0.6B document vectors (`KMeans(n_init=4, random_state=0)` init, then exact-size assignment), with each child's size
  = A's **document** count for that slot (asserted for every internal node). No LLM grouping anywhere; all 2,420 internal descriptions
  written with Figure 13. Documents per depth 3 / 4 / 5 equal A's (1,139 / 20,588 / 2,112). 259 k-means splits, mean 3.5 rounds;
  **one split hit the 30-round cap without converging** (its last assignment is used; reported, not forced). 0 of 2,162 leaf-parent groups
  are identical to A's; 14.4% of document pairs that share a leaf-parent in A share one in H; 35.9% of pairs sharing a depth-1 subtree
  in A still do (G-cen 46.5%).
- **R (placebo):** A's topology, A's 2,162 leaf-parent groups and B's leaf-parent descriptions (asserted); leaf-parents placed into A's
  slots at random (`np.random.default_rng(0).permutation`, filled in DFS order), with every node's leaf-parent count equal to G-cen's and
  A's (asserted). Only the 258 upper nodes were described (`--keep_height1`). 6.8% of depth-1 co-memberships survive; 77% of
  leaf-parents sit at the same depth as in A, so documents per depth shift (647 / 20,586 / 2,606).
- **G-cen2:** the round-4 G-cen tree run again with `--run_seed 1`; launched because the projected end (22:04) was before 01:00.
- **Unexplained, reported:** H's LLM run took 243 min against 105–157 min for every other ThT run in rounds 2–5, with only 7% more
  prompt tokens than B. GPU 1 was idle at launch; the cause was not investigated. Wall time for H is therefore not comparable.

#### theoremqa_theorems, all 76 queries (Qwen3.5-4B, T=0, structured outputs, iteration 20)

| run | tree | what it is | run seed | nDCG@10 | Recall@100 | nDCG@10 − B [95% CI] | Recall@100 − B [95% CI] | LLM calls | parse failures | prompt tokens | generated tokens | wall time (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B | top-down-redesc | A's topology, groups and placement; Qwen3.5-4B descriptions (reference) | 0 | 40.69 | 65.84 | — | — | 2964 | 8 (0.3%) | 15,990,653 | 1,899,135 | 146 |
| G-cen | g-cen | A's topology and leaf-parent groups; placement by k-means on leaf-parent centroids (seed 0 run) | 0 | 41.27 | 61.89 | +0.58 [-4.37, +5.68] | -3.95 [-13.38, +5.04] | 2964 | 20 (0.7%) | 15,749,954 | 1,904,358 | 144 |
| G-cen2 | g-cen | G-cen, run seed 1 | 1 | 39.22 | 61.50 | -1.47 [-5.53, +2.39] | -4.34 [-14.14, +5.26] | 2964 | 32 (1.1%) | 16,066,249 | 1,964,732 | 157 |
| H | h | A's topology and document count per node; every grouping by k-means on document vectors | 0 | 37.19 | 60.71 | -3.50 [-11.18, +3.71] | -5.12 [-16.34, +6.03] | 2964 | 36 (1.2%) | 17,186,458 | 2,194,320 | 243 |
| R | r | A's topology and leaf-parent groups (B descriptions); random placement, seed 0 | 0 | 26.91 | 38.80 | -13.78 [-22.48, -5.30]* | -27.04 [-39.69, -13.82]* | 2963 | 36 (1.2%) | 12,467,777 | 2,051,596 | 134 |

`*` = 95% CI excludes 0 (paired bootstrap over queries, seed 0, 10,000 resamples). B and G-cen are the round-2/4 runs.

#### Contrasts (LLM walker, paired 95% CI, second minus first)

| what changes | runs | nDCG@10 diff [95% CI] | Recall@100 diff [95% CI] |
|---|---|---|---|
| k-means bottom groups instead of A's, under a k-means top, A's shape (H: document counts matched; G-cen: leaf-parent counts) | H − G-cen | -4.08 [-12.64, +4.10] | -1.17 [-12.14, +9.65] |
| random vs k-means placement of A's leaf-parents, A's shape | R − G-cen | -14.35 [-22.92, -6.22]* | -23.09 [-36.25, -9.49]* |
| run seed 1 vs 0 on G-cen (noise) | G-cen2 − G-cen | -2.04 [-6.26, +1.83] | -0.39 [-7.96, +7.27] |
| fully cheap tree with A's shape vs reference | H − B | -3.50 [-11.18, +3.71] | -5.12 [-16.34, +6.03] |
| random placement vs A's placement | R − B | -13.78 [-22.48, -5.30]* | -27.04 [-39.69, -13.82]* |

#### Trees: structure (Part 1) and embedding walker (Part 2), all queries

| tree | nodes | leaf-parents | max depth | median d1 subtrees | median LCA depth | oracle gold share N=5 / 10 / 20 | walker desc nDCG@10 (− B [95% CI]) | walker centroid nDCG@10 (− B [95% CI]) |
|---|---|---|---|---|---|---|---|---|
| B (top-down-redesc) | 26260 | 2162 | 5 | 1 | 3 | 93.4 / 100.0 / 100.0 | 22.90 | 30.72 |
| G-cen (g-cen) | 26260 | 2162 | 5 | 1 | 3 | 90.7 / 100.0 / 100.0 | 14.38 (-8.52 [-15.54, -2.14]*) | 24.75 (-5.97 [-10.79, -1.76]*) |
| H (h) | 26260 | 2162 | 5 | 1 | 3 | 94.7 / 100.0 / 100.0 | 19.92 (-2.98 [-10.24, +4.21]) | 24.79 (-5.93 [-13.21, +0.83]) |
| R (r) | 26260 | 2162 | 5 | 1 | 3 | 87.4 / 100.0 / 100.0 | 2.63 (-20.27 [-27.94, -13.21]*) | 6.12 (-24.59 [-33.20, -16.58]*) |

#### Wrong turns (definition as in round 2)

| run | tree | wrong turn at depth 1 | wrong turn at depth 2 | wrong turn at depth 3 | wrong turn at depth 4 | no wrong turn (all gold leaf-parents opened) | reached ≥1 gold leaf-parent | wrong turn but reached some gold |
|---|---|---|---|---|---|---|---|---|
| B | top-down-redesc | 2 (3%), nDCG@10 0.0 | 6 (8%), nDCG@10 0.0 | 9 (12%), nDCG@10 13.6 | 0 (0%) | 59 (78%), nDCG@10 50.3 | 62 / 76 | 3 |
| Gcen | g-cen | 3 (4%), nDCG@10 0.0 | 9 (12%), nDCG@10 0.0 | 5 (7%), nDCG@10 0.0 | 5 (7%), nDCG@10 8.8 | 54 (71%), nDCG@10 57.3 | 59 / 76 | 5 |
| Gcen2 | g-cen | 3 (4%), nDCG@10 0.0 | 11 (14%), nDCG@10 0.0 | 3 (4%), nDCG@10 0.0 | 5 (7%), nDCG@10 9.3 | 54 (71%), nDCG@10 54.3 | 59 / 76 | 5 |
| H | h | 5 (7%), nDCG@10 0.0 | 8 (11%), nDCG@10 0.0 | 5 (7%), nDCG@10 0.0 | 4 (5%), nDCG@10 6.9 | 54 (71%), nDCG@10 51.8 | 55 / 76 | 1 |
| R | r | 18 (24%), nDCG@10 0.0 | 12 (16%), nDCG@10 0.0 | 6 (8%), nDCG@10 0.0 | 2 (3%), nDCG@10 19.3 | 38 (50%), nDCG@10 52.8 | 39 / 76 | 1 |


#### Build cost (Figure 13 descriptions; H: all internal nodes; R: upper nodes only, leaf-parent descriptions from B)

| tree | nodes described | LLM calls | first try valid | fallback to short prompt | failed | prompt tokens | generated tokens | GPU-hours |
|---|---|---|---|---|---|---|---|---|
| H | 2420 | 2457 | 2398 | 4 | 0 | 6,156,699 | 3,518,041 | 2.17 |
| R | 258 | 258 | 258 | 0 | 0 | 547,089 | 361,835 | 0.22 |

Construction (CPU, 594 s for both; checks: every document exactly once (H, R); topology above the documents == A (H, R); H: document count of every internal node == A; R: leaf-parent count of every internal node == G-cen == A; R: leaf-parent groups == A, leaf-parent descriptions == B's). H: 259 size-constrained k-means splits, mean 3.5 rounds, max 30 (30 = cap reached without convergence); 0 of 2,162 leaf-parent groups identical to A's; 14.4% of document pairs that share a leaf-parent in A share one in H; 35.9% of document pairs sharing a depth-1 subtree in A still do (G-cen 46.5%, R 6.8%). Documents per depth 3 / 4 / 5: A 1,139 / 20,588 / 2,112, H 1,139 / 20,588 / 2,112, R 647 / 20,586 / 2,606; R: 77% of leaf-parents at the same depth as in A.

Extra contrast added after the runs (not in the round-5 request): **H − C5** (everything k-means; A's shape and document sizes vs C5's
regular depth-5 shape) = +8.00 [+1.81, +14.22] nDCG@10, +13.16 [+3.40, +22.92] Recall@100 (`report_pack/tables/3_contrasts_round4_5.md`).

`report_pack/` (tables 1–8, figs 1–3, `claims.md`, 57 lines) now includes H, R and G-cen2; build it with `scripts/build_report_pack.py`.

![ThT round 5: B, G-cen, G-cen2, H, R](figs/round5_tht.png)
![Wrong turns, round 5](figs/round5_wrong_turn.png)
![All ThT trees vs B](report_pack/figs/fig1_ndcg_vs_B.png)

**What round 5 says** (labels added on Dec 7: R − B and R − G-cen established; H − B and H − G-cen no difference, bounded (losses >
9.9 / 11.2 ruled out); H − C5 suggestive; see "Robustness and evidence labels")
- **A fully cheap tree with A's shape loses little and not significantly:** H − B = −3.50 [−11.18, +3.71] nDCG@10, −5.12 [−16.34, +6.03]
  Recall@100. The CI is wide: a loss of up to ~11 points is not ruled out.
- **Given A's shape, swapping A's leaf groups for k-means ones adds no detectable loss:** H − G-cen = −4.08 [−12.64, +4.10]; G-cen's own
  seed-to-seed change is G-cen2 − G-cen = −2.04 [−6.26, +1.83].
- **Shape is what separates the k-means trees:** H − C5 = +8.00 [+1.81, +14.22] nDCG@10 (CI excludes 0); both are k-means at every
  level, only the shape and sizes differ. Consistent with round 4's G-cen − F.
- **Placement is not free, the placebo works:** R − G-cen = −14.35 [−22.92, −6.22], R − B = −13.78 [−22.48, −5.30] nDCG@10; Recall@100
  −23.09 / −27.04. R reaches about C's level (26.91 vs 27.84). So the trees that tie with B do so because their placement is meaningful,
  not because the walker ignores the upper levels.
- **Wrong turns:** R leaves the gold path at depth 1 on 18/76 queries (B 2, G-cen 3, H 5) and reaches a gold leaf-parent on 39/76
  (B 62, G-cen 59, H 55). The oracle still reaches 100% of gold by N=10 on H and R (N=5: H 94.7%, R 87.4%, B 93.4%).
- **Embedding walkers agree in direction:** H − B −2.98 [−10.24, +4.21] (desc) / −5.93 [−13.21, +0.83] (centroid); R − B −20.27 /
  −24.59 (both CIs exclude 0).
- **Cost:** H descriptions 2.17 GPU-h (2,420 nodes, 4 short-prompt fallbacks, 0 failed), R 0.22 GPU-h (258 nodes); CPU build 594 s;
  parse failures 1.1–1.2% of LLM calls for H, R, G-cen2.

---

## Robustness and evidence labels (Dec 7; CPU only, no new runs)

`scripts/robustness.py` → `results/robustness/` (`evidence.json`, `tht_contrasts.md`, `families.md`, `b_caveat.md`, iteration
analyses); `report_pack/tables/9_robustness`, `9b_families`, `10_iteration_curves`, `10b_vs_B_by_iteration`, `13_B_description_check`;
`report_pack/figs/fig4_iteration_curves.png`, `fig6_B_description_check.png`. Every finding gets one label, by fixed rules applied
separately to nDCG@10 and Recall@100:
- **established**: Holm-adjusted p < 0.05 within its family (paired sign-flip permutation test, 10,000 flips, seed 0; exact McNemar for
  wrong-turn counts), or a deterministic property of the trees (oracle);
- **no difference, bounded**: the 90% bootstrap CI includes 0; the largest loss ruled out = −(lower end of the 90% CI), a one-sided test at 5%;
- **suggestive**: not established, but the 95% or the 90% CI excludes 0; or the analysis is post hoc (iteration analyses, the
  B-description check, pooled estimates).

Families, fixed before grading: **L** = the 25 ThT LLM-walker contrasts of rounds 2–5 (12 trees − B, 2 seed checks, C − A, D − A, the
round-3 2×2 effects and C5 − C, and the 5 targeted contrasts of rounds 4–5); **X** = LLM walker on the released tree vs flat dense and BM25
(6); **E** = 21 embedding-walker contrasts; **W** = first-level wrong turns vs B (7); **P** = released trees on biology/robotics (4);
**Q** = our all-query results vs the paper's Table 2 (6); **R6** = round 6 on biology (6). An earlier version of this section used a
20-contrast family for L; the 25-contrast family adds C − A, D − A and the three round-3 effects and makes the correction stricter.

#### theoremqa_theorems, LLM walker, iteration 20: family L (25 contrasts, 76 queries)

| contrast | what changes | nDCG@10 diff [95% CI] | 90% CI | loss ruled out beyond | MDE (80%) | p | p Holm | label (nDCG@10) | Recall@100 diff [95% CI] | p Holm (R@100) | label (Recall@100) | better / worse / tied |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A − B | released vs Qwen3.5-4B descriptions, A's structure | -1.71 [-6.62, +2.91] | [-5.79, +2.22] | 5.8 | 6.9 | 0.5131 | 1.0000 | **no difference, bounded** | -1.46 [-9.43, +6.58] | 1.0000 | **no difference, bounded** | 15 / 15 / 46 |
| A2 − B | released descriptions, run seed 1 | -0.79 [-4.73, +3.05] | [-4.06, +2.49] | 4.1 | 5.7 | 0.6930 | 1.0000 | **no difference, bounded** | -4.20 [-11.98, +3.56] | 1.0000 | **no difference, bounded** | 17 / 14 / 45 |
| D − B | released descriptions, calibrated beam | -2.65 [-6.81, +1.19] | [-6.07, +0.60] | 6.1 | 5.7 | 0.2045 | 1.0000 | **no difference, bounded** | -1.46 [-8.73, +6.00] | 1.0000 | **no difference, bounded** | 13 / 11 / 52 |
| E − B | k-means bottom groups | +0.19 [-3.85, +3.93] | [-3.17, +3.41] | 3.2 | 5.6 | 0.9282 | 1.0000 | **no difference, bounded** | -2.44 [-10.84, +5.70] | 1.0000 | **no difference, bounded** | 14 / 11 / 51 |
| F − B | k-means top, regular depth-5 shape | -5.20 [-10.68, -0.40] | [-9.65, -1.02] | 9.6 | 7.4 | 0.0504 | 0.8063 | **suggestive** | -14.04 [-23.46, -4.61] | 0.0774 | **suggestive** | 12 / 19 / 45 |
| C5 − B | k-means everywhere, regular depth 5 | -11.50 [-18.60, -4.95] | [-17.31, -6.00] | 17.3 | 9.9 | 0.0020 | 0.0460 | **established** | -18.28 [-29.79, -6.66] | 0.0684 | **suggestive** | 11 / 26 / 39 |
| C − B | k-means everywhere, regular depth 4 | -12.85 [-21.14, -4.88] | [-19.75, -6.06] | 19.8 | 11.5 | 0.0014 | 0.0336 | **established** | -22.07 [-33.11, -11.03] | 0.0025 | **established** | 13 / 26 / 37 |
| G-cen − B | k-means placement on centroids, A's shape | +0.58 [-4.37, +5.68] | [-3.50, +4.87] | 3.5 | 7.1 | 0.8267 | 1.0000 | **no difference, bounded** | -3.95 [-13.38, +5.04] | 1.0000 | **no difference, bounded** | 16 / 13 / 47 |
| G-cen2 − B | G-cen, run seed 1 | -1.47 [-5.53, +2.39] | [-4.85, +1.75] | 4.9 | 5.7 | 0.4774 | 1.0000 | **no difference, bounded** | -4.34 [-14.14, +5.26] | 1.0000 | **no difference, bounded** | 13 / 14 / 49 |
| G-desc − B | k-means placement on description embeddings, A's shape | -11.60 [-20.09, -3.88] | [-18.76, -4.96] | 18.8 | 11.8 | 0.0060 | 0.1080 | **suggestive** | -20.39 [-31.14, -9.76] | 0.0147 | **established** | 15 / 23 / 38 |
| H − B | k-means everywhere, A's shape and sizes | -3.50 [-11.18, +3.71] | [-9.93, +2.60] | 9.9 | 10.9 | 0.3665 | 1.0000 | **no difference, bounded** | -5.12 [-16.34, +6.03] | 1.0000 | **no difference, bounded** | 19 / 20 / 37 |
| R − B | random placement, A's shape | -13.78 [-22.48, -5.30] | [-21.16, -6.69] | 21.2 | 12.4 | 0.0022 | 0.0484 | **established** | -27.04 [-39.69, -13.82] | 0.0048 | **established** | 15 / 25 / 36 |
| A2 − A | run seed 1 vs 0 on A (noise) | +0.92 [-2.70, +5.02] | [-2.16, +4.29] | 2.2 | 5.6 | 0.6602 | 1.0000 | **no difference, bounded** | -2.74 [-8.77, +3.07] | 1.0000 | **no difference, bounded** | 14 / 12 / 50 |
| G-cen2 − G-cen | run seed 1 vs 0 on G-cen (noise) | -2.04 [-6.26, +1.83] | [-5.52, +1.23] | 5.5 | 5.7 | 0.3359 | 1.0000 | **no difference, bounded** | -0.39 [-7.96, +7.27] | 1.0000 | **no difference, bounded** | 10 / 16 / 50 |
| C − A | k-means tree vs released tree (round 2) | -11.14 [-19.02, -3.86] | [-17.67, -4.92] | 17.7 | 10.8 | 0.0036 | 0.0720 | **suggestive** | -20.61 [-31.36, -10.20] | 0.0088 | **established** | 16 / 25 / 35 |
| D − A | calibrated vs raw beam (round 2) | -0.93 [-3.61, +1.73] | [-3.15, +1.30] | 3.2 | 3.9 | 0.5085 | 1.0000 | **no difference, bounded** | +0.00 [-5.26, +5.05] | 1.0000 | **no difference, bounded** | 10 / 11 / 55 |
| upper levels, main effect | k-means − A upper levels: (F + C5 − B − E) / 2 | -8.44 [-14.05, -3.32] | [-13.03, -4.05] | 13.0 | 7.7 | 0.0022 | 0.0484 | **established** | -14.94 [-22.68, -7.17] | 0.0048 | **established** | 12 / 32 / 32 |
| leaf groups, main effect | k-means − A leaf groups: (E + C5 − B − F) / 2 | -3.06 [-6.86, +0.46] | [-6.23, -0.06] | 6.2 | 5.3 | 0.1103 | 1.0000 | **suggestive** | -3.34 [-10.14, +3.56] | 1.0000 | **no difference, bounded** | 17 / 22 / 37 |
| interaction | upper × leaf groups: C5 − F − E + B | -6.49 [-13.92, +0.27] | [-12.59, -0.70] | 12.6 | 10.1 | 0.0730 | 1.0000 | **suggestive** | -1.80 [-13.97, +10.42] | 1.0000 | **no difference, bounded** | 15 / 24 / 37 |
| C5 − C | depth 5 vs 4 within the regular k-means shape | +1.35 [-6.61, +9.46] | [-5.39, +8.05] | 5.4 | 11.5 | 0.7521 | 1.0000 | **no difference, bounded** | +3.79 [-7.39, +14.65] | 1.0000 | **no difference, bounded** | 17 / 16 / 43 |
| G-cen − F | shape: A's vs regular depth 5, k-means top | +5.78 [-1.11, +12.80] | [+0.10, +11.59] | 0.0 | 10.0 | 0.1118 | 1.0000 | **suggestive** | +10.09 [+1.21, +19.19] | 0.4680 | **suggestive** | 21 / 12 / 43 |
| G-desc − G-cen | clustering vectors: description embeddings vs centroids | -12.18 [-20.87, -4.10] | [-19.32, -5.43] | 19.3 | 12.0 | 0.0047 | 0.0893 | **suggestive** | -16.45 [-27.30, -5.92] | 0.0816 | **suggestive** | 13 / 24 / 39 |
| H − G-cen | k-means bottom groups under a k-means top, A's shape | -4.08 [-12.64, +4.10] | [-11.22, +2.71] | 11.2 | 11.9 | 0.3416 | 1.0000 | **no difference, bounded** | -1.17 [-12.14, +9.65] | 1.0000 | **no difference, bounded** | 21 / 22 / 33 |
| R − G-cen | random vs k-means placement | -14.35 [-22.92, -6.22] | [-21.51, -7.46] | 21.5 | 11.9 | 0.0007 | 0.0175 | **established** | -23.09 [-36.25, -9.49] | 0.0147 | **established** | 13 / 29 / 34 |
| H − C5 | all k-means: A's shape and sizes vs regular depth 5 | +8.00 [+1.81, +14.22] | [+2.85, +13.13] | 0.0 | 8.8 | 0.0140 | 0.2380 | **suggestive** | +13.16 [+3.40, +22.92] | 0.2240 | **suggestive** | 21 / 13 / 42 |

Labels: established = Holm p < 0.05 over the family; suggestive = not established but the 95% or 90% CI excludes 0; no difference, bounded = the 90% CI includes 0, and a loss larger than "loss ruled out beyond" is rejected by a one-sided test at 5%. p: paired sign-flip permutation test (10,000 flips, seed 0). MDE = 2.80 × SD / √76.

#### Family X: LLM walker on the released tree vs no-tree baselines, all queries (6 comparisons)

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

#### Family E: embedding walkers, iteration 20 (21 comparisons)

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

#### Family P: released trees on biology and robotics, LLM walker, all queries (4 comparisons)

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

#### Family Q: our all-query means vs the paper's Table 2 (Qwen3.5-4B; the paper's value treated as a constant) (6 comparisons)

| comparison | what | metric | diff [95% CI] | loss ruled out beyond | p | p Holm | label |
|---|---|---|---|---|---|---|---|
| biology HY − paper (53.3) | our mean minus the paper's Table 2 value (treated as a constant) | nDCG@10 | +6.46 [-1.25, +13.76] | 0.0 | 0.0946 | 0.5675 | **suggestive** |
| biology BU − paper (53.3) | our mean minus the paper's Table 2 value (treated as a constant) | nDCG@10 | +6.30 [-1.24, +13.82] | 0.0 | 0.1014 | 0.5675 | **no difference, bounded** |
| biology HY2 − paper (53.3) | our mean minus the paper's Table 2 value (treated as a constant) | nDCG@10 | +3.67 [-3.95, +11.10] | 2.7 | 0.3504 | 0.5675 | **no difference, bounded** |
| robotics HY − paper (31.8) | our mean minus the paper's Table 2 value (treated as a constant) | nDCG@10 | +5.27 [-2.33, +13.33] | 1.2 | 0.1838 | 0.5675 | **no difference, bounded** |
| robotics BU − paper (31.8) | our mean minus the paper's Table 2 value (treated as a constant) | nDCG@10 | +6.01 [-1.60, +14.03] | 0.5 | 0.1278 | 0.5675 | **no difference, bounded** |
| robotics HY2 − paper (31.8) | our mean minus the paper's Table 2 value (treated as a constant) | nDCG@10 | +4.52 [-2.98, +12.36] | 1.9 | 0.2498 | 0.5675 | **no difference, bounded** |

#### Family R6: round 6, biology, LLM walker, all 103 queries (6 comparisons)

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

#### Family E6: round 6, biology, embedding walkers vs B-bio (6 comparisons)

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

#### Family W: ThT wrong turns at depth 1 vs B (exact McNemar) (7 comparisons)

| comparison | queries with a depth-1 wrong turn (tree / B) | discordant (tree only / B only) | p | p Holm | label |
|---|---|---|---|---|---|
| C − B: queries with a wrong turn at depth 1 | 17 / 2 | 16 / 1 | 0.00027 | 0.00165 | **established** |
| C5 − B: queries with a wrong turn at depth 1 | 8 / 2 | 8 / 2 | 0.10938 | 0.54688 | **suggestive** |
| F − B: queries with a wrong turn at depth 1 | 2 / 2 | 2 / 2 | 1.00000 | 1.00000 | **no difference, bounded (excess > 3.0 of 76 queries ruled out)** |
| G-cen − B: queries with a wrong turn at depth 1 | 3 / 2 | 3 / 2 | 1.00000 | 1.00000 | **no difference, bounded (excess > 5.0 of 76 queries ruled out)** |
| G-desc − B: queries with a wrong turn at depth 1 | 7 / 2 | 6 / 1 | 0.12500 | 0.54688 | **suggestive** |
| H − B: queries with a wrong turn at depth 1 | 5 / 2 | 4 / 1 | 0.37500 | 1.00000 | **no difference, bounded (excess > 7.0 of 76 queries ruled out)** |
| R − B: queries with a wrong turn at depth 1 | 18 / 2 | 16 / 0 | 0.00003 | 0.00021 | **established** |

#### Family W6: round 6, biology wrong turns at depth 1 vs B-bio (exact McNemar) (3 comparisons)

| comparison | queries with a depth-1 wrong turn (tree / B) | discordant (tree only / B only) | p | p Holm | label |
|---|---|---|---|---|---|
| G-cen-bio − B-bio: queries with a wrong turn at depth 1 | 4 / 5 | 3 / 4 | 1.00000 | 1.00000 | **no difference, bounded (excess > 3.0 of 103 queries ruled out)** |
| R-bio − B-bio: queries with a wrong turn at depth 1 | 29 / 5 | 28 / 4 | 0.00002 | 0.00006 | **established** |
| F-bio − B-bio: queries with a wrong turn at depth 1 | 3 / 5 | 2 / 4 | 0.68750 | 1.00000 | **no difference, bounded (excess > 2.0 of 103 queries ruled out)** |

#### theoremqa_theorems: each tree − B after 5, 10 and 20 iterations (nDCG@10; post hoc, so every row is "suggestive")

| tree | − B at iteration 5 | − B at iteration 10 | − B at iteration 20 | gap change 10 → 20 (positive = closes) |
|---|---|---|---|---|
| A | -0.36 [-5.95, +5.38] | -4.99 [-9.59, -0.77]* | -1.71 [-6.62, +2.91] | +3.27 [+0.17, +6.61]* |
| A2 | +2.47 [-3.54, +8.60] | -2.55 [-6.71, +1.44] | -0.79 [-4.73, +3.05] | +1.76 [-0.97, +4.50] |
| D | +1.34 [-4.49, +7.39] | -3.56 [-8.49, +0.69] | -2.65 [-6.81, +1.19] | +0.91 [-3.18, +4.68] |
| E | -5.80 [-12.71, +0.78] | -6.02 [-11.07, -1.44]* | +0.19 [-3.85, +3.93] | +6.21 [+1.92, +11.11]* |
| G-cen | -5.00 [-10.67, +0.39] | -5.22 [-9.56, -0.99]* | +0.58 [-4.37, +5.68] | +5.80 [+1.64, +10.50]* |
| H | -11.00 [-21.24, -1.10]* | -11.24 [-19.17, -3.50]* | -3.50 [-11.18, +3.71] | +7.73 [+3.59, +12.20]* |
| F | -13.07 [-21.07, -5.26]* | -7.36 [-13.87, -1.36]* | -5.20 [-10.68, -0.40]* | +2.16 [-2.45, +7.35] |
| C5 | -21.46 [-31.21, -12.38]* | -17.87 [-25.98, -10.42]* | -11.50 [-18.60, -4.95]* | +6.37 [+0.46, +12.91]* |
| C | -21.41 [-31.65, -11.77]* | -19.84 [-28.28, -11.70]* | -12.85 [-21.14, -4.88]* | +6.99 [+2.30, +12.29]* |
| G-desc | -20.81 [-31.29, -11.10]* | -15.84 [-25.23, -7.06]* | -11.60 [-20.09, -3.88]* | +4.24 [-0.24, +8.98] |
| R | -32.74 [-42.31, -23.60]* | -27.36 [-35.73, -19.49]* | -13.78 [-22.48, -5.30]* | +13.59 [+7.41, +20.33]* |

Paired over the 76 queries (bootstrap seed 0, 10,000 resamples); `*` = 95% CI excludes 0. Gap change = per-query (tree − B at 20) − (tree − B at 10). Chosen after looking at the curves, so labelled suggestive regardless of the CIs.

#### B-description check (post hoc, suggestive): released-description trees minus B at each iteration, LLM walker vs embedding walker

| iteration | A − B (LLM) | A2 − B (LLM, seed 1) | D − B (LLM, calibrated beam) | A − B (embedding walker, desc vectors) |
|---|---|---|---|---|
| 3 | +1.14 [+0.12, +2.57]* | -0.05 [-1.56, +1.54] | -0.68 [-4.09, +1.81] | -0.80 [-2.39, +0.00] |
| 5 | -0.36 [-5.95, +5.38] | +2.47 [-3.54, +8.60] | +1.34 [-4.49, +7.39] | +0.00 [+0.00, +0.00] |
| 8 | -3.76 [-8.63, +1.31] | -1.19 [-5.97, +3.43] | -5.00 [-10.24, -0.03]* | -1.19 [-5.98, +2.88] |
| 10 | -4.99 [-9.59, -0.77]* | -2.55 [-6.71, +1.44] | -3.56 [-8.49, +0.69] | -0.12 [-4.61, +3.72] |
| 12 | -2.15 [-6.76, +2.26] | -2.43 [-6.45, +1.49] | -2.54 [-7.33, +1.62] | +0.07 [-3.83, +3.43] |
| 15 | -0.02 [-5.43, +5.53] | -1.53 [-5.67, +2.44] | -2.54 [-6.69, +1.17] | +4.78 [+0.79, +9.55]* |
| 20 | -1.71 [-6.62, +2.91] | -0.79 [-4.73, +3.05] | -2.65 [-6.81, +1.19] | -0.80 [-7.66, +5.75] |

Iterations (of 20) at which the 95% CI is entirely below 0: A 2, A2 1, D 1; embedding walker 0. The embedding walker reads the same descriptions with a different model (Qwen3-Embedding-0.6B), so it is a check for whether B's descriptions are better for any reader or only for the 4B walker.

![LLM walker quality per iteration](figs/iteration_curves_tht.png)
![Released vs 4B descriptions by iteration](figs/b_caveat_by_iteration.png)

**What the labels say**
- **Established (family L, nDCG@10):** R − G-cen (Holm p 0.017), C − B (0.034), C5 − B (0.046), the upper-levels main effect (0.048) and
  R − B (0.048); on Recall@100 also G-desc − B (0.015) and C − A (0.009). Three of these are close to the threshold.
- **No difference, bounded (nDCG@10, largest loss ruled out):** E − B 3.2, D − A 3.2, G-cen − B 3.5, A2 − B 4.1, G-cen2 − B 4.9, C5 − C 5.4,
  A − B 5.8, D − B 6.1, H − B 9.9, H − G-cen 11.2; seed checks A2 − A 2.2, G-cen2 − G-cen 5.5.
- **Suggestive:** F − B, G-cen − F, H − C5 (the shape contrasts), G-desc − B and G-desc − G-cen on nDCG@10, C − A on nDCG@10, the leaf-groups
  main effect and the interaction. The "shape" reading of rounds 4–5 is therefore suggestive, not established.
- **Other families:** all placebo contrasts of the embedding walker are established; the LLM walker beats flat dense and BM25 on biology
  and robotics and BM25 on ThT (established), but its edge over flat dense on ThT is suggestive (+7.19, Holm p 0.067); first-level wrong
  turns are established for C (17 vs 2) and R (18 vs 2); the released-tree contrasts on biology/robotics and the comparisons with the
  paper are bounded (losses > 3.9 / 4.7 and shortfalls > 0.0–2.7 ruled out).
- **Power:** the minimum detectable effect at 80% power is 5.6–12.4 nDCG@10 points on ThT.
- **Iterations (post hoc, suggestive):** after 10 iterations every other tree trails B (A −4.99 [−9.59, −0.77], E −6.02, G-cen −5.22, H −11.24);
  between iterations 10 and 20, A, E, G-cen, H, C, C5 and R close part of the gap, F does not.
- **B-description check (post hoc, suggestive):** B's descriptions were written by Qwen3.5-4B, the model that also walks the tree. The runs
  with released descriptions (A, A2, D) trail B mid-search (iterations 8–12) and recover by iteration 20; the 95% CI excludes 0 at 2 / 1 / 1
  of 20 iterations. The embedding walker, reading the same descriptions with another model, shows no advantage for B at any iteration.
  B is a fair reference for the cheap trees (all described by the same 4B model), but A − B may lean towards B.

---

## Round 6 — biology replication of the placement and shape contrasts

**Protocol** identical to rounds 2–5 (Qwen3.5-4B @ 851bf6e8 on vLLM 0.19.0, `--llm_temperature 0 --structured_output --run_seed 0`,
iteration 20, Figure 13 descriptions with the same settings and fallback), biology, all 103 queries. Two vLLM servers on GPUs 1 and 2
(port 8000: G-cen-bio then B-bio; port 8001: R-bio then F-bio); GPU 0 left free. Driver `scripts/run_round6_gpu.sh <gpu> <1|2>`; logs
`logs/round6_1.log`, `logs/round6_2.log`, `logs/round6_describe_*.log`; hard stop `scripts/round6_deadline.sh` at 07:30 on Dec 7. The two
trees on one GPU were described concurrently on the same server; embeddings, Part 1 diagnostics, oracle and embedding walkers ran right
after the descriptions, before the LLM runs, and an LLM run was started only if it could end before 07:30 (estimate 160 min).

**Trees** (`scripts/build_round6_bio_trees.py`, `results/round6/build_round6_bio_trees.json`; 22 s on CPU). All four keep the released
hybrid tree's (HY) 2,055 leaf-parent groups and their released descriptions (asserted); only the upper nodes are described, with
Figure 13 (`describe_tree.py --keep_height1`), so the four share one description writer and differ only in structure.
- **B-bio** (`hy-b`): HY's topology and placement (reference).
- **G-cen-bio** (`hy-gcen`): the round-4 G-cen recipe on HY. 430 size-constrained k-means splits, mean 2.9 rounds, 7 stopped at the
  50-round cap (sizes still exact). 29.4% of document pairs sharing a depth-1 subtree in HY still do (ThT G-cen: 46.5%); 47% of
  leaf-parents at the same depth as in HY.
- **R-bio** (`hy-r`): the round-5 R recipe (`np.random.default_rng(0).permutation`, DFS order). 7.6% of depth-1 pairs kept; 44% of
  leaf-parents at the same depth as in HY.
- **F-bio** (`hy-f`): the round-3 F recipe on HY: 16 / 280 / 759 upper nodes at depths 1 / 2 / 3 (HY's depth-1 and depth-2 counts, then
  round(√(280 × 2,055))), every leaf-parent at depth 4 and every document at depth 5, at most 32 children per node (HY's largest
  branching). **Deviation from ThT F:** F's leaf-parents were re-described; here they keep HY's descriptions, as in the other three.
- Checks (asserted): every document exactly once; leaf-parent groups and their descriptions == HY; B-bio / G-cen-bio / R-bio: topology
  above the documents and the leaf-parent count of every node == HY; F-bio: every leaf-parent at depth 4.
- **Reference caveat:** ThT's B rewrote every internal description; B-bio rewrites only the upper nodes. B-bio − HY measures the
  upper-node description writer only.

#### biology, all 103 queries (Qwen3.5-4B, T=0, structured outputs, run seed 0 unless noted, iteration 20)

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

#### Replication: the same contrasts on theoremqa_theorems (76 queries) and biology (103 queries)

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

#### Trees: structure (Part 1), oracle and embedding walkers (Part 2), all 103 queries

| tree | nodes | upper nodes | leaf-parents | max depth | median d1 subtrees per query | median LCA depth | oracle gold share N=5 / 10 / 20 | walker desc nDCG@10 (− B-bio [95% CI]) | walker centroid nDCG@10 (− B-bio [95% CI]) |
|---|---|---|---|---|---|---|---|---|---|
| HY (hybrid) | 59844 | 430 | 2055 | 6 | 1 | 3 | 98.7 / 100.0 / 100.0 | 17.58 (-0.32 [-2.82, +1.99]) | 13.56 (+0.00 [+0.00, +0.00]) |
| B-bio (hy-b) | 59844 | 430 | 2055 | 6 | 1 | 3 | 98.7 / 100.0 / 100.0 | 17.90 | 13.56 |
| G-cen-bio (hy-gcen) | 59844 | 430 | 2055 | 6 | 1 | 3 | 97.2 / 100.0 / 100.0 | 13.26 (-4.63 [-9.07, -0.42]*) | 15.52 (+1.96 [-1.65, +5.61]) |
| R-bio (hy-r) | 59844 | 430 | 2055 | 6 | 1 | 3 | 91.3 / 100.0 / 100.0 | 5.21 (-12.69 [-17.91, -7.87]*) | 6.14 (-7.42 [-11.99, -3.18]*) |
| F-bio (hy-f) | 60470 | 1056 | 2055 | 5 | 1 | 4 | 93.1 / 100.0 / 100.0 | 18.56 (+0.67 [-1.66, +3.06]) | 14.98 (+1.42 [-1.45, +4.55]) |

#### Wrong turns (definition as in round 2; run tags: HY, HYB = B-bio, HYG = G-cen-bio, HYR = R-bio, HYF = F-bio)

| run | tree | wrong turn at depth 1 | wrong turn at depth 2 | wrong turn at depth 3 | wrong turn at depth 4 | no wrong turn (all gold leaf-parents opened) | reached ≥1 gold leaf-parent | wrong turn but reached some gold |
|---|---|---|---|---|---|---|---|---|
| HY | hybrid | 3 (3%), nDCG@10 0.0 | 6 (6%), nDCG@10 0.0 | 9 (9%), nDCG@10 6.5 | 0 (0%) | 85 (83%), nDCG@10 71.7 | 87 / 103 | 2 |
| HYB | hy-b | 5 (5%), nDCG@10 0.0 | 9 (9%), nDCG@10 0.0 | 5 (5%), nDCG@10 7.7 | 0 (0%) | 84 (82%), nDCG@10 68.5 | 85 / 103 | 1 |
| HYG | hy-gcen | 4 (4%), nDCG@10 0.0 | 15 (15%), nDCG@10 0.0 | 9 (9%), nDCG@10 0.0 | 6 (6%), nDCG@10 12.8 | 69 (67%), nDCG@10 71.5 | 72 / 103 | 3 |
| HYR | hy-r | 29 (28%), nDCG@10 0.0 | 22 (21%), nDCG@10 0.0 | 8 (8%), nDCG@10 0.0 | 8 (8%), nDCG@10 49.7 | 36 (35%), nDCG@10 70.2 | 44 / 103 | 8 |
| HYF | hy-f | 3 (3%), nDCG@10 0.0 | 9 (9%), nDCG@10 0.0 | 11 (11%), nDCG@10 0.0 | 7 (7%), nDCG@10 0.0 | 73 (71%), nDCG@10 71.0 | 73 / 103 | 0 |


#### Build cost (Figure 13 descriptions of the upper nodes only; leaf-parent descriptions are HY's)

| tree | nodes described | LLM calls | first try valid | fallback to short prompt | failed | prompt tokens | generated tokens | GPU-hours (wall) |
|---|---|---|---|---|---|---|---|---|
| B-bio | 429 | 429 | 429 | 0 | 0 | 527,326 | 431,662 | 0.45 |
| G-cen-bio | 429 | 430 | 428 | 0 | 0 | 529,834 | 441,470 | 0.42 |
| R-bio | 429 | 429 | 429 | 0 | 0 | 519,430 | 407,113 | 0.39 |
| F-bio | 1055 | 1059 | 1053 | 1 | 0 | 874,684 | 719,653 | 0.62 |

The two trees on one GPU were described concurrently on the same vLLM server, so each tree's wall time includes sharing the GPU.

Construction (CPU, 22 s for all four; checks: every document exactly once; leaf-parent groups == HY; leaf-parent descriptions == HY (released); upper descriptions empty (written later with Figure 13); B-bio / G-cen-bio / R-bio: topology above the documents == HY and leaf-parent count of every node == HY; F-bio: every leaf-parent at depth 4). G-cen-bio: 430 size-constrained k-means splits, mean 2.9 rounds, 7 stopped at the 50-round cap (sizes still exact). Document pairs sharing a depth-1 subtree in HY that still do: G-cen-bio 29.4%, R-bio 7.6%, F-bio 32.3%. Leaf-parents at the same depth as in HY: G-cen-bio 47%, R-bio 44%. Documents per depth 3 / 4 / 5 / 6: HY 918 / 26,375 / 28,951 / 1,115, G-cen-bio 1,441 / 26,480 / 28,496 / 942, R-bio 1,588 / 26,685 / 28,089 / 997; F-bio: all 57,359 at depth 5 (1056 upper nodes: 1 / 16 / 280 / 759).

![biology, round 6](figs/round6_bio.png)
![same contrasts on ThT and biology](figs/round6_replication.png)
![wrong turns, biology](figs/round6_wrong_turn.png)

**What round 6 says** (labels: families R6, E6, W6 of `results/robustness/evidence.json`)
- **Random placement loses on biology too** *(established)*: R-bio − B-bio −27.84 [−36.30, −19.34] nDCG@10, −42.25 Recall@100;
  R-bio − G-cen-bio −20.21 [−29.36, −10.90]; first-level wrong turns 29 vs 5 of 103 queries (exact McNemar, Holm p < 0.001).
- **k-means placement on centroids does not replicate** *(Recall@100 established; nDCG@10 suggestive)*: G-cen-bio − B-bio −7.64
  [−14.45, −0.95] nDCG@10 (Holm p 0.12), −12.75 [−20.99, −4.58] Recall@100 (Holm p 0.008), against +0.58 on ThT. G-cen-bio kept 29% of
  HY's depth-1 document pairs (ThT G-cen: 46.5%); it does not take more first-level wrong turns (4 vs 5) but more at depth 2 (15 vs 9).
- **No shape effect** *(bounded)*: G-cen-bio − F-bio −1.70 [−8.40, +4.88] (loss > 7.3 ruled out). F-bio − B-bio −5.94 nDCG@10
  (suggestive), −10.93 Recall@100 (established), the same direction and size as F − B on ThT (pooled −5.54, Q = 0.04).
- **Upper-node descriptions by the 4B model** *(bounded)*: B-bio − HY −3.50 [−8.10, +0.94] (loss > 7.3 ruled out).
- **Reachability** *(established)*: the oracle reaches 100% of gold by N = 7–9 on all four trees.
- **Embedding walkers** *(E6)*: R-bio loses on both node vectors (established); G-cen-bio loses Recall@100 on description vectors
  (established) but not on centroid vectors (bounded).
- **Cost:** upper descriptions 0.39–0.62 GPU-h per tree; LLM runs 129–165 min; parse failures 0.6–1.4%; 23:57 → 05:58 on two GPUs.

**Explanation, not a finding** (why bottom-up tied hybrid in round 4 while G-cen-bio lost recall in round 6;
`results/round6/placement_similarity.md`, `scripts/placement_similarity.py`): both have cheap upper levels and agree with hybrid equally
at depth 1 (adjusted Rand index 0.25 each), but at depth 2 bottom-up stays close to hybrid (0.44) and G-cen-bio does not (0.24); depth 2
is where G-cen-bio's walker goes wrong (15 wrong turns vs 9) and where it spreads a query's gold over more subtrees (1.24 vs 1.19 hybrid,
1.14 bottom-up). Bottom-up chose its own shape (root 8, 64 nodes at depth 2, documents at depths 4–6) and carries 3072-dimensional
embeddings of an unnamed model, whereas G-cen-bio had to fill hybrid's exact slot sizes from Qwen3-Embedding-0.6B centroids; the likely
reason is the quality of the mid-level grouping (embedding and freedom to size clusters), not whether an LLM built the upper levels.

---

## Mismatches between paper, code and released artifacts (reported, not forced)

1. **Released trees ≠ paper's tree names.** biology/robotics ship `bottom-up` and `hybrid` (no `top-down`);
   theoremqa_theorems ships `top-down` and `top-down-after-dynamic-updates` (no `bottom-up`). "hybrid" is used as the
   stand-in for the paper's top-down tree and is labelled "hybrid" everywhere. The ThT bottom-up gap of Table 4 cannot be
   measured with released artifacts.
2. **bottom-up and hybrid share their bottom levels**: identical leaf-parent groups (source-page chunk groups); they differ only
   above. The bottom-up pickles reference `__main__.SemanticNode` (pickled from a notebook); mapped to `tree_objects.SemanticNode`.
3. **biology bottom-up carries 576 node embeddings** (3072-d, float64, unit norm, none on leaves) that no code reads and whose model
   is not named anywhere; the other trees carry none. I did not guess the model and did not use them.
4. **biology hybrid leaf text** is the document content prefixed with "Passage N; "; in all other trees leaf `desc` equals the doc content.
5. **Beam ranking uses raw, not calibrated, scores.** `path_relevance` (which picks the beam) is built from raw local scores in
   `instantiate_children` → `chain_path_rel_fn`, which also zeroes a path when a score ≤ 0.09. Calibrated scores are only used to
   rank leaves and to sample the calibration slate. The paper describes neither.
6. **Calibration model**: `CalibModel` builds `PLLinearPriorModel` with loss `(1-λ)·PL_nll + λ·mse` and `lambda_mse=1.0`, so the
   Plackett-Luce term has weight 0. What remains is a **weighted** least-squares fit (`pred = a·τ·θ + b_slate`, per-point weight
   `max(sigmoid(score-0.5), 0.1)`, per-slate offsets) fitted iteratively with AdamW + weight decay. The paper's "least squares" is
   right in substance; the weighting, per-slate offset and weight-decay regularisation are not described.
7. **Table 4 model**: the Table 4 top-down numbers (69.4 Bio, 46.0 ThT) equal the Gemini-3-Flash row of Table 1, so Part 3
   (Qwen3.5-4B) is compared with Table 2's Qwen3.5-4B row, not Table 4.
8. **vLLM backend**: `run.py` drops `response_schema` for vLLM, so JSON is unconstrained (parse failures in Part 3 come from this);
   it records no token usage (tokens here come from vLLM `/metrics`); it sends no temperature (line commented out), so vLLM's
   defaults (T=1.0, top_p=1.0) apply; it hardcodes ports 8000–8003, but `VllmAPI` reads `VLLM_BASE_URL` first, so one server works.
9. **Recall denominator**: `run.py` scores against mapped gold paths only. Here 0 gold ids were unmapped in every subset × tree, so this
   has no effect on these numbers.
10. **No summary prompt** in `prompts.py` (relevant for Part 4).
11. **Paper-internal inconsistencies**: search LLM Gemini-3-Flash (§3.1) vs Gemini-2.5-Flash (App. B.1.2); summarizer
    Gemini-3.1-Flash-Lite / Qwen3-4B (§2.1) vs Gemini-2.5-Flash (§3.1, B.1.1).
12. **Harness verification caveat**: `sim_walker.py` drives the repo's own `InferSample` / `get_step_prompts` / `update` /
    `compute_eval_metrics` and was checked against `run.py`'s loop by line-by-line code correspondence. The planned 2-query joint run
    (same slates both ways with a constant scorer) was **not** done, so equivalence is argued from code, not demonstrated.
    sim_walker seeds per query (42+qi) where run.py seeds once (42), so calibration-slate samples differ from a run.py run.

## Deviations from PLAN.md
- vLLM pinned to **0.19.0** (not "latest"): vLLM ≥ 0.22 wheels need CUDA 13; the driver (550.67) supports CUDA 12.4.
- vLLM server needed `--max-num-seqs 64 --max-num-batched-tokens 4096` in addition to the spec flags: with the defaults (256 seqs)
  the engine ran out of memory during its own start-up profiling on an otherwise empty 16 GB GPU (`logs/vllm_server_try1_oom.log`).
  These cap concurrency only; they don't change outputs. `--seed 0` added.
- GPU 0 became busy (another user's jobs) before Part 3, so the server ran on GPU 1.
- `trees_sha256.txt` hashes were checked against the HF LFS oids for ThT.
- The robotics/hybrid LLM run was stopped at iteration 5 of 20 on request and rerun from scratch. Its partial outputs were moved to
  `results/part3_killed_partial_20261203/` because run.py appends to an existing log, which would have inflated the parse-failure
  count. No number in this report comes from it.
- The paper's "top-down" tree is not released for biology/robotics, so the spec's "bottom-up vs top-down" comparison is bottom-up vs
  hybrid there, and top-down vs top-down-after-dynamic-updates on ThT (see mismatch 1).
- Full query set not run for Part 3 (see Part 3).

## Commands for every number

Python scripts run from `scripts/` in the `lattice` env after `source env.sh`; the runner scripts in `scripts/run_*.sh` show the exact
invocations (`CUDA_VISIBLE_DEVICES` set per job). Each result file below stores the command that wrote it.

| result file | command |
|---|---|
| `data/emb/biology/embed_info-hy-gcen+hy-b.json` | `embed.py --subset biology --trees hy-gcen hy-b` |
| `data/emb/biology/embed_info-hy-r+hy-f.json` | `embed.py --subset biology --trees hy-r hy-f` |
| `data/emb/biology/embed_info.json` | `embed.py --subset biology --device cuda:0` |
| `data/emb/robotics/embed_info.json` | `embed.py --subset robotics --device cuda:0` |
| `data/emb/theoremqa_theorems/embed_info-g-cen+g-desc.json` | `embed.py --subset theoremqa_theorems --trees g-cen g-desc` |
| `data/emb/theoremqa_theorems/embed_info-h.json` | `embed.py --subset theoremqa_theorems --trees h` |
| `data/emb/theoremqa_theorems/embed_info-r.json` | `embed.py --subset theoremqa_theorems --trees r` |
| `data/emb/theoremqa_theorems/embed_info-td-kmleaves+kmupper-tdleaves+kmeans-d5.json` | `embed.py --subset theoremqa_theorems --trees td-kmleaves kmupper-tdleaves kmeans-d5` |
| `data/emb/theoremqa_theorems/embed_info-top-down-redesc+kmeans.json` | `embed.py --subset theoremqa_theorems --trees top-down-redesc kmeans` |
| `data/emb/theoremqa_theorems/embed_info.json` | `embed.py --subset theoremqa_theorems --device cuda:0` |
| `results/part1/diag_biology.json` | `part1_diagnostics.py --subset biology` |
| `results/part1/diag_robotics.json` | `part1_diagnostics.py --subset robotics` |
| `results/part1/diag_theoremqa_theorems.json` | `part1_diagnostics.py --subset theoremqa_theorems` |
| `results/part1/oracle_biology_bottom-up.json` | `sim_walker.py --subset biology --tree bottom-up --scorer oracle --num_iters 40 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/part1/oracle_biology_bottom-up.json` |
| `results/part1/oracle_biology_hybrid.json` | `sim_walker.py --subset biology --tree hybrid --scorer oracle --num_iters 40 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/part1/oracle_biology_hybrid.json` |
| `results/part1/oracle_biology_placebo.json` | `sim_walker.py --subset biology --tree placebo --scorer oracle --num_iters 40 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/part1/oracle_biology_placebo.json` |
| `results/part1/oracle_robotics_bottom-up.json` | `sim_walker.py --subset robotics --tree bottom-up --scorer oracle --num_iters 40 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/part1/oracle_robotics_bottom-up.json` |
| `results/part1/oracle_robotics_hybrid.json` | `sim_walker.py --subset robotics --tree hybrid --scorer oracle --num_iters 40 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/part1/oracle_robotics_hybrid.json` |
| `results/part1/oracle_robotics_placebo.json` | `sim_walker.py --subset robotics --tree placebo --scorer oracle --num_iters 40 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/part1/oracle_robotics_placebo.json` |
| `results/part1/oracle_theoremqa_theorems_placebo.json` | `sim_walker.py --subset theoremqa_theorems --tree placebo --scorer oracle --num_iters 40 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/part1/oracle_theoremqa_theorems_placebo.json` |
| `results/part1/oracle_theoremqa_theorems_top-down-after-dynamic-updates.json` | `sim_walker.py --subset theoremqa_theorems --tree top-down-after-dynamic-updates --scorer oracle --num_iters 40 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/part1/oracle_theoremqa_theorems_top-down-after-dynamic-updates.json` |
| `results/part1/oracle_theoremqa_theorems_top-down.json` | `sim_walker.py --subset theoremqa_theorems --tree top-down --scorer oracle --num_iters 40 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/part1/oracle_theoremqa_theorems_top-down.json` |
| `results/part1/summary_token_cost.json` | `summary_token_cost.py` |
| `results/part1/treediff_biology_bottom-up_vs_hybrid.json` | `tree_diff.py biology bottom-up hybrid` |
| `results/part1/treediff_robotics_bottom-up_vs_hybrid.json` | `tree_diff.py robotics bottom-up hybrid` |
| `results/part1/treediff_theoremqa_theorems_top-down_vs_top-down-after-dynamic-updates.json` | `tree_diff.py theoremqa_theorems top-down top-down-after-dynamic-updates` |
| `results/part2/baselines_biology.json` | `baselines.py --subset biology` |
| `results/part2/baselines_robotics.json` | `baselines.py --subset robotics` |
| `results/part2/baselines_theoremqa_theorems.json` | `baselines.py --subset theoremqa_theorems` |
| `results/part2/bm25_run_biology.json` | scripts/run_bm25.sh → `bm25_pyserini.py biology robotics theoremqa_theorems` (pyserini env, `python -I`) |
| `results/part2/bm25_run_robotics.json` | scripts/run_bm25.sh → `bm25_pyserini.py biology robotics theoremqa_theorems` (pyserini env, `python -I`) |
| `results/part2/bm25_run_theoremqa_theorems.json` | scripts/run_bm25.sh → `bm25_pyserini.py biology robotics theoremqa_theorems` (pyserini env, `python -I`) |
| `results/part2/paired_ci.json` | `part2_paired.py` |
| `results/part2/walker_biology_bottom-up_centroid.json` | `sim_walker.py --subset biology --tree bottom-up --scorer emb-centroid --num_iters 20 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/part2/walker_biology_bottom-up_centroid.json` |
| `results/part2/walker_biology_bottom-up_desc.json` | `sim_walker.py --subset biology --tree bottom-up --scorer emb-desc --num_iters 20 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/part2/walker_biology_bottom-up_desc.json` |
| `results/part2/walker_biology_hybrid_centroid.json` | `sim_walker.py --subset biology --tree hybrid --scorer emb-centroid --num_iters 20 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/part2/walker_biology_hybrid_centroid.json` |
| `results/part2/walker_biology_hybrid_desc.json` | `sim_walker.py --subset biology --tree hybrid --scorer emb-desc --num_iters 20 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/part2/walker_biology_hybrid_desc.json` |
| `results/part2/walker_biology_placebo_centroid.json` | `sim_walker.py --subset biology --tree placebo --scorer emb-centroid --num_iters 20 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/part2/walker_biology_placebo_centroid.json` |
| `results/part2/walker_robotics_bottom-up_centroid.json` | `sim_walker.py --subset robotics --tree bottom-up --scorer emb-centroid --num_iters 20 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/part2/walker_robotics_bottom-up_centroid.json` |
| `results/part2/walker_robotics_bottom-up_desc.json` | `sim_walker.py --subset robotics --tree bottom-up --scorer emb-desc --num_iters 20 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/part2/walker_robotics_bottom-up_desc.json` |
| `results/part2/walker_robotics_hybrid_centroid.json` | `sim_walker.py --subset robotics --tree hybrid --scorer emb-centroid --num_iters 20 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/part2/walker_robotics_hybrid_centroid.json` |
| `results/part2/walker_robotics_hybrid_desc.json` | `sim_walker.py --subset robotics --tree hybrid --scorer emb-desc --num_iters 20 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/part2/walker_robotics_hybrid_desc.json` |
| `results/part2/walker_robotics_placebo_centroid.json` | `sim_walker.py --subset robotics --tree placebo --scorer emb-centroid --num_iters 20 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/part2/walker_robotics_placebo_centroid.json` |
| `results/part2/walker_theoremqa_theorems_placebo_centroid.json` | `sim_walker.py --subset theoremqa_theorems --tree placebo --scorer emb-centroid --num_iters 20 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/part2/walker_theoremqa_theorems_placebo_centroid.json` |
| `results/part2/walker_theoremqa_theorems_top-down-after-dynamic-updates_centroid.json` | `sim_walker.py --subset theoremqa_theorems --tree top-down-after-dynamic-updates --scorer emb-centroid --num_iters 20 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/part2/walker_theoremqa_theorems_top-down-after-dynamic-updates_centroid.json` |
| `results/part2/walker_theoremqa_theorems_top-down-after-dynamic-updates_desc.json` | `sim_walker.py --subset theoremqa_theorems --tree top-down-after-dynamic-updates --scorer emb-desc --num_iters 20 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/part2/walker_theoremqa_theorems_top-down-after-dynamic-updates_desc.json` |
| `results/part2/walker_theoremqa_theorems_top-down_centroid.json` | `sim_walker.py --subset theoremqa_theorems --tree top-down --scorer emb-centroid --num_iters 20 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/part2/walker_theoremqa_theorems_top-down_centroid.json` |
| `results/part2/walker_theoremqa_theorems_top-down_desc.json` | `sim_walker.py --subset theoremqa_theorems --tree top-down --scorer emb-desc --num_iters 20 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/part2/walker_theoremqa_theorems_top-down_desc.json` |
| `results/part3/biology_bottom-up_n103_Qwen_Qwen3.5-4B_BU/run_stats.json` | `cd repo/src && VLLM_BASE_URL=http://localhost:8001/v1 WANDB_MODE=disabled python run.py --subset biology --tree_version bottom-up --num_iters 20 --llm_api_backend vllm --llm Qwen/Qwen3.5-4B --num_eval_samples 103 --run_seed 0 --llm_temperature 0 --structured_output` |
| `results/part3/biology_bottom-up_n50_Qwen_Qwen3.5-4B/run_stats.json` | `cd repo/src && VLLM_BASE_URL=http://localhost:8000/v1 WANDB_MODE=disabled python run.py --subset biology --tree_version bottom-up --num_iters 20 --llm_api_backend vllm --llm Qwen/Qwen3.5-4B --num_eval_samples 50` |
| `results/part3/biology_hy-b_n103_Qwen_Qwen3.5-4B_HYB/run_stats.json` | `cd repo/src && VLLM_BASE_URL=http://localhost:8000/v1 WANDB_MODE=disabled python run.py --subset biology --tree_version hy-b --num_iters 20 --llm_api_backend vllm --llm Qwen/Qwen3.5-4B --num_eval_samples 103 --run_seed 0 --llm_temperature 0 --structured_output` |
| `results/part3/biology_hy-f_n103_Qwen_Qwen3.5-4B_HYF/run_stats.json` | `cd repo/src && VLLM_BASE_URL=http://localhost:8001/v1 WANDB_MODE=disabled python run.py --subset biology --tree_version hy-f --num_iters 20 --llm_api_backend vllm --llm Qwen/Qwen3.5-4B --num_eval_samples 103 --run_seed 0 --llm_temperature 0 --structured_output` |
| `results/part3/biology_hy-gcen_n103_Qwen_Qwen3.5-4B_HYG/run_stats.json` | `cd repo/src && VLLM_BASE_URL=http://localhost:8000/v1 WANDB_MODE=disabled python run.py --subset biology --tree_version hy-gcen --num_iters 20 --llm_api_backend vllm --llm Qwen/Qwen3.5-4B --num_eval_samples 103 --run_seed 0 --llm_temperature 0 --structured_output` |
| `results/part3/biology_hy-r_n103_Qwen_Qwen3.5-4B_HYR/run_stats.json` | `cd repo/src && VLLM_BASE_URL=http://localhost:8001/v1 WANDB_MODE=disabled python run.py --subset biology --tree_version hy-r --num_iters 20 --llm_api_backend vllm --llm Qwen/Qwen3.5-4B --num_eval_samples 103 --run_seed 0 --llm_temperature 0 --structured_output` |
| `results/part3/biology_hybrid_n103_Qwen_Qwen3.5-4B_HY/run_stats.json` | `cd repo/src && VLLM_BASE_URL=http://localhost:8001/v1 WANDB_MODE=disabled python run.py --subset biology --tree_version hybrid --num_iters 20 --llm_api_backend vllm --llm Qwen/Qwen3.5-4B --num_eval_samples 103 --run_seed 0 --llm_temperature 0 --structured_output` |
| `results/part3/biology_hybrid_n103_Qwen_Qwen3.5-4B_HY2/run_stats.json` | `cd repo/src && VLLM_BASE_URL=http://localhost:8001/v1 WANDB_MODE=disabled python run.py --subset biology --tree_version hybrid --num_iters 20 --llm_api_backend vllm --llm Qwen/Qwen3.5-4B --num_eval_samples 103 --run_seed 1 --llm_temperature 0 --structured_output` |
| `results/part3/biology_hybrid_n50_Qwen_Qwen3.5-4B/run_stats.json` | `cd repo/src && VLLM_BASE_URL=http://localhost:8000/v1 WANDB_MODE=disabled python run.py --subset biology --tree_version hybrid --num_iters 20 --llm_api_backend vllm --llm Qwen/Qwen3.5-4B --num_eval_samples 50` |
| `results/part3/biology_hybrid_n5_Qwen_Qwen3.5-4B/run_stats.json` | `cd repo/src && VLLM_BASE_URL=http://localhost:8000/v1 WANDB_MODE=disabled python run.py --subset biology --tree_version hybrid --num_iters 20 --llm_api_backend vllm --llm Qwen/Qwen3.5-4B --num_eval_samples 5` |
| `results/part3/paired_tree_diff.json` | `part3_paired.py` |
| `results/part3/robotics_bottom-up_n101_Qwen_Qwen3.5-4B_BU/run_stats.json` | `cd repo/src && VLLM_BASE_URL=http://localhost:8001/v1 WANDB_MODE=disabled python run.py --subset robotics --tree_version bottom-up --num_iters 20 --llm_api_backend vllm --llm Qwen/Qwen3.5-4B --num_eval_samples 101 --run_seed 0 --llm_temperature 0 --structured_output` |
| `results/part3/robotics_bottom-up_n50_Qwen_Qwen3.5-4B/run_stats.json` | `cd repo/src && VLLM_BASE_URL=http://localhost:8000/v1 WANDB_MODE=disabled python run.py --subset robotics --tree_version bottom-up --num_iters 20 --llm_api_backend vllm --llm Qwen/Qwen3.5-4B --num_eval_samples 50` |
| `results/part3/robotics_hybrid_n101_Qwen_Qwen3.5-4B_HY/run_stats.json` | `cd repo/src && VLLM_BASE_URL=http://localhost:8000/v1 WANDB_MODE=disabled python run.py --subset robotics --tree_version hybrid --num_iters 20 --llm_api_backend vllm --llm Qwen/Qwen3.5-4B --num_eval_samples 101 --run_seed 0 --llm_temperature 0 --structured_output` |
| `results/part3/robotics_hybrid_n101_Qwen_Qwen3.5-4B_HY2/run_stats.json` | `cd repo/src && VLLM_BASE_URL=http://localhost:8000/v1 WANDB_MODE=disabled python run.py --subset robotics --tree_version hybrid --num_iters 20 --llm_api_backend vllm --llm Qwen/Qwen3.5-4B --num_eval_samples 101 --run_seed 1 --llm_temperature 0 --structured_output` |
| `results/part3/robotics_hybrid_n50_Qwen_Qwen3.5-4B/run_stats.json` | `cd repo/src && VLLM_BASE_URL=http://localhost:8000/v1 WANDB_MODE=disabled python run.py --subset robotics --tree_version hybrid --num_iters 20 --llm_api_backend vllm --llm Qwen/Qwen3.5-4B --num_eval_samples 50` |
| `results/part3/summary.json` | `part3_collect.py` |
| `results/part3/theoremqa_theorems_g-cen_n76_Qwen_Qwen3.5-4B_Gcen/run_stats.json` | `cd repo/src && VLLM_BASE_URL=http://localhost:8000/v1 WANDB_MODE=disabled python run.py --subset theoremqa_theorems --tree_version g-cen --num_iters 20 --llm_api_backend vllm --llm Qwen/Qwen3.5-4B --num_eval_samples 76 --run_seed 0 --llm_temperature 0 --structured_output` |
| `results/part3/theoremqa_theorems_g-cen_n76_Qwen_Qwen3.5-4B_Gcen2/run_stats.json` | `cd repo/src && VLLM_BASE_URL=http://localhost:8001/v1 WANDB_MODE=disabled python run.py --subset theoremqa_theorems --tree_version g-cen --num_iters 20 --llm_api_backend vllm --llm Qwen/Qwen3.5-4B --num_eval_samples 76 --run_seed 1 --llm_temperature 0 --structured_output` |
| `results/part3/theoremqa_theorems_g-desc_n76_Qwen_Qwen3.5-4B_Gdesc/run_stats.json` | `cd repo/src && VLLM_BASE_URL=http://localhost:8000/v1 WANDB_MODE=disabled python run.py --subset theoremqa_theorems --tree_version g-desc --num_iters 20 --llm_api_backend vllm --llm Qwen/Qwen3.5-4B --num_eval_samples 76 --run_seed 0 --llm_temperature 0 --structured_output` |
| `results/part3/theoremqa_theorems_h_n76_Qwen_Qwen3.5-4B_H/run_stats.json` | `cd repo/src && VLLM_BASE_URL=http://localhost:8000/v1 WANDB_MODE=disabled python run.py --subset theoremqa_theorems --tree_version h --num_iters 20 --llm_api_backend vllm --llm Qwen/Qwen3.5-4B --num_eval_samples 76 --run_seed 0 --llm_temperature 0 --structured_output` |
| `results/part3/theoremqa_theorems_kmeans-d5_n76_Qwen_Qwen3.5-4B_C5/run_stats.json` | `cd repo/src && VLLM_BASE_URL=http://localhost:8000/v1 WANDB_MODE=disabled python run.py --subset theoremqa_theorems --tree_version kmeans-d5 --num_iters 20 --llm_api_backend vllm --llm Qwen/Qwen3.5-4B --num_eval_samples 76 --run_seed 0 --llm_temperature 0 --structured_output` |
| `results/part3/theoremqa_theorems_kmeans_n76_Qwen_Qwen3.5-4B_C/run_stats.json` | `cd repo/src && VLLM_BASE_URL=http://localhost:8000/v1 WANDB_MODE=disabled python run.py --subset theoremqa_theorems --tree_version kmeans --num_iters 20 --llm_api_backend vllm --llm Qwen/Qwen3.5-4B --num_eval_samples 76 --run_seed 0 --llm_temperature 0 --structured_output` |
| `results/part3/theoremqa_theorems_kmupper-tdleaves_n76_Qwen_Qwen3.5-4B_F/run_stats.json` | `cd repo/src && VLLM_BASE_URL=http://localhost:8000/v1 WANDB_MODE=disabled python run.py --subset theoremqa_theorems --tree_version kmupper-tdleaves --num_iters 20 --llm_api_backend vllm --llm Qwen/Qwen3.5-4B --num_eval_samples 76 --run_seed 0 --llm_temperature 0 --structured_output` |
| `results/part3/theoremqa_theorems_r_n76_Qwen_Qwen3.5-4B_R/run_stats.json` | `cd repo/src && VLLM_BASE_URL=http://localhost:8001/v1 WANDB_MODE=disabled python run.py --subset theoremqa_theorems --tree_version r --num_iters 20 --llm_api_backend vllm --llm Qwen/Qwen3.5-4B --num_eval_samples 76 --run_seed 0 --llm_temperature 0 --structured_output` |
| `results/part3/theoremqa_theorems_td-kmleaves_n76_Qwen_Qwen3.5-4B_E/run_stats.json` | `cd repo/src && VLLM_BASE_URL=http://localhost:8000/v1 WANDB_MODE=disabled python run.py --subset theoremqa_theorems --tree_version td-kmleaves --num_iters 20 --llm_api_backend vllm --llm Qwen/Qwen3.5-4B --num_eval_samples 76 --run_seed 0 --llm_temperature 0 --structured_output` |
| `results/part3/theoremqa_theorems_top-down-after-dynamic-updates_n50_Qwen_Qwen3.5-4B/run_stats.json` | `cd repo/src && VLLM_BASE_URL=http://localhost:8000/v1 WANDB_MODE=disabled python run.py --subset theoremqa_theorems --tree_version top-down-after-dynamic-updates --num_iters 20 --llm_api_backend vllm --llm Qwen/Qwen3.5-4B --num_eval_samples 50` |
| `results/part3/theoremqa_theorems_top-down-redesc_n76_Qwen_Qwen3.5-4B_B/run_stats.json` | `cd repo/src && VLLM_BASE_URL=http://localhost:8000/v1 WANDB_MODE=disabled python run.py --subset theoremqa_theorems --tree_version top-down-redesc --num_iters 20 --llm_api_backend vllm --llm Qwen/Qwen3.5-4B --num_eval_samples 76 --run_seed 0 --llm_temperature 0 --structured_output` |
| `results/part3/theoremqa_theorems_top-down_n50_Qwen_Qwen3.5-4B/run_stats.json` | `cd repo/src && VLLM_BASE_URL=http://localhost:8000/v1 WANDB_MODE=disabled python run.py --subset theoremqa_theorems --tree_version top-down --num_iters 20 --llm_api_backend vllm --llm Qwen/Qwen3.5-4B --num_eval_samples 50` |
| `results/part3/theoremqa_theorems_top-down_n5_Qwen_Qwen3.5-4B_smoke_t0so/run_stats.json` | `cd repo/src && VLLM_BASE_URL=http://localhost:8000/v1 WANDB_MODE=disabled python run.py --subset theoremqa_theorems --tree_version top-down --num_iters 20 --llm_api_backend vllm --llm Qwen/Qwen3.5-4B --num_eval_samples 5 --run_seed 0 --llm_temperature 0 --structured_output` |
| `results/part3/theoremqa_theorems_top-down_n76_Qwen_Qwen3.5-4B_A/run_stats.json` | `cd repo/src && VLLM_BASE_URL=http://localhost:8000/v1 WANDB_MODE=disabled python run.py --subset theoremqa_theorems --tree_version top-down --num_iters 20 --llm_api_backend vllm --llm Qwen/Qwen3.5-4B --num_eval_samples 76 --run_seed 0 --llm_temperature 0 --structured_output` |
| `results/part3/theoremqa_theorems_top-down_n76_Qwen_Qwen3.5-4B_A2/run_stats.json` | `cd repo/src && VLLM_BASE_URL=http://localhost:8000/v1 WANDB_MODE=disabled python run.py --subset theoremqa_theorems --tree_version top-down --num_iters 20 --llm_api_backend vllm --llm Qwen/Qwen3.5-4B --num_eval_samples 76 --run_seed 1 --llm_temperature 0 --structured_output` |
| `results/part3/theoremqa_theorems_top-down_n76_Qwen_Qwen3.5-4B_D/run_stats.json` | `cd repo/src && VLLM_BASE_URL=http://localhost:8000/v1 WANDB_MODE=disabled python run.py --subset theoremqa_theorems --tree_version top-down --num_iters 20 --llm_api_backend vllm --llm Qwen/Qwen3.5-4B --num_eval_samples 76 --run_seed 0 --calibrated_beam --llm_temperature 0 --structured_output` |
| `results/robustness/by_iteration_vs_B.json` | `robustness.py` |
| `results/robustness/evidence.json` | `robustness.py` |
| `results/robustness/iteration_curves.json` | `robustness.py` |
| `results/robustness/tht_contrasts.json` | `robustness.py` |
| `results/round2/build_kmeans_tree.json` | `build_kmeans_tree.py` |
| `results/round2/describe_B.json` | `describe_tree.py --subset theoremqa_theorems --in_version top-down --out_version top-down-redesc --prompt fig13 --out_json /scratch2/lavanya.patil/lattice_trees/results/round2/describe_B.json` |
| `results/round2/describe_C.json` | `describe_tree.py --subset theoremqa_theorems --in_version kmeans-nodesc --out_version kmeans --prompt fig13 --out_json /scratch2/lavanya.patil/lattice_trees/results/round2/describe_C.json` |
| `results/round2/describe_pilot_fig13.json` | `describe_tree.py --in_version top-down --prompt fig13 --pilot 40 --out_json /scratch2/lavanya.patil/lattice_trees/results/round2/describe_pilot_fig13.json` |
| `results/round2/diag_theoremqa_theorems-top-down-redesc+kmeans.json` | `part1_diagnostics.py --subset theoremqa_theorems --trees top-down-redesc kmeans` |
| `results/round2/oracle_theoremqa_theorems_kmeans.json` | `sim_walker.py --subset theoremqa_theorems --tree kmeans --scorer oracle --num_iters 40 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/round2/oracle_theoremqa_theorems_kmeans.json` |
| `results/round2/oracle_theoremqa_theorems_top-down-redesc.json` | `sim_walker.py --subset theoremqa_theorems --tree top-down-redesc --scorer oracle --num_iters 40 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/round2/oracle_theoremqa_theorems_top-down-redesc.json` |
| `results/round2/summary.json` | `round2_report.py` |
| `results/round2/walker_theoremqa_theorems_kmeans_centroid.json` | `sim_walker.py --subset theoremqa_theorems --tree kmeans --scorer emb-centroid --num_iters 20 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/round2/walker_theoremqa_theorems_kmeans_centroid.json` |
| `results/round2/walker_theoremqa_theorems_kmeans_desc.json` | `sim_walker.py --subset theoremqa_theorems --tree kmeans --scorer emb-desc --num_iters 20 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/round2/walker_theoremqa_theorems_kmeans_desc.json` |
| `results/round2/walker_theoremqa_theorems_top-down-redesc_centroid.json` | `sim_walker.py --subset theoremqa_theorems --tree top-down-redesc --scorer emb-centroid --num_iters 20 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/round2/walker_theoremqa_theorems_top-down-redesc_centroid.json` |
| `results/round2/walker_theoremqa_theorems_top-down-redesc_desc.json` | `sim_walker.py --subset theoremqa_theorems --tree top-down-redesc --scorer emb-desc --num_iters 20 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/round2/walker_theoremqa_theorems_top-down-redesc_desc.json` |
| `results/round2/wrong_turn.json` | `wrong_turn.py --runs A B C` |
| `results/round3/build_round3_trees.json` | `build_round3_trees.py` |
| `results/round3/describe_C5.json` | `describe_tree.py --subset theoremqa_theorems --in_version kmeans-d5-nodesc --out_version kmeans-d5 --prompt fig13 --out_json /scratch2/lavanya.patil/lattice_trees/results/round3/describe_C5.json` |
| `results/round3/describe_E.json` | `describe_tree.py --subset theoremqa_theorems --in_version td-kmleaves-nodesc --out_version td-kmleaves --prompt fig13 --out_json /scratch2/lavanya.patil/lattice_trees/results/round3/describe_E.json` |
| `results/round3/describe_F.json` | `describe_tree.py --subset theoremqa_theorems --in_version kmupper-tdleaves-nodesc --out_version kmupper-tdleaves --prompt fig13 --out_json /scratch2/lavanya.patil/lattice_trees/results/round3/describe_F.json` |
| `results/round3/diag_theoremqa_theorems-td-kmleaves+kmupper-tdleaves+kmeans-d5.json` | `part1_diagnostics.py --subset theoremqa_theorems --trees td-kmleaves kmupper-tdleaves kmeans-d5 --round_dir round3` |
| `results/round3/oracle_theoremqa_theorems_kmeans-d5.json` | `sim_walker.py --subset theoremqa_theorems --tree kmeans-d5 --scorer oracle --num_iters 40 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/round3/oracle_theoremqa_theorems_kmeans-d5.json` |
| `results/round3/oracle_theoremqa_theorems_kmupper-tdleaves.json` | `sim_walker.py --subset theoremqa_theorems --tree kmupper-tdleaves --scorer oracle --num_iters 40 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/round3/oracle_theoremqa_theorems_kmupper-tdleaves.json` |
| `results/round3/oracle_theoremqa_theorems_td-kmleaves.json` | `sim_walker.py --subset theoremqa_theorems --tree td-kmleaves --scorer oracle --num_iters 40 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/round3/oracle_theoremqa_theorems_td-kmleaves.json` |
| `results/round3/summary.json` | `round3_report.py` |
| `results/round3/walker_theoremqa_theorems_kmeans-d5_centroid.json` | `sim_walker.py --subset theoremqa_theorems --tree kmeans-d5 --scorer emb-centroid --num_iters 20 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/round3/walker_theoremqa_theorems_kmeans-d5_centroid.json` |
| `results/round3/walker_theoremqa_theorems_kmeans-d5_desc.json` | `sim_walker.py --subset theoremqa_theorems --tree kmeans-d5 --scorer emb-desc --num_iters 20 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/round3/walker_theoremqa_theorems_kmeans-d5_desc.json` |
| `results/round3/walker_theoremqa_theorems_kmupper-tdleaves_centroid.json` | `sim_walker.py --subset theoremqa_theorems --tree kmupper-tdleaves --scorer emb-centroid --num_iters 20 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/round3/walker_theoremqa_theorems_kmupper-tdleaves_centroid.json` |
| `results/round3/walker_theoremqa_theorems_kmupper-tdleaves_desc.json` | `sim_walker.py --subset theoremqa_theorems --tree kmupper-tdleaves --scorer emb-desc --num_iters 20 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/round3/walker_theoremqa_theorems_kmupper-tdleaves_desc.json` |
| `results/round3/walker_theoremqa_theorems_td-kmleaves_centroid.json` | `sim_walker.py --subset theoremqa_theorems --tree td-kmleaves --scorer emb-centroid --num_iters 20 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/round3/walker_theoremqa_theorems_td-kmleaves_centroid.json` |
| `results/round3/walker_theoremqa_theorems_td-kmleaves_desc.json` | `sim_walker.py --subset theoremqa_theorems --tree td-kmleaves --scorer emb-desc --num_iters 20 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/round3/walker_theoremqa_theorems_td-kmleaves_desc.json` |
| `results/round3/wrong_turn.json` | `wrong_turn.py --runs B C C5 E F --out /scratch2/lavanya.patil/lattice_trees/results/round3/wrong_turn --fig /scratch2/lavanya.patil/lattice_trees/figs/round3_wrong_turn.png` |
| `results/round4/build_round4_trees.json` | `build_round4_trees.py` |
| `results/round4/describe_Gcen.json` | `describe_tree.py --subset theoremqa_theorems --in_version g-cen-nodesc --out_version g-cen --prompt fig13 --keep_height1 --base_url http://127.0.0.1:8000/v1 --out_json /scratch2/lavanya.patil/lattice_trees/results/round4/describe_Gcen.json` |
| `results/round4/describe_Gdesc.json` | `describe_tree.py --subset theoremqa_theorems --in_version g-desc-nodesc --out_version g-desc --prompt fig13 --keep_height1 --base_url http://127.0.0.1:8000/v1 --out_json /scratch2/lavanya.patil/lattice_trees/results/round4/describe_Gdesc.json` |
| `results/round4/diag_theoremqa_theorems-g-cen+g-desc.json` | `part1_diagnostics.py --subset theoremqa_theorems --trees g-cen g-desc --round_dir round4` |
| `results/round4/oracle_theoremqa_theorems_g-cen.json` | `sim_walker.py --subset theoremqa_theorems --tree g-cen --scorer oracle --num_iters 40 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/round4/oracle_theoremqa_theorems_g-cen.json` |
| `results/round4/oracle_theoremqa_theorems_g-desc.json` | `sim_walker.py --subset theoremqa_theorems --tree g-desc --scorer oracle --num_iters 40 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/round4/oracle_theoremqa_theorems_g-desc.json` |
| `results/round4/seed1_rule_biology.json` | `seed1_rule.py biology 103` |
| `results/round4/seed1_rule_robotics.json` | `seed1_rule.py robotics 101` |
| `results/round4/summary.json` | `round4_report.py` |
| `results/round4/walker_theoremqa_theorems_g-cen_centroid.json` | `sim_walker.py --subset theoremqa_theorems --tree g-cen --scorer emb-centroid --num_iters 20 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/round4/walker_theoremqa_theorems_g-cen_centroid.json` |
| `results/round4/walker_theoremqa_theorems_g-cen_desc.json` | `sim_walker.py --subset theoremqa_theorems --tree g-cen --scorer emb-desc --num_iters 20 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/round4/walker_theoremqa_theorems_g-cen_desc.json` |
| `results/round4/walker_theoremqa_theorems_g-desc_centroid.json` | `sim_walker.py --subset theoremqa_theorems --tree g-desc --scorer emb-centroid --num_iters 20 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/round4/walker_theoremqa_theorems_g-desc_centroid.json` |
| `results/round4/walker_theoremqa_theorems_g-desc_desc.json` | `sim_walker.py --subset theoremqa_theorems --tree g-desc --scorer emb-desc --num_iters 20 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/round4/walker_theoremqa_theorems_g-desc_desc.json` |
| `results/round4/wrong_turn.json` | `wrong_turn.py --runs B F Gcen Gdesc --out /scratch2/lavanya.patil/lattice_trees/results/round4/wrong_turn --fig /scratch2/lavanya.patil/lattice_trees/figs/round4_wrong_turn.png` |
| `results/round5/build_round5_trees.json` | `build_round5_trees.py` |
| `results/round5/describe_H.json` | `describe_tree.py --subset theoremqa_theorems --in_version h-nodesc --out_version h --prompt fig13 --base_url http://127.0.0.1:8000/v1 --out_json /scratch2/lavanya.patil/lattice_trees/results/round5/describe_H.json` |
| `results/round5/describe_R.json` | `describe_tree.py --subset theoremqa_theorems --in_version r-nodesc --out_version r --prompt fig13 --keep_height1 --base_url http://127.0.0.1:8001/v1 --out_json /scratch2/lavanya.patil/lattice_trees/results/round5/describe_R.json` |
| `results/round5/diag_theoremqa_theorems-h.json` | `part1_diagnostics.py --subset theoremqa_theorems --trees h --round_dir round5` |
| `results/round5/diag_theoremqa_theorems-r.json` | `part1_diagnostics.py --subset theoremqa_theorems --trees r --round_dir round5` |
| `results/round5/oracle_theoremqa_theorems_h.json` | `sim_walker.py --subset theoremqa_theorems --tree h --scorer oracle --num_iters 40 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/round5/oracle_theoremqa_theorems_h.json` |
| `results/round5/oracle_theoremqa_theorems_r.json` | `sim_walker.py --subset theoremqa_theorems --tree r --scorer oracle --num_iters 40 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/round5/oracle_theoremqa_theorems_r.json` |
| `results/round5/summary.json` | `round5_report.py` |
| `results/round5/walker_theoremqa_theorems_h_centroid.json` | `sim_walker.py --subset theoremqa_theorems --tree h --scorer emb-centroid --num_iters 20 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/round5/walker_theoremqa_theorems_h_centroid.json` |
| `results/round5/walker_theoremqa_theorems_h_desc.json` | `sim_walker.py --subset theoremqa_theorems --tree h --scorer emb-desc --num_iters 20 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/round5/walker_theoremqa_theorems_h_desc.json` |
| `results/round5/walker_theoremqa_theorems_r_centroid.json` | `sim_walker.py --subset theoremqa_theorems --tree r --scorer emb-centroid --num_iters 20 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/round5/walker_theoremqa_theorems_r_centroid.json` |
| `results/round5/walker_theoremqa_theorems_r_desc.json` | `sim_walker.py --subset theoremqa_theorems --tree r --scorer emb-desc --num_iters 20 --workers 16 --out /scratch2/lavanya.patil/lattice_trees/results/round5/walker_theoremqa_theorems_r_desc.json` |
| `results/round5/wrong_turn.json` | `wrong_turn.py --runs B Gcen Gcen2 H R --out /scratch2/lavanya.patil/lattice_trees/results/round5/wrong_turn --fig /scratch2/lavanya.patil/lattice_trees/figs/round5_wrong_turn.png` |
| `results/round6/build_round6_bio_trees.json` | `build_round6_bio_trees.py` |
| `results/round6/describe_HYB.json` | `describe_tree.py --subset biology --in_version hy-b-nodesc --out_version hy-b --prompt fig13 --keep_height1 --base_url http://127.0.0.1:8000/v1 --out_json /scratch2/lavanya.patil/lattice_trees/results/round6/describe_HYB.json` |
| `results/round6/describe_HYF.json` | `describe_tree.py --subset biology --in_version hy-f-nodesc --out_version hy-f --prompt fig13 --keep_height1 --base_url http://127.0.0.1:8001/v1 --out_json /scratch2/lavanya.patil/lattice_trees/results/round6/describe_HYF.json` |
| `results/round6/describe_HYG.json` | `describe_tree.py --subset biology --in_version hy-gcen-nodesc --out_version hy-gcen --prompt fig13 --keep_height1 --base_url http://127.0.0.1:8000/v1 --out_json /scratch2/lavanya.patil/lattice_trees/results/round6/describe_HYG.json` |
| `results/round6/describe_HYR.json` | `describe_tree.py --subset biology --in_version hy-r-nodesc --out_version hy-r --prompt fig13 --keep_height1 --base_url http://127.0.0.1:8001/v1 --out_json /scratch2/lavanya.patil/lattice_trees/results/round6/describe_HYR.json` |
| `results/round6/diag_biology-hy-b.json` | `part1_diagnostics.py --subset biology --trees hy-b --round_dir round6` |
| `results/round6/diag_biology-hy-f.json` | `part1_diagnostics.py --subset biology --trees hy-f --round_dir round6` |
| `results/round6/diag_biology-hy-gcen.json` | `part1_diagnostics.py --subset biology --trees hy-gcen --round_dir round6` |
| `results/round6/diag_biology-hy-r.json` | `part1_diagnostics.py --subset biology --trees hy-r --round_dir round6` |
| `results/round6/oracle_biology_hy-b.json` | `sim_walker.py --subset biology --tree hy-b --scorer oracle --num_iters 40 --workers 8 --out /scratch2/lavanya.patil/lattice_trees/results/round6/oracle_biology_hy-b.json` |
| `results/round6/oracle_biology_hy-f.json` | `sim_walker.py --subset biology --tree hy-f --scorer oracle --num_iters 40 --workers 8 --out /scratch2/lavanya.patil/lattice_trees/results/round6/oracle_biology_hy-f.json` |
| `results/round6/oracle_biology_hy-gcen.json` | `sim_walker.py --subset biology --tree hy-gcen --scorer oracle --num_iters 40 --workers 8 --out /scratch2/lavanya.patil/lattice_trees/results/round6/oracle_biology_hy-gcen.json` |
| `results/round6/oracle_biology_hy-r.json` | `sim_walker.py --subset biology --tree hy-r --scorer oracle --num_iters 40 --workers 8 --out /scratch2/lavanya.patil/lattice_trees/results/round6/oracle_biology_hy-r.json` |
| `results/round6/placement_similarity.json` | `placement_similarity.py` |
| `results/round6/summary.json` | `round6_report.py` |
| `results/round6/walker_biology_hy-b_centroid.json` | `sim_walker.py --subset biology --tree hy-b --scorer emb-centroid --num_iters 20 --workers 8 --out /scratch2/lavanya.patil/lattice_trees/results/round6/walker_biology_hy-b_centroid.json` |
| `results/round6/walker_biology_hy-b_desc.json` | `sim_walker.py --subset biology --tree hy-b --scorer emb-desc --num_iters 20 --workers 8 --out /scratch2/lavanya.patil/lattice_trees/results/round6/walker_biology_hy-b_desc.json` |
| `results/round6/walker_biology_hy-f_centroid.json` | `sim_walker.py --subset biology --tree hy-f --scorer emb-centroid --num_iters 20 --workers 8 --out /scratch2/lavanya.patil/lattice_trees/results/round6/walker_biology_hy-f_centroid.json` |
| `results/round6/walker_biology_hy-f_desc.json` | `sim_walker.py --subset biology --tree hy-f --scorer emb-desc --num_iters 20 --workers 8 --out /scratch2/lavanya.patil/lattice_trees/results/round6/walker_biology_hy-f_desc.json` |
| `results/round6/walker_biology_hy-gcen_centroid.json` | `sim_walker.py --subset biology --tree hy-gcen --scorer emb-centroid --num_iters 20 --workers 8 --out /scratch2/lavanya.patil/lattice_trees/results/round6/walker_biology_hy-gcen_centroid.json` |
| `results/round6/walker_biology_hy-gcen_desc.json` | `sim_walker.py --subset biology --tree hy-gcen --scorer emb-desc --num_iters 20 --workers 8 --out /scratch2/lavanya.patil/lattice_trees/results/round6/walker_biology_hy-gcen_desc.json` |
| `results/round6/walker_biology_hy-r_centroid.json` | `sim_walker.py --subset biology --tree hy-r --scorer emb-centroid --num_iters 20 --workers 8 --out /scratch2/lavanya.patil/lattice_trees/results/round6/walker_biology_hy-r_centroid.json` |
| `results/round6/walker_biology_hy-r_desc.json` | `sim_walker.py --subset biology --tree hy-r --scorer emb-desc --num_iters 20 --workers 8 --out /scratch2/lavanya.patil/lattice_trees/results/round6/walker_biology_hy-r_desc.json` |
| `results/round6/wrong_turn.json` | `wrong_turn.py --subset biology --runs HY HYB HYG HYR HYF --out /scratch2/lavanya.patil/lattice_trees/results/round6/wrong_turn --fig /scratch2/lavanya.patil/lattice_trees/figs/round6_wrong_turn.png` |

Tables and figures: `python make_report.py` → `results/tables.md`, `figs/*.png`; this file: `python fill_results.py`.
Part 3 runs: `bash scripts/part3_run.sh <subset> <tree> 50` (driven by `scripts/run_part3_main.sh` and `scripts/run_part3_resume.sh`),
collected with `python part3_collect.py`; paired comparison `python part3_paired.py`.
