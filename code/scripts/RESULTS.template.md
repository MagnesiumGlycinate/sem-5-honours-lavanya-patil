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

__PART1_TABLES__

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

__PART2_TABLES__

#### Paired comparisons with 95% bootstrap CIs

Per-query differences B − A on the same queries; bootstrap seed 0, 10,000 resamples; `*` = CI excludes 0
(`results/part2/paired_ci.json`, `python part2_paired.py`). LLM rows use the Part 3 runs (first 50 only).

__PART2_PAIRED__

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

__PART3_TABLE__

**Paired tree comparison** (same 50 queries, per-query difference at iteration 20; bootstrap seed 0, 10,000 resamples;
`results/part3/paired_tree_diff.json`):

__PAIRED_TABLE__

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

__ROUND2_TABLES__

![LLM walker](figs/round2_llm.png)
![Trees A, B, C](figs/round2_trees.png)

#### Wrong turns (CPU only, from the saved round-2 search trees)

`scripts/wrong_turn.py` reads run.py's `all_eval_sample_dicts-*.pkl`. A node counts as *opened* if the walker expanded it (the LLM
scored its children). For each query, the **wrong-turn depth** is the shallowest depth (1 = children of the root) at which the query
has gold-path internal nodes and the walker opened none of them; "no wrong turn" means the walker opened the leaf-parent of every gold
document. Because opening is prefix-closed, this equals 1 + the deepest depth reached along any gold path. Cell = queries (share),
mean nDCG@10 of those queries. Gold documents sit at depth 3 or 4 in A/B and at depth 4 in C, so the last possible wrong turn is at depth 3 in all three.

__WRONG_TURN__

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

__ROUND3_TABLES__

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

__ROUND4_TABLES__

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

__ROUND5_TABLES__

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

__ROBUSTNESS__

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

__ROUND6_TABLES__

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

__COMMANDS__
