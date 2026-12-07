# NEXT — plans only (NOT run): cheap tree builders, and a second subset for the A vs C gap

Every builder below produces a tree in LATTICE's pickle format (`SemanticNode.to_dict()`), and each one gets the same
evaluation as the released trees: Part 1 diagnostics + oracle, Part 2 embedding walker (desc + centroid), Part 3 LLM walker.

## What the cost estimates are built from (all measured in this pilot)

| quantity | value | source |
|---|---|---|
| Embedding throughput, Qwen3-Embedding-0.6B fp16, 1× RTX A4000, max_len 1024 | biology 57,359 docs in 227 s; robotics 61,961 in 300 s; ThT 23,839 in 339 s (longer docs) → **6.6–23.7 min per 100K docs** | `data/emb/<subset>/embed_info.json` (`docs_sec`) |
| Tokens to describe every internal node bottom-up (input = children's descs, output = node desc), Qwen3.5 tokenizer | ThT top-down: 8.23M in / 0.44M out for 23,839 docs (2,421 internal nodes); biology hybrid: 5.71M / 0.32M for 57,359 docs; robotics hybrid: 6.79M / 0.51M for 61,961 docs. Largest single node: 27K (ThT) and 35K (robotics) input tokens, so some leaf-parent prompts exceed `--max-model-len 32768` and need chunking. | `results/part1/summary_token_cost.json` |
| Qwen3.5-4B serving throughput, 1× A4000, vLLM 0.19, 20 concurrent requests | 48.05M prompt + 7.84M generated tokens in 9.65 h of LATTICE runs | `results/part3/summary.json` |

**Turning tokens into hours (estimate).** The Part 3 runs mix prefill and decode, so a single tokens/s figure is not
identifiable. I bound the time by scaling the measured 9.65 h by the prompt-token ratio and by the generated-token ratio:

- describing a ThT-shaped tree: 8.23/48.05 × 9.65 h = **1.65 h** (prompt-bound) vs 0.44/7.84 × 9.65 h = **0.54 h** (decode-bound)
- **per 100K docs**: ThT-like (long docs, ~1 internal node per 10 docs) **2.3–6.9 A4000-h**; biology-like (~1 per 23 docs) **0.7–2.0 A4000-h**
- Paper reference: ~6 h per 100K docs for the top-down build (Gemini API, includes LLM clustering at every level).

These are estimates derived from measured counts; they assume a new tree has a similar number of internal nodes and
similar description lengths. The first thing Part 4 will do is measure the real number on ThT.

## Builders

### 1. RAPTOR-style GMM clustering
- **Recipe:** doc embeddings (Part 2, reuse) → UMAP to ~10-d (`random_state=0`, fixed `n_neighbors`) → GMM with BIC model selection
  per level, `reg_covar=1e-2`, `random_state=0`; recurse on cluster summaries until the root has ≤ 25 children (to match the
  measured root branching 8–22). Soft assignments are hardened to argmax, since LATTICE needs a tree.
- **LLM cost:** descriptions bottom-up with Qwen3.5-4B; same order as the table above: **0.7–6.9 A4000-h per 100K docs**.
- **Other cost:** embeddings 0 (reuse) or 6.6–23.7 min per 100K docs; UMAP + GMM on CPU (not measured here; UMAP on 100K × 1024 is
  typically minutes; BIC sweeps multiply GMM fits, so cap the sweep).
- **Risk:** RAPTOR re-embeds summaries at every level, so the higher levels depend on LLM output; record the seed of every stage.

### 2. Hybrid: k-means at the bottom, LLM clustering only for the top 2 levels (LATTICE's suggested future work)
- **Recipe:** Part 4's hierarchical k-means for everything below depth 2. Then give the LLM the descriptions of the depth-2 clusters
  (ThT: 252 nodes under 22 depth-1 nodes in the released top-down tree) and ask it to group them into the top two levels.
- **LLM cost:** the bottom descriptions as in Part 4; the clustering step reads only the depth-2 descriptions (ThT: ~252 × ~180 tokens
  ≈ 45K tokens per pass, a few passes). Clustering adds minutes, not hours; the total is dominated by descriptions: **0.7–6.9 A4000-h
  per 100K docs**.
- **Why:** Part 1 shows gold sits under one depth-1 subtree in the released trees. If the top levels decide which branch the walker
  takes first, LLM grouping there may buy most of the top-down tree's benefit at a fraction of the cost.

### 3. GraphRAG-style Leiden communities
- **Recipe:** kNN graph over doc embeddings (k = 15, cosine, exact on GPU), hierarchical Leiden (`graspologic` or `leidenalg`,
  fixed seed), community levels → tree levels; cap community size so leaf-parents hold ≤ ~32 docs (released median branching 10–32).
- **LLM cost:** descriptions only (as above). Full GraphRAG entity/relation extraction is **not** included: it would need an LLM pass
  over every document (ThT alone: 23,839 docs × ~327 tokens mean leaf length ≈ 7.8M input tokens before any output), so it is the
  most expensive option and is out of scope unless the doc-kNN version shows promise.
- **Other cost:** kNN on 100K × 1024 on one GPU: seconds to minutes; Leiden: minutes on CPU (not measured).

### 4. Hierarchy from HNSW layers
- **Recipe:** build HNSW (hnswlib or faiss, `M=16`, fixed seed) on doc embeddings. Layer ℓ holds ~N·M^-ℓ nodes. Each node at layer ℓ
  is parented to its nearest node at layer ℓ+1; the top layer's nodes hang off a root. Leaves = all docs.
- **LLM cost: zero, optionally.** Internal nodes are documents themselves, so their `desc` can be the representative document's text
  (no summaries). A second variant adds LLM descriptions (cost as above) to separate "structure" from "description quality".
- **Other cost:** HNSW build on 100K docs is minutes on CPU (not measured).
- **Watch:** branching per layer is ~M on average but very uneven; Part 1's shape and dispersion diagnostics will show whether the
  oracle ceiling at N=20 survives.

## Evaluation protocol for all builders (lessons from Parts 1–3)
1. Part 1 + oracle first (CPU, minutes). A builder whose oracle ceiling at N=20 is far below 100% is limited by structure, whatever the scorer.
2. Part 2 embedding walker with **centroid** vectors (no LLM needed) and with desc vectors once descriptions exist. The placebo
   showed this cheap walker separates coherent from incoherent trees by 12–28 nDCG@10 (centroid vectors, all queries).
3. Part 3 only for builders that pass 1–2, and with more statistical power than this pilot: the released-tree differences under the
   LLM walker were 3.6–6.0 nDCG@10 with paired 95% CIs that all include 0 (`results/part3/paired_tree_diff.json`). Use the full query
   set (est. 2.6–3.0 h per run on one A4000, scaling the measured 50-query wall times linearly to 103 / 101 / 76 queries) and ≥ 2 repeats, since run.py
   samples at vLLM's default temperature 1.0.

## Second subset for the A vs C gap (plan only, NOT run)

**Released tree versions** in HF `quicktensor/lattice-bright-trees` @ `65694bf` (listed with `HfApi().dataset_info(..., files_metadata=True)`;
document counts from the `xlangai/BRIGHT` dataset card @ `8c3fa98`):

| BRIGHT subset | documents | queries | released trees |
|---|---|---|---|
| pony | 7,894 | 112 | bottom-up, hybrid |
| theoremqa_theorems | 23,839 | 76 | **top-down**, top-down-after-dynamic-updates |
| economics | 50,220 | 103 | bottom-up, hybrid |
| psychology | 52,835 | 101 | bottom-up, hybrid |
| biology | 57,359 | 103 | bottom-up, hybrid |
| sustainable_living | 60,792 | 108 | bottom-up, hybrid |
| robotics | 61,961 | 101 | bottom-up, hybrid |
| stackoverflow | 107,081 | 117 | bottom-up, hybrid |
| earth_science | 121,249 | 116 | bottom-up, hybrid |
| aops | 188,002 | 111 | **top-down** |
| theoremqa_questions | 188,002 | 194 | **top-down** |
| leetcode | 413,932 | 142 | **top-down** |

The aops and theoremqa_questions pickles are **byte-identical** (sha256 `2094f1a0…ba240`, 256.5 MB). Both splits have 188,002 documents,
so they appear to share one corpus and one tree (to be checked by comparing document ids before any run).

**Proposal: the aops / theoremqa_questions corpus (188,002 docs), queries from `aops`.** It is the smallest corpus with a released top-down
tree after theoremqa_theorems (leetcode is 2.2× larger). Because the tree is shared, trees A and C built once serve both query sets. Start
with aops (111 queries, the cheaper LLM runs); theoremqa_questions (194 queries) can reuse the same trees later. Its queries are
competition-math problems that retrieve problems solved with the same technique, a different task from ThT's theorem retrieval, which is
what a second check should test.

**Steps and cost** (estimates, scaled from measured ThT numbers; every run on one A4000):

| step | how | estimate |
|---|---|---|
| download tree A and BRIGHT aops split | `setup_repo_trees.sh` with `--include aops/*`; `load_bright('aops')` | 257 MB + the split, ~5–10 min at ~2 MB/s |
| Part 1 on A (shape, gold dispersion, oracle N≤40) | `part1_diagnostics.py`, `sim_walker.py --scorer oracle` | < 1 h CPU (tree 8× ThT) |
| embed 188K docs + A's internal descriptions | `embed.py --subset aops` | ~15–40 min GPU (ThT: 339 s for 23.8K long docs; biology 227 s for 57K) |
| build C | `build_kmeans_tree.py --subset aops`, matched to A's depth-1/2 counts and leaf-parents | ~5–20 min CPU |
| descriptions for C (Figure 13, same settings) | `describe_tree.py`, resumable per node | **~17.6 h** (2.23 h × 188,002 / 23,839), ~29M generated tokens |
| LLM walker A, A2 (seed 1), C | `part3_run.sh aops <tree> 111 <tag> --run_seed s --llm_temperature 0 --structured_output` | ~3.3 h each (ThT: 136–146 min / 76 queries), ~10 h |
| embedding walkers + oracle for C, report | as round 2 | ~0.5 h |
| **total** | | **≈ 29 GPU-h, ~1.3 days on one GPU**; disk < 2 GB |

Constraints and choices to decide before running:
- The description job (~17.6 h) is over the 8 h per-job limit. `describe_tree.py` checkpoints every node, so it can run as three
  resumable chunks of < 8 h each (stop after a height level, restart), or on two GPUs with one vLLM server each.
- A vs C on ThT compared released (paper-written) descriptions with 4B-written ones; that was fair only because B ≈ A there
  (+1.71 [−2.91, +6.62]). On a new subset that has to be shown again, so the full check is A, A2, B, C. B adds another ~17.6 h of
  descriptions and a 3.3 h run (≈ 50 GPU-h in total). Minimal version: A, A2, C only, with the caveat stated.
- Matching: aops' tree A must be inspected first (depth, branching, leaf-parent count). C should match its per-depth counts the way
  round 2 did, and if C again comes out shallower than A, build its depth-matched version too (as C5 in round 3).

## Biology and robotics, released bottom-up vs hybrid, round-2 protocol, all queries (plan only, NOT run)

**Why.** In both subsets the released `bottom-up` and `hybrid` trees have identical leaf-parent groups and differ only above them
(RESULTS, mismatch 2). Re-running them under the round-2 protocol tests different upper levels outside maths, and no descriptions need to
be written (both trees are used as released). The released files do not record how each upper level was built, so reading the
comparison as "LLM-built vs cheap upper levels" relies on the paper's description of the two builders.

**Protocol** (as round 2): Qwen3.5-4B, one vLLM server on one A4000, `--llm_temperature 0 --structured_output --run_seed 0`, all queries
(biology 103, robotics 101), default search settings; paired bootstrap 95% CIs over queries (seed 0, 10,000 resamples).

| run | command (from `lattice_trees/`) |
|---|---|
| bio-BU | `bash scripts/part3_run.sh biology bottom-up 103 BU --run_seed 0 --llm_temperature 0 --structured_output` |
| bio-HY | `bash scripts/part3_run.sh biology hybrid 103 HY --run_seed 0 --llm_temperature 0 --structured_output` |
| rob-BU, rob-HY | the same two for `robotics ... 101` |
| *only if needed:* bio-HY2, rob-HY2 (noise floor) | same as HY with `--run_seed 1` |

**Order.** Run the 4 seed-0 runs first. Add a seed-1 run for a subset only if its paired bottom-up − hybrid difference lands near the
noise level (|difference| within ~4 nDCG@10, the ThT seed-to-seed floor, or a 95% CI that only just excludes 0); otherwise the
difference is reported against the ThT noise floor and no extra run is made.

**GPU-hour estimate** (labelled estimate). Measured seconds per query: biology 93–101, robotics 102–104 in Part 3 (T=1, unconstrained
JSON, 50 queries). On ThT the round-2 protocol was faster than Part 3's (105–116 vs 138–142 s per query, ratio ≈ 0.76), so the range
below runs from Part-3 speed × 0.76 to Part-3 speed:

| | per run | runs | GPU-hours |
|---|---|---|---|
| biology (103 queries) | 2.0–2.9 h | 2 | 4.0–5.8 |
| robotics (101 queries) | 2.2–2.9 h | 2 | 4.3–5.8 |
| server start-ups, collection, report | | | ~0.3 |
| **total, 4 seed-0 runs** | | **4** | **≈ 9–12 GPU-h on one A4000** |
| optional seed-1 runs | 2.0–2.9 h each | 0–2 | +0–5.8 (≈ 13–18 GPU-h with both) |

No description cost, no new embeddings (Part 2 already has both trees' embedding walkers and oracle ceilings), every run < 8 h,
disk < 0.1 GB. The 50-query T=1 results this would replace: biology bottom-up 55.81 vs hybrid 59.39, robotics 35.53 vs 29.52, all paired
CIs including 0 (`results/part3/paired_tree_diff.json`).
