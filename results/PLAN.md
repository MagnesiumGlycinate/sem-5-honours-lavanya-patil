# PLAN — What makes a good tree for LLM-guided hierarchical search? (LATTICE on BRIGHT)

## Context
LATTICE (arXiv 2510.13217 v2) uses an LLM to walk a semantic tree with best-first search (B=2 expansions per iteration, N=20 iterations). In its Table 4, the bottom-up tree loses to the top-down one (Bio 67.6 vs 69.4; TheoremQA-T 33.5 vs 46.0), but the paper doesn't explain why. This pilot measures how much the **tree itself** limits search: mostly with no LLM (Parts 1–2), then with an open LLM on one GPU (Part 3). Part 4 (our own k-means tree) waits for your OK.

After you approve this plan, the first action is to create `/scratch2/lavanya.patil/lattice_trees/`, symlink it as `~/lattice_trees`, and save this plan there as `PLAN.md`.

## Facts checked in plan mode (all commands were read-only)
- **GPUs:** 3 × RTX A4000, 16376 MiB each.
  - GPU 0: 16088 MiB free, 0% util.
  - GPU 1: 16091 MiB free, 0% util.
  - GPU 2: 4841 MiB free, 99% util. It's another user's job (pid 2536337); I won't touch it.
  - I use GPUs 0 and 1 only: Part 2 on one, Part 3 on one. I re-check `nvidia-smi` before each GPU job and take whichever is still free.
- **RAM / disk:**
  - 124 GiB RAM with 66 GiB available. Swap is full (19/19 GiB), so I keep RAM use modest.
  - /scratch2 has 706 GB free.
  - 32 CPU cores.
- **Network:**
  - Hugging Face: about 2.0 MB/s.
  - PyPI: about 0.66 MB/s.
  - GitHub: about 0.27 MB/s.
- **Code:** github.com/nilesh2797/llm-guided-hierarchical-search, HEAD = `d02ee66d6b573d6c19a6a5b330fc0c33a0077ac7`.
- **Trees:** HF `quicktensor/lattice-bright-trees`, main = `65694bf4756e802a9402e55eff4bd83240a4ab11` (2026-05-02).
- **Existing envs:**
  - `pyserini` env: pyserini 2.3.0 with Java 21 in `envs/pyserini/lib/jvm`. It needs `JAVA_HOME`/`JVM_PATH` set; I verified this works.
  - Prebuilt indexes `bright-{biology,robotics,theoremqa-theorems}` exist, with 57,359 / 61,961 / 23,839 docs.
  - Existing `vllm-serve` env: vLLM 0.8.5 / torch 2.6. It belongs to graphrag_repro and stays untouched.
  - `Qwen/Qwen3-Embedding-0.6B` is already cached in `/scratch2/lavanya.patil/hf_cache/hub`.
  - Nothing is listening on 127.0.0.1:8099, so I'll run the embedder myself.

## Your decisions (from the questions)
1. **Trees:** use what's released.
   - biology and robotics: `bottom-up` vs `hybrid`. Hybrid stands in for the paper's top-down tree and is labelled "hybrid" everywhere.
   - theoremqa_theorems: `top-down` vs `top-down-after-dynamic-updates`.
   - Placebo trees are built from hybrid (biology, robotics) and top-down (theoremqa).
   - The theoremqa bottom-up gap can't be measured until Part 4.
2. **vLLM env:** a new env, `vllm-lattice`, with a current vLLM, pinned and recorded. `vllm-serve` stays untouched.
3. **LLM:** `Qwen/Qwen3.5-4B` in bf16 on one GPU, non-thinking. The paper's Table 2 reports 4B at Bio 53.3 / Robotics 31.8.

## Mismatches between paper and code (will report in RESULTS.md, not force)
1. **Released trees** differ from the paper's naming; see decision 1.
2. **Beam ranking ignores calibration.** The beam is chosen by `path_relevance`, which is built from **raw** local scores (`tree_objects.py` `instantiate_children` → `chain_path_rel_fn`).
   - Calibrated scores are only used to rank leaves, as `(1-α)·parent.path_rel + α·calibrated`, and to sample the calibration slate.
   - `chain_path_rel_fn` also zeroes the path when a score is ≤ 0.09. The paper describes neither of these.
3. **Calibration model:** the paper says "least squares", but `calib_utils.py` contains a Plackett-Luce + MSE model (`PLLinearPriorModel`). I'll confirm which one `CalibModel` actually uses once the repo is cloned.
4. **Table 4 model:** the top-down numbers (69.4, 46.0) equal the Gemini-3-Flash row of Table 1. So Part 3 (Qwen3.5-4B) should be compared with Table 2's Qwen3.5-4B row, not Table 4.
5. **vLLM backend:**
   - `run.py` drops `response_schema`, so JSON output is unconstrained.
   - It records no token usage, so I'll take tokens from vLLM's `/metrics` counters.
   - `run.py` hardcodes ports 8000–8003, but `VllmAPI` reads `VLLM_BASE_URL` first, so one server works with no patch.
6. **Recall denominator:** `run.py` scores recall against **mapped** gold paths only, so unmapped gold ids silently drop out of recall. Part 1 counts them.
7. **No summary prompt:** `prompts.py` has none. For Part 4 I'll write a short one and show it to you first.
8. **Bind address:** `start_vllm_cluster.sh` binds `0.0.0.0` on GPUs 0, 1, 3 and 4. I won't use it; I bind to 127.0.0.1.
9. **Paper vs code — inconsistencies inside the paper:**
   - Search LLM: Gemini-3-Flash (§3.1) vs Gemini-2.5-Flash (App. B.1.2).
   - Summarizer: Gemini-3.1-Flash-Lite / Qwen3-4B (§2.1) vs Gemini-2.5-Flash (§3.1, B.1.1).

## Layout (everything on /scratch2)
```
/scratch2/lavanya.patil/lattice_trees/        (~/lattice_trees → here)
  PLAN.md  RESULTS.md  NEXT.md  env.sh
  repo/                     git clone @ d02ee66 (record commit)
  repo/trees/BRIGHT/<subset>/tree-{bottom-up,hybrid,top-down,top-down-after-dynamic-updates,placebo}.pkl
  repo/results/BRIGHT/...   run.py outputs (Part 3)
  scripts/                  our code (kept out of repo/ and out of download dirs)
  data/emb/<subset>/        embeddings (.npy) + node-id index
  results/part{1,2,3}/      JSON/CSV per run, each with the command that made it
  logs/                     nohup logs for every long job
  figs/                     200-dpi PNGs
  versions/                 pip freeze × 2 envs, java -version, nvidia-smi, git/HF SHAs, seeds
```
`env.sh` keeps every cache on /scratch2:
- `HF_HUB_CACHE=/scratch2/lavanya.patil/hf_cache/hub` (reuses the cached embedder)
- `HF_DATASETS_CACHE`
- `PYSERINI_CACHE` (not `~/.cache/pyserini` on /home2)
- `VLLM_CACHE_ROOT`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `XDG_CACHE_HOME`, `MPLCONFIGDIR`, `PIP_CACHE_DIR`
- `WANDB_MODE=disabled`, `WANDB_DIR`

Disk budget is about 30 GB, including the conda envs: vllm-lattice ≈ 10, lattice ≈ 6, Qwen3.5-4B 9.3, trees ≈ 0.2, embeddings ≈ 1. I check `du` after each part and stop before 40 GB.

## Step 0: setup (background, in parallel with Part 1)
1. `git clone` the repo and check out d02ee66. Record `git rev-parse HEAD`.
2. Download the trees with `hf download quicktensor/lattice-bright-trees --repo-type dataset --revision 65694bf… --include "{biology,robotics,theoremqa_theorems}/*" --local-dir repo/trees/BRIGHT`. That's about 0.2 GB.
   - **Pickle safety:** before the first `pkl.load`, scan each file with `pickletools.genops` and only allow globals from builtins, numpy and collections. Report anything else and stop.
3. **`lattice` env** (python 3.11): `pip install -r repo/src/requirements.txt openai`. The pinned torch 2.6 is probably already in the pip cache. For our scripts I also add `transformers==4.51.3`, because Qwen3-Embedding needs ≥4.51. matplotlib is already in the requirements.
4. **`vllm-lattice` env** (python 3.12): `pip install vllm==<latest release at install time>`.
   - It runs under nohup with its log in `logs/`. It's about 2 h at PyPI speed.
   - In parallel, `hf download Qwen/Qwen3.5-4B`: about 9.3 GB, roughly 80 min.
5. **Versions:** `pip freeze` for both envs goes to `versions/`. Seeds go to `versions/seeds.md`.

## Shared harness: drive LATTICE's own search code with a fake scorer
I don't re-implement the search. `scripts/sim_walker.py` imports `repo/src` and repeats `run.py`'s loop exactly:
- **Loading:** `SemanticNode().load_dict` → `compute_node_registry` → `get_all_leaf_nodes_with_path` → `doc_id_to_path` via `get_node_id`.
- **Per query:** build `InferSample(..., gold_paths, excluded_ids_set)` with `hp` from `HyperParams.from_args`, using the defaults: B=2, ℓ=10, α=0.5, τ=5.
- **Each iteration:**
  1. `get_step_prompts()` gives the slates; each slate is a list of `registry_idx`.
  2. The scorer returns `{"reasoning":"", "ranking":[…], "relevance_scores":[[i, s], …]}` with `s` in 0–100.
  3. `sample.update(slates, jsons)`.
  4. `compute_eval_metrics(k=10)` records nDCG@10, Recall@100 and Recall@all.

So slate sizes, calibration leaves, calibration fitting, frontier and leaf entry come from LATTICE's own code and match it exactly.
- **Seeds:** `np.random.seed(42)`, as in run.py, plus `torch.manual_seed(42)`, both reset per (tree, subset, scorer).
- **Speed:** queries run in parallel with a `multiprocessing` pool.

## Part 1: tree diagnostics (CPU, no LLM) → `scripts/part1_diagnostics.py`
**Trees:** for each subset, the 2 released trees plus a **placebo**.
- **Placebo:** a deep copy of hybrid (biology, robotics) or top-down (theoremqa). Its leaf objects (id, desc, embs) are permuted across leaf slots with `np.random.default_rng(0)`. Internal nodes are unchanged.
- **Check:** assert that the shape signature is identical to the source tree.
- **Saved** as `tree-placebo.pkl`.

**Data and gold mapping:**
- Load `xlangai/BRIGHT` documents and examples exactly as `run.py` does.
- **Gold mapping:** report the number of gold ids that fail to map, per subset × tree.
- **Leaf checks:** duplicate doc ids among leaves (`doc_id_to_path` keeps the last one), leaves with no doc, and docs with no leaf.
- **Leaf text:** whether `leaf.desc` equals the doc content.
- **Embeddings:** whether nodes carry `embs`, plus their dimension and norms. If there are any metadata hints about the model, I note them. I won't guess a model the data doesn't name.

**Metrics:**
1. **Shape:** depth; branching factor distribution per level; leaf-depth histogram; subtree size (leaves) per level; count of internal nodes with mixed leaf and internal children.
2. **Gold dispersion,** per query: the number of distinct depth-1 and depth-2 subtrees that contain gold, and the depth of the gold LCA.
   - I also compute the **minimum expansions** needed to reach all gold: the number of internal nodes on the union of root→gold paths. That gives a lower bound on iterations of ⌈that/2⌉.
3. **Oracle ceiling:** `sim_walker` with a scorer that gives 100 if the slate node's subtree contains a non-excluded gold leaf, else 0.
   - Run to N=40 and report Recall@all, the share of gold in the prediction set, at N = 5, 10, 20 and 40. Shown both as mean over queries and as share of gold docs.
   - Ties between gold subtrees are broken by LATTICE's own sort order, and I'll say so.

**Output:** `results/part1/*.json`, plus `figs/gold_dispersion.png` and `figs/oracle_vs_N.png`.

## Part 2: embedding walker (1 GPU) → `scripts/embed.py`, `scripts/baselines.py`, `sim_walker.py`
- **Embedder:** `Qwen/Qwen3-Embedding-0.6B`, fp16, last-token pooling, L2-normalised. It runs on one free GPU, or CPU if none is free.
  - Documents: max 1024 tokens; I record any truncation.
  - Query prompt: `Instruct: Given a <domain> post, retrieve relevant passages that help answer the post\nQuery: `, recorded verbatim.
  - I time 1k docs first and stop if the estimate goes over 8 h. I expect well under 1 h for ~143k docs.
- **What gets embedded:**
  - BRIGHT doc contents, used for flat dense and as leaf vectors.
  - `leaf.desc` too, if it differs from the content.
  - The `desc` of every internal node, for each real tree.
- **Node vectors:**
  - (a) **desc:** embedding of the internal node's `desc`; real trees only.
  - (b) **centroid:** normalised mean of the leaf vectors under the node; all trees including placebo.
- **Walker scorer:** `s = 100·clip(cos(q, v), 0, 1)` for every slate item, run through the same `sim_walker` with N=20 and default hparams.
- **Baselines** on the same queries:
  - **Flat dense:** exact cosine over all docs with the same embedder.
  - **BM25:** Pyserini `LuceneSearcher.from_prebuilt_index('bright-<subset>')`, k=1000, using the query text from `xlangai/BRIGHT`.
  - For both, I drop `excluded_ids` before scoring.
- **Metrics:** `utils.compute_ndcg` / `compute_recall`, imported from the repo.
  - Baselines are scored on doc ids.
  - Walkers are scored on paths, exactly like LATTICE.
- **Reporting:** results for all queries, and also for the first 50 queries (the Part 3 subset), so they line up with the LLM runs.
- **Output:** `results/part2/*.json` and `figs/ndcg_bars.png`. I'll make the figures with the dataviz skill's guidance.

## Part 3: LATTICE with Qwen3.5-4B (1 GPU, best effort)
**Server:**
```
CUDA_VISIBLE_DEVICES=<free GPU> nohup vllm serve Qwen/Qwen3.5-4B --host 127.0.0.1 --port 8000 \
  --gpu-memory-utilization 0.85 --max-model-len 32768 \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --limit-mm-per-prompt '{"image":0,"video":0}' > logs/vllm_server.log 2>&1 &
```
- Before starting, I check that port 8000 is free.
- I record the PID and stop only that PID at the end.
- I raise `--max-model-len` only if the log shows truncated prompts.

**Runs** (from `repo/src`):
```
WANDB_MODE=disabled VLLM_BASE_URL=http://localhost:8000/v1 python run.py \
  --subset <s> --tree_version <t> --num_iters 20 \
  --llm_api_backend vllm --llm Qwen/Qwen3.5-4B --num_eval_samples <n>
```
1. **Smoke test:** biology, hybrid, `--num_eval_samples 5`.
   - **Parse failures** = (`Error:` batch results + `Error parsing relevance scores` log lines) / total LLM calls, counted from the run log.
   - If more than 10% fail, the next model to try is Qwen3.5-2B or Qwen3-VL-8B-Instruct (README's example; ~17.5 GB bf16, so it would need its FP8 build). I'll pick whichever fits and say why.
   - **Timing:** the smoke test's wall time per query gives the estimate. If one 50-query run is estimated over 8 h, I stop and tell you.
2. **Main runs:** 6 runs at `--num_eval_samples 50`: {biology, robotics} × {bottom-up, hybrid} and theoremqa × {top-down, top-down-after-dynamic-updates}. Each run goes under nohup, one at a time, with its own log in `logs/`.
3. **Full query set:** only if the measured rate keeps each run under 8 h. Otherwise I skip it and say so.
4. **Report:** nDCG@10 and Recall@100 at iteration 20, read from run.py's `all_eval_metrics-*.pkl`.
   - **Tokens:** prompt and generation token deltas from vLLM `/metrics`, per run.
   - **Time:** wall time per run.
   - **Comparison:** shown next to the paper's Table 2 (Qwen3.5-4B Bio 53.3 / Robotics 31.8) and Table 4 (Gemini-3-Flash).
5. **When done:** stop the vLLM server I started.

**After Part 3:** write RESULTS.md (tables, plus the exact command and its output path for every number), NEXT.md (plan only), and print the 10-line summary. ⛔ **Stop.**

## Part 4 (only after your OK) ⛔
theoremqa_theorems, built in this order:
1. **Grouping:** hierarchical k-means on the Part 2 leaf embeddings, with branching per level matched to the top-down tree's measured branching.
2. **Descriptions:** written bottom-up by Qwen3.5-4B, using a short summary prompt I'll show you first (the repo has none).
3. **Format and evaluation:** saved in the same pickle format; Parts 1–3 rerun on it.
4. **Cost:** build cost in GPU-hours and tokens, next to the paper's ~6 h per 100K docs.

## NEXT.md (written, not run)
Each builder gets an estimated build cost:
- **RAPTOR GMM:** fixed UMAP seed, `reg_covar=1e-2`.
- **Hybrid:** k-means at the bottom, LLM clustering for the top 2 levels.
- **GraphRAG-style Leiden** communities.
- **HNSW layer hierarchy.**

## Rules I'll follow
- Check `nvidia-smi` and `free -h` before each heavy job, and never touch processes I didn't start.
- No paid APIs and no `genai` backend.
- Every number comes from a logged command.
- Every seed is recorded.
- Long jobs run under nohup, and I'll give you each log path.

## Verification
- **Shapes:** the placebo shape signature equals the source tree's (assert).
- **Oracle:** with N large enough to reach the minimum-expansion bound, the oracle reaches 100% of the mapped gold. This checks the harness.
- **Harness vs `run.py`:** the harness's iteration loop is diffed line by line against `run.py`'s `retrieval_loop_step`. A 2-query run with a constant scorer gives the same slates both ways.
- **Metrics:** sanity check `compute_ndcg` on toy input. Gold counts per subset are printed alongside the counts of mapped gold.
- **BM25:** if Pyserini ships reference BM25 scores for BRIGHT, I compare against them. If not, I report ours without comparison.
- **vLLM:** a `curl /v1/models` and one chat call before the smoke test. Token counters are read before and after each run.
