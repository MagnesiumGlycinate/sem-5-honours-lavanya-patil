# What makes a good tree for LLM-guided hierarchical search? (LATTICE on BRIGHT)

Code and results of a controlled study of LATTICE's semantic trees (Gupta et al., "LLM-Guided Hierarchical Retrieval",
arXiv:2510.13217) on the BRIGHT benchmark, using an open model (Qwen3.5-4B) on one 16 GB GPU.

- **Paper:** [`LATTICE_tree_study_IEEE.pdf`](LATTICE_tree_study_IEEE.pdf) (IEEE conference format) and the project page
  [`index.html`](index.html).
- **Full study report:** [`results/STUDY_REPORT.md`](results/STUDY_REPORT.md); every table and command:
  [`results/RESULTS.md`](results/RESULTS.md).
- **Every finding with its evidence label** (established / no difference, bounded / suggestive), number, CI, n, run IDs and
  source file: [`results/report_pack/claims.md`](results/report_pack/claims.md) (184 findings).

## Layout

| folder | contents |
|---|---|
| `code/scripts/` | all study code: tree builders (`build_kmeans_tree.py` = C; `build_round3_trees.py` = E, F, C5; `build_round4_trees.py` = G-cen, G-desc; `build_round5_trees.py` = H, R; `build_round6_bio_trees.py` = B-bio, G-cen-bio, R-bio, F-bio), description writing (`describe_tree.py`, Figure 13 prompt), oracle and embedding walkers (`sim_walker.py`, `embed.py`, `baselines.py`, `bm25_pyserini.py`), diagnostics (`part1_diagnostics.py`, `wrong_turn.py`, `placement_similarity.py`), run launchers (`part3_run.sh`, `run_round*.sh`, `start_vllm.sh`), statistics and labels (`robustness.py`, `common.py`), reports and tables (`round*_report.py`, `build_report_pack.py`, `build_key.py`, `fill_results.py`) |
| `code/paper/` | LaTeX source of the paper and `make_paper_assets.py`, which generates its figures and tables from `results/` |
| `code/versions/` | pinned versions (pip freezes, LATTICE commit, tree revision and hashes, model revision) and every seed (`seeds.md`) |
| `patches/` | the only changes made to LATTICE's runner, as a diff against commit `d02ee66` (see `patches/README.md`) |
| `results/` | `runs/<run>/`: command, wall time, token counts and **per-query metrics for every iteration** (`per_query_metrics.csv`) of every LLM-walker run; `part1/`, `part2/`: tree diagnostics, oracle and embedding-walker per-query results, baselines; `round2/`–`round6/`: tree-build statistics, description-build logs, wrong-turn analyses, round tables; `robustness/`: evidence grading (`evidence.json`); `report_pack/`: summary tables (Markdown + CSV), figures and `claims.md`; `figs/`; the reports (`STUDY_REPORT.md`, `RESULTS.md`, `SUMMARY*.md`, `PLAN.md`, `NEXT.md`) |
| `trees/` | structure-only exports of the 13 trees built in this study (see below) |

## Reproducing

1. Clone LATTICE at commit `d02ee66d6b573d6c19a6a5b330fc0c33a0077ac7` (github.com/nilesh2797/llm-guided-hierarchical-search) and apply
   `patches/lattice_d02ee66_runner.diff` (`git apply`).
2. Download the released trees from Hugging Face `quicktensor/lattice-bright-trees` at revision
   `65694bf4756e802a9402e55eff4bd83240a4ab11` (biology, robotics, theoremqa_theorems); BRIGHT is loaded from `xlangai/BRIGHT`.
3. Environments and model: see `code/scripts/setup_*.sh` and `code/versions/` (Qwen3.5-4B revision `851bf6e8` on vLLM 0.19.0;
   Qwen3-Embedding-0.6B for embeddings). Paths in the scripts point to the original server (`LT` in `code/scripts/common.py`
   and `code/env.sh`); change them to your checkout.
4. Run the round launchers in order (`run_part1.sh`, `run_embed.sh`, `run_walkers.sh`, `run_part3_main.sh`, `run_round2.sh`,
   `run_round3.sh`, `run_round4_gpu{A,B}.sh`, `run_round5_gpu.sh`, `run_round6_gpu.sh`), then `build_report_pack.py`.

## Trees

The tree pickles are not included: every leaf of a LATTICE tree stores the full BRIGHT document text (and the biology trees
also carry the released hybrid tree's descriptions), so publishing them would redistribute BRIGHT and released LATTICE data.
Instead `trees/<subset>/<tree>.json.gz` holds each built tree's **structure**: the nesting of nodes, each leaf's LATTICE leaf
id (`utils.get_node_id` maps it to the BRIGHT document id), and the node descriptions written in this study by Qwen3.5-4B
(`null` for the root and for leaf-parent descriptions copied from the released hybrid tree).

To rebuild the pickles exactly: with the released trees and BRIGHT in place, run the builder for the tree
(`build_kmeans_tree.py`, `build_round3_trees.py`, `build_round4_trees.py`, `build_round5_trees.py`, `build_round6_bio_trees.py`;
all seeded, `KMeans(random_state=0)`, random placements `numpy.random.default_rng(0)`), which writes `tree-<version>-nodesc.pkl`,
then write the descriptions with `describe_tree.py --prompt fig13` (`--keep_height1` for the trees whose leaf-parent descriptions
are kept). Tree B is the released `top-down` tree re-described with `describe_tree.py`. The exact invocations are in
`run_round2.sh` … `run_round6_gpu.sh`.

## Not included

The LATTICE code itself (apply the patch to its commit), the released trees, BRIGHT data (queries, documents; per-query
results are given by query index), document embeddings, model weights, Hugging Face caches, vLLM server logs and
run.py's raw logs (which contain BRIGHT text).

## How this work was done

Experiments, analysis code, figures and the report drafts were produced with Claude Code (Anthropic) under the author's
direction; the research question, the design of every round and all constraints were the author's. See Appendix D of
`results/STUDY_REPORT.md`.
