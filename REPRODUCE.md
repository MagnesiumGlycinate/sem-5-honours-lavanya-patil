# How to reproduce the LATTICE tree study

This guide explains how to set up the study again, rerun one round and rebuild the tables.

## What you need

- **GPU:** one NVIDIA RTX A4000 (16 GB) is enough for one run. Two GPUs let two rounds run at once.
- **LLM:** `Qwen/Qwen3.5-4B`, revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` (bf16, thinking turned off).
- **LLM server:** vLLM `0.19.0`. The exact server command is in `code/scripts/start_vllm.sh`.
- **Embedding model:** `Qwen/Qwen3-Embedding-0.6B`.
- **LATTICE code:** github.com/nilesh2797/llm-guided-hierarchical-search, commit `d02ee66d6b573d6c19a6a5b330fc0c33a0077ac7`.
- **Released trees:** Hugging Face dataset `quicktensor/lattice-bright-trees`, revision `65694bf4756e802a9402e55eff4bd83240a4ab11`.
- **Data:** BRIGHT (`xlangai/BRIGHT`), loaded automatically by LATTICE.
- **Exact package versions:** `code/versions/` (pip freezes for both environments).

Only open models are used. No API keys are needed.

## 1. Set up the folder

The scripts expect this layout (one project folder):

```
<project>/
  env.sh          <- copy of code/env.sh
  scripts/        <- copy of code/scripts/
  repo/           <- the LATTICE clone (step 2)
  results/  logs/ <- created by the scripts
```

The scripts contain the original server's paths (`/scratch2/lavanya.patil/...`). Replace them with your own paths. Search the
copied files for `/scratch2/lavanya.patil` and change each one. In particular, change `LT` in `env.sh` to your `<project>`
folder, and change the conda path in the `run_*.sh` files.

Create the two environments with `scripts/setup_env_lattice.sh` (LATTICE and analysis) and `scripts/setup_env_vllm.sh`
(vLLM server). `scripts/setup_model.sh` downloads Qwen3.5-4B at the pinned revision.

## 2. Get LATTICE and apply the patch

```
cd <project>
git clone https://github.com/nilesh2797/llm-guided-hierarchical-search.git repo
cd repo
git checkout d02ee66d6b573d6c19a6a5b330fc0c33a0077ac7
git apply ../patches/lattice_d02ee66_runner.diff     # path to patches/ in this repository
git diff --stat                                      # should list 4 changed files under src/
```

The patch only adds switches that are off by default:
- `--llm_temperature`: the study uses 0;
- `--structured_output`: forces valid JSON answers;
- `--run_seed`: the random seed for one run;
- `--calibrated_beam`: used only in run D.

Then download the released trees into `repo/trees/BRIGHT/`:

```
cd <project>
hf download quicktensor/lattice-bright-trees --repo-type dataset \
  --revision 65694bf4756e802a9402e55eff4bd83240a4ab11 \
  --include "biology/*" --include "robotics/*" --include "theoremqa_theorems/*" \
  --local-dir repo/trees/BRIGHT
```

## 3. Rerun one round (example: round 5)

Every round has one launcher in `scripts/`. Each launcher:
1. starts its own vLLM server;
2. builds or describes its trees;
3. runs the LLM walker;
4. runs the oracle and embedding walkers;
5. stops the server;
6. writes its report.

Round 5 needs two trees to be built first, on CPU:

```
cd <project>/scripts
source ../env.sh && conda activate lattice
python build_round5_trees.py          # builds trees H and R (seeded, about 10 minutes on CPU)
```

Then start the two halves in the background, one per GPU:

```
cd <project>
setsid nohup bash scripts/run_round5_gpu.sh 1 H > logs/round5_H.log 2>&1 < /dev/null &
setsid nohup bash scripts/run_round5_gpu.sh 2 R > logs/round5_R.log 2>&1 < /dev/null &
```

Each half takes a few hours. Progress is written to `logs/round5_H.log` and `logs/round5_R.log`. A run's results land in
`results/part3/<run>/`, and LATTICE's per-query files in `repo/results/BRIGHT/<subset>/`.

The other rounds work the same way:

| round | build step | launcher |
|---|---|---|
| 2 | `build_kmeans_tree.py` | `run_round2.sh` |
| 3 | `build_round3_trees.py` | `run_round3.sh` |
| 4 | `build_round4_trees.py` | `run_round4_gpuA.sh` and `run_round4_gpuB.sh` |
| 6 | `build_round6_bio_trees.py` | `run_round6_gpu.sh 1 1` and `run_round6_gpu.sh 2 2` |

Parts 1 and 2 (no LLM) are `run_part1.sh`, `run_embed.sh` and `run_walkers.sh`.

## 4. Regenerate the tables

All of these run on CPU, from `<project>/scripts`, in about a minute:

```
python part3_collect.py          # collects all LLM runs into results/part3/summary.json
python round5_report.py          # the round's own tables (round2_report.py ... round6_report.py)
python build_report_pack.py      # report_pack/: all tables, figures and claims.md (also reruns robustness.py for the labels)
python fill_results.py           # RESULTS.md
```

For the paper's figures and tables, run `python code/paper/make_paper_assets.py` from the project folder.

To compare your numbers with ours:
- each run's per-query results are in `results/runs/<run>/per_query_metrics.csv`;
- every finding is listed in `results/report_pack/claims.md`.
