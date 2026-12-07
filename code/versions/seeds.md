# Seeds and sources of randomness

| where | seed / setting | file |
|---|---|---|
| placebo trees (leaf permutation) | `np.random.default_rng(0)` (`PLACEBO_SEED=0`) | scripts/common.py, scripts/part1_diagnostics.py |
| sim_walker (oracle, embedding walkers) | `np.random.seed(42+qi)`, `torch.manual_seed(42+qi)` per query qi | scripts/sim_walker.py |
| run.py (Part 3) | `np.random.seed(42)` once at import (repo code, unchanged) | repo/src/run.py:30 |
| vLLM server | `--seed 0` | logs/vllm_server.log |
| LLM sampling (Part 3) | run.py sends no temperature (its `'temperature': 0.8` line is commented out) and the Qwen3.5-4B snapshot has no generation_config.json, so vLLM's defaults apply (temperature 1.0, top_p 1.0). Requests are sampled, not greedy: re-running gives different LLM outputs. | repo/src/run.py:75 |
| embeddings | deterministic (fp16 inference, no sampling) | scripts/embed.py |
| BM25 | deterministic (Lucene) | scripts/bm25_pyserini.py |
| run.py round 2/3 (`--run_seed`) | numpy + torch re-seeded after import: A, B, C, D, E, F, C5 seed 0; A2 seed 1 | versions/lattice_round2.patch |
| run.py round 2/3 decoding | `--llm_temperature 0` (vLLM greedy), structured outputs | results/part3/*/command.txt |
| describe_tree.py (B, C, E, F, C5) | temperature 0; watermark ids `np.random.default_rng(0)` | scripts/describe_tree.py |
| build_kmeans_tree.py (C), build_round3_trees.py (E, F, C5) | `KMeans(n_init=4, random_state=0)` | results/round{2,3}/build_*.json |
| bootstrap CIs | `np.random.default_rng(0)`, 10,000 resamples | scripts/common.py `paired_diff` |
| run.py round 4 (`--run_seed`) | G-cen, G-desc, biology/robotics BU and HY seed 0; biology/robotics HY2 seed 1 (added by the NEXT.md rule, `scripts/seed1_rule.py`) | results/part3/*/command.txt |
| describe_tree.py (G-cen, G-desc; `--keep_height1`) | temperature 0; watermark ids `np.random.default_rng(0)` | results/round4/describe_*.json |
| build_round4_trees.py (G-cen, G-desc) | `KMeans(n_init=4, random_state=0)` init, then exact-size assignment (deterministic `linear_sum_assignment`) | results/round4/build_round4_trees.json |
| vLLM servers (round 4, ports 8000/8001) | `--seed 0` | logs/vllm_server_round4_*.log |
| build_round5_trees.py (H) | size-constrained k-means at every split: `KMeans(n_init=4, random_state=0)` init, exact-size assignment (`linear_sum_assignment`, or `linprog(method='highs-ds')` for n > 4000), ≤ 30 rounds | results/round5/build_round5_trees.json |
| build_round5_trees.py (R) | leaf-parent placement `np.random.default_rng(0).permutation`, slots filled in DFS order | results/round5/build_round5_trees.json |
| describe_tree.py (H all internal; R `--keep_height1`) | temperature 0; watermark ids `np.random.default_rng(0)` | results/round5/describe_{H,R}.json |
| run.py H, R | `--run_seed 0` | results/part3/theoremqa_theorems_{h,r}_n76_Qwen_Qwen3.5-4B_{H,R} |
| run.py G-cen2 | `--run_seed 1` (tree g-cen from round 4) | results/part3/theoremqa_theorems_g-cen_n76_Qwen_Qwen3.5-4B_Gcen2 |
| vLLM servers (round 5, ports 8000/8001) | `--seed 0` | logs/vllm_server_round5_*.log |
| report_pack / round5_report bootstrap | `common.paired_diff`, seed 0, 10,000 resamples | report_pack/, results/round5/ |
| build_round6_bio_trees.py (G-cen-bio, F-bio) | `KMeans(n_init=4, random_state=0)` init; G-cen-bio exact-size `linear_sum_assignment`, ≤ 50 rounds; F-bio greedy capacity-constrained assignment (≤ 32 children) | results/round6/build_round6_bio_trees.json |
| build_round6_bio_trees.py (R-bio) | leaf-parent placement `np.random.default_rng(0).permutation(2055)`, slots filled in DFS order | results/round6/build_round6_bio_trees.json |
| describe_tree.py (B-bio, G-cen-bio, R-bio, F-bio; `--keep_height1`) | temperature 0; watermark ids `np.random.default_rng(0)` | results/round6/describe_{HYB,HYG,HYR,HYF}.json |
| run.py round 6 (biology, 103 queries) | `--run_seed 0` | results/part3/biology_hy-*_n103_Qwen_Qwen3.5-4B_HY{G,B,R,F} |
| vLLM servers (round 6, ports 8000/8001) | `--seed 0` | logs/vllm_server_round6_*.log |
| robustness.py | bootstrap `common.paired_diff` seed 0 (10,000); 90% CI bootstrap `default_rng(0)`; sign-flip permutation `default_rng(0)`, 10,000 flips | results/robustness/ |
