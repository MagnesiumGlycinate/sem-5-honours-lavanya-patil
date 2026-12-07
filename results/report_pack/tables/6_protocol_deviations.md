| item | paper | this pilot | source |
|---|---|---|---|
| search LLM | Gemini-3-Flash (§3.1) / Gemini-2.5-Flash (App. B.1.2); Table 2 open models incl. Qwen3.5-4B | Qwen/Qwen3.5-4B @ 851bf6e8, bf16, non-thinking, vLLM 0.19.0 on one RTX A4000 | RESULTS.md Provenance; versions/ |
| decoding | not stated | temperature 0 (repo sends none → vLLM default T=1 in Part 3 only) | versions/lattice_round2.patch |
| output format | JSON with response schema | structured outputs via vLLM `structured_outputs` (repo key `guided_json` is silently ignored by vLLM 0.19) | versions/lattice_round2.patch |
| search hyper-parameters | B=2, N=20, ℓ=10, α=0.5, τ=5 | same (repo defaults); iteration 20 reported | repo/src/run.py |
| beam ranking | calibrated latent scores along the path | raw local scores (code); calibrated beam only in run D | RESULTS.md mismatch 5 |
| calibration | least squares | weighted least squares with per-slate offsets, AdamW (PL term weight 0) | RESULTS.md mismatch 6 |
| seeds | not stated | run.py np.random.seed(42), then --run_seed s re-seeds numpy+torch; s=0 unless noted (A2, G-cen2, HY2: s=1) | versions/seeds.md |
| queries | all | ThT all 76; biology all 103; robotics all 101 (Part 3: first 50) | results/part3/summary.json |
| trees, biology/robotics | bottom-up vs top-down | released bottom-up vs hybrid (top-down not released) | RESULTS.md mismatch 1 |
| trees, ThT | top-down vs bottom-up | released top-down (A); bottom-up not released; all other trees built here | RESULTS.md mismatch 1 |
| description writer | Gemini-3.1-Flash-Lite / Qwen3-4B (§2.1) vs Gemini-2.5-Flash (§3.1, B.1.1) | Qwen3.5-4B, Figure 13 prompt verbatim, schema-enforced; 3 retries then 150-word fallback prompt | RESULTS.md Round 2 |
| description input | not stated | each child text cut to 300 tokens; max_tokens 6144; 24 concurrent requests | scripts/describe_tree.py |
| embedding model (built trees, walkers) | not stated for trees | Qwen3-Embedding-0.6B, fp16, last-token pooling, L2-normalised, docs ≤ 1024 tokens | scripts/embed.py |
| k-means | — | sklearn KMeans(n_init=4, random_state=0); exact-size variants via linear assignment / LP (rounds 4–5) | scripts/build_* |
| tree C depth | — | depth 4 (A is depth 5); C5 adds a level | RESULTS.md Round 2 |
| G-cen / G-desc sizes | — | subtree sizes matched in leaf-parents, not documents (doc depths 3/4/5 shift) | results/round4/build_round4_trees.json |
| H sizes | — | A's document count matched at every node (asserted); doc depths identical to A | results/round5/build_round5_trees.json |
| R placement | — | uniform random permutation of A's leaf-parents into A's slots, np.random.default_rng(0) | results/round5/build_round5_trees.json |
| recall denominator | all gold | mapped gold only (code); 0 unmapped ids in every subset × tree, so no effect | RESULTS.md mismatch 9 |
| token counts | not reported | from vLLM /metrics deltas per run (run.py records none) | scripts/part3_run.sh |
| vLLM server flags | — | --max-num-seqs 64 --max-num-batched-tokens 4096 --seed 0 (OOM at start-up otherwise); cap concurrency only | RESULTS.md Deviations |
| statistics | — | paired bootstrap over queries, 10,000 resamples, seed 0, 95% percentile CI | scripts/common.py paired_diff |
| harness check | — | sim_walker equivalence to run.py argued from code; 2-query joint run not done; seeds per query 42+qi | RESULTS.md mismatch 12 |
