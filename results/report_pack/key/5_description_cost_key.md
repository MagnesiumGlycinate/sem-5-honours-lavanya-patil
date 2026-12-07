| tree | nodes described | nodes | LLM calls | first try valid | fallback (short prompt) | failed | prompt tokens | generated tokens | GPU-hours (1 × A4000) | source |
|---|---|---|---|---|---|---|---|---|---|---|
| B | all internal | 2420 | 2458 | 2396 | 5 | 0 | 6127372 | 3514985 | 2.20 | results/round2/describe_B.json |
| E | all internal | 2420 | 2462 | 2394 | 5 | 0 | 6151013 | 3519081 | 2.24 | results/round3/describe_E.json |
| G-cen | upper only | 258 | 258 | 258 | 0 | 0 | 551459 | 381788 | 0.24 | results/round4/describe_Gcen.json |
| H | all internal | 2420 | 2457 | 2398 | 4 | 0 | 6156699 | 3518041 | 2.17 | results/round5/describe_H.json |
| C5 | all internal | 3213 | 3267 | 3184 | 9 | 0 | 6625445 | 3983537 | 2.33 | results/round3/describe_C5.json |
| C | all internal | 2475 | 2534 | 2437 | 8 | 0 | 6227103 | 3661662 | 2.23 | results/round2/describe_C.json |
| G-desc | upper only | 258 | 261 | 257 | 1 | 0 | 554912 | 399634 | 0.32 | results/round4/describe_Gdesc.json |
| R | upper only | 258 | 258 | 258 | 0 | 0 | 547089 | 361835 | 0.22 | results/round5/describe_R.json |
| B-bio | biology, upper only | 429 | 429 | 429 | 0 | 0 | 527326 | 431662 | 0.45 | results/round6/describe_HYB.json |
| G-cen-bio | biology, upper only | 429 | 430 | 428 | 0 | 0 | 529834 | 441470 | 0.42 | results/round6/describe_HYG.json |
| F-bio | biology, upper only | 1055 | 1059 | 1053 | 1 | 0 | 874684 | 719653 | 0.62 | results/round6/describe_HYF.json |
| R-bio | biology, upper only | 429 | 429 | 429 | 0 | 0 | 519430 | 407113 | 0.39 | results/round6/describe_HYR.json |

Rows kept: B, E, G-cen, H, C5, C, G-desc, R, B-bio, G-cen-bio, F-bio, R-bio (from report_pack/tables/5_description_cost). Figure 13 prompt, Qwen3.5-4B, T=0, child text cut to 300 tokens, max_tokens 6144, 24 concurrent requests. B excludes the crashed first attempt (70.6 min, logs/round2_attempt1.log). "upper only" = leaf-parent descriptions reused from B (ThT) or from the released hybrid tree (biology); the two biology trees on one GPU were described concurrently, so their GPU-hours include sharing the GPU.
