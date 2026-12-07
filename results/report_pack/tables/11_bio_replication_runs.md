| run | tree | run seed | nDCG@10 | Recall@100 | nDCG@10 − HY [95% CI] | nDCG@10 − B-bio [95% CI] | Recall@100 − B-bio [95% CI] | label (nDCG@10, vs B-bio) | label (Recall@100, vs B-bio) | parse failure % | prompt tokens | generated tokens | wall min | run dir |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HY | hybrid | 0 | 59.76 | 76.53 | — | +3.50 [-0.94, +8.10] | +0.90 [-5.05, +7.18] | no difference, bounded (loss > 7.3 ruled out) | no difference, bounded (loss > 6.1 ruled out) | 0.57 | 13987845 | 2441424 | 152 | results/part3/biology_hybrid_n103_Qwen_Qwen3.5-4B_HY |
| HY seed 1 | hybrid | 1 | 56.97 | 74.69 | -2.78 [-6.62, +0.79] | +0.72 [-4.01, +5.61] | -0.95 [-6.75, +5.03] | — | — | 0.82 | 13951642 | 2436891 | 149 | results/part3/biology_hybrid_n103_Qwen_Qwen3.5-4B_HY2 |
| B-bio | hy-b | 0 | 56.25 | 75.64 | -3.50 [-8.10, +0.94] | — | — | — | — | 1.20 | 15218775 | 2518654 | 165 | results/part3/biology_hy-b_n103_Qwen_Qwen3.5-4B_HYB |
| G-cen-bio | hy-gcen | 0 | 48.62 | 62.88 | -11.14 [-18.62, -3.82]* | -7.64 [-14.45, -0.95]* | -12.75 [-20.99, -4.58]* | suggestive | established | 1.12 | 15808434 | 2638592 | 164 | results/part3/biology_hy-gcen_n103_Qwen_Qwen3.5-4B_HYG |
| R-bio | hy-r | 0 | 28.41 | 33.38 | -31.35 [-39.58, -23.00]* | -27.84 [-36.30, -19.34]* | -42.25 [-51.33, -32.93]* | established | established | 1.40 | 12886934 | 2522038 | 141 | results/part3/biology_hy-r_n103_Qwen_Qwen3.5-4B_HYR |
| F-bio | hy-f | 0 | 50.31 | 64.71 | -9.44 [-15.88, -3.23]* | -5.94 [-11.60, -0.27]* | -10.93 [-18.28, -3.74]* | suggestive | established | 0.60 | 11252061 | 2120235 | 129 | results/part3/biology_hy-f_n103_Qwen_Qwen3.5-4B_HYF |

Round 6, biology, all 103 queries, round-2 protocol. All round-6 trees keep HY's 2,055 leaf-parent groups and their released descriptions; upper nodes described by Qwen3.5-4B (Figure 13). B-bio = HY placement; G-cen-bio = k-means on centroids; R-bio = random; F-bio = regular shape (results/round6/build_round6_bio_trees.json).
