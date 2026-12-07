| tree | − B at iteration 5 | − B at iteration 10 | − B at iteration 20 | gap change 10 → 20 (positive = closes) | label | run dir |
|---|---|---|---|---|---|---|
| A | -0.36 [-5.95, +5.38] | -4.99 [-9.59, -0.77]* | -1.71 [-6.62, +2.91] | +3.27 [+0.17, +6.61]* | suggestive (post hoc) | results/part3/theoremqa_theorems_top-down_n76_Qwen_Qwen3.5-4B_A |
| A2 | +2.47 [-3.54, +8.60] | -2.55 [-6.71, +1.44] | -0.79 [-4.73, +3.05] | +1.76 [-0.97, +4.50] | suggestive (post hoc) | results/part3/theoremqa_theorems_top-down_n76_Qwen_Qwen3.5-4B_A2 |
| D | +1.34 [-4.49, +7.39] | -3.56 [-8.49, +0.69] | -2.65 [-6.81, +1.19] | +0.91 [-3.18, +4.68] | suggestive (post hoc) | results/part3/theoremqa_theorems_top-down_n76_Qwen_Qwen3.5-4B_D |
| E | -5.80 [-12.71, +0.78] | -6.02 [-11.07, -1.44]* | +0.19 [-3.85, +3.93] | +6.21 [+1.92, +11.11]* | suggestive (post hoc) | results/part3/theoremqa_theorems_td-kmleaves_n76_Qwen_Qwen3.5-4B_E |
| G-cen | -5.00 [-10.67, +0.39] | -5.22 [-9.56, -0.99]* | +0.58 [-4.37, +5.68] | +5.80 [+1.64, +10.50]* | suggestive (post hoc) | results/part3/theoremqa_theorems_g-cen_n76_Qwen_Qwen3.5-4B_Gcen |
| H | -11.00 [-21.24, -1.10]* | -11.24 [-19.17, -3.50]* | -3.50 [-11.18, +3.71] | +7.73 [+3.59, +12.20]* | suggestive (post hoc) | results/part3/theoremqa_theorems_h_n76_Qwen_Qwen3.5-4B_H |
| F | -13.07 [-21.07, -5.26]* | -7.36 [-13.87, -1.36]* | -5.20 [-10.68, -0.40]* | +2.16 [-2.45, +7.35] | suggestive (post hoc) | results/part3/theoremqa_theorems_kmupper-tdleaves_n76_Qwen_Qwen3.5-4B_F |
| C5 | -21.46 [-31.21, -12.38]* | -17.87 [-25.98, -10.42]* | -11.50 [-18.60, -4.95]* | +6.37 [+0.46, +12.91]* | suggestive (post hoc) | results/part3/theoremqa_theorems_kmeans-d5_n76_Qwen_Qwen3.5-4B_C5 |
| C | -21.41 [-31.65, -11.77]* | -19.84 [-28.28, -11.70]* | -12.85 [-21.14, -4.88]* | +6.99 [+2.30, +12.29]* | suggestive (post hoc) | results/part3/theoremqa_theorems_kmeans_n76_Qwen_Qwen3.5-4B_C |
| G-desc | -20.81 [-31.29, -11.10]* | -15.84 [-25.23, -7.06]* | -11.60 [-20.09, -3.88]* | +4.24 [-0.24, +8.98] | suggestive (post hoc) | results/part3/theoremqa_theorems_g-desc_n76_Qwen_Qwen3.5-4B_Gdesc |
| R | -32.74 [-42.31, -23.60]* | -27.36 [-35.73, -19.49]* | -13.78 [-22.48, -5.30]* | +13.59 [+7.41, +20.33]* | suggestive (post hoc) | results/part3/theoremqa_theorems_r_n76_Qwen_Qwen3.5-4B_R |

nDCG@10, paired bootstrap over the 76 queries (seed 0, 10,000 resamples); `*` = 95% CI excludes 0. Gap change = per-query (tree − B at 20) − (tree − B at 10). Chosen after looking at the curves, so every row is labelled suggestive (results/robustness/by_iteration_vs_B.json).
