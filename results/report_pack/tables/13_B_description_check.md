### B-description check (post hoc, suggestive): released-description trees minus B at each iteration, LLM walker vs embedding walker

| iteration | A − B (LLM) | A2 − B (LLM, seed 1) | D − B (LLM, calibrated beam) | A − B (embedding walker, desc vectors) |
|---|---|---|---|---|
| 3 | +1.14 [+0.12, +2.57]* | -0.05 [-1.56, +1.54] | -0.68 [-4.09, +1.81] | -0.80 [-2.39, +0.00] |
| 5 | -0.36 [-5.95, +5.38] | +2.47 [-3.54, +8.60] | +1.34 [-4.49, +7.39] | +0.00 [+0.00, +0.00] |
| 8 | -3.76 [-8.63, +1.31] | -1.19 [-5.97, +3.43] | -5.00 [-10.24, -0.03]* | -1.19 [-5.98, +2.88] |
| 10 | -4.99 [-9.59, -0.77]* | -2.55 [-6.71, +1.44] | -3.56 [-8.49, +0.69] | -0.12 [-4.61, +3.72] |
| 12 | -2.15 [-6.76, +2.26] | -2.43 [-6.45, +1.49] | -2.54 [-7.33, +1.62] | +0.07 [-3.83, +3.43] |
| 15 | -0.02 [-5.43, +5.53] | -1.53 [-5.67, +2.44] | -2.54 [-6.69, +1.17] | +4.78 [+0.79, +9.55]* |
| 20 | -1.71 [-6.62, +2.91] | -0.79 [-4.73, +3.05] | -2.65 [-6.81, +1.19] | -0.80 [-7.66, +5.75] |

Iterations (of 20) at which the 95% CI is entirely below 0: A 2, A2 1, D 1; embedding walker 0. The embedding walker reads the same descriptions with a different model (Qwen3-Embedding-0.6B), so it is a check for whether B's descriptions are better for any reader or only for the 4B walker.
