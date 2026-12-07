# trees/

Structure-only exports of the 13 trees built in this study (`json.gz`). The original pickles are not published because their
leaves hold BRIGHT document text (and the biology trees the released hybrid tree's descriptions). See the "Trees" section of
the top-level README for the format and for how to rebuild the pickles exactly.

| subset | file | tree |
|---|---|---|
| theoremqa_theorems | B | released top-down structure, all descriptions rewritten by Qwen3.5-4B (reference) |
| | C, C5 | hierarchical k-means, regular depth 4 / 5 |
| | E | released upper levels, k-means bottom groups |
| | F | released bottom groups, k-means upper levels, regular depth 5 |
| | G-cen, G-desc | released topology and groups, size-constrained k-means placement on centroids / description embeddings |
| | H | released topology and node sizes, all groupings by size-constrained k-means |
| | R | released topology and groups, random placement (seed 0) |
| biology | B-bio, G-cen-bio, R-bio, F-bio | released hybrid tree's groups; reference / k-means / random placement / regular shape |
