### biology: similarity of top-level placements (adjusted Rand index over the 57,359 documents)

| tree pair | ARI, depth-1 subtree | ARI, depth-2 node | document pairs sharing a depth-1 subtree in the first that still do in the second |
|---|---|---|---|
| bottom-up vs hybrid | 0.248 | 0.440 | 23.8% |
| bottom-up vs G-cen-bio | 0.150 | 0.171 | 16.9% |
| bottom-up vs F-bio | 0.141 | 0.188 | 19.8% |
| bottom-up vs R-bio | 0.005 | 0.025 | 7.4% |
| hybrid vs G-cen-bio | 0.245 | 0.244 | 29.4% |
| hybrid vs F-bio | 0.213 | 0.319 | 32.3% |
| hybrid vs R-bio | 0.006 | 0.047 | 7.6% |
| G-cen-bio vs F-bio | 0.400 | 0.323 | 53.2% |
| G-cen-bio vs R-bio | 0.007 | 0.050 | 7.8% |
| F-bio vs R-bio | 0.006 | 0.057 | 7.5% |

### biology: shape and gold concentration

| tree | root branching | internal nodes at depths 0 / 1 / 2 / 3 / 4 / 5 | median branching | documents per depth | gold: mean depth-1 subtrees / depth-2 subtrees per query | mean min. expansions to reach all gold |
|---|---|---|---|---|---|---|
| bottom-up (released) | 8 | 1 / 8 / 64 / 512 / 1730 / 165 | 32 | 4: 2,713, 5: 49,404, 6: 5,242 | 1.07 / 1.14 | 4.93 |
| hybrid = HY (released; B-bio has the same structure) | 16 | 1 / 16 / 280 / 1151 / 1002 / 35 | 32 | 3: 918, 4: 26,375, 5: 28,951, 6: 1,115 | 1.09 / 1.19 | 4.60 |
| G-cen-bio | 16 | 1 / 16 / 280 / 1151 / 1002 / 35 | 32 | 3: 1,441, 4: 26,480, 5: 28,496, 6: 942 | 1.17 / 1.24 | 5.29 |
| F-bio | 16 | 1 / 16 / 280 / 759 / 2055 / 0 | 31 | 5: 57,359 | 1.17 / 1.21 | 6.04 |
| R-bio | 16 | 1 / 16 / 280 / 1151 / 1002 / 35 | 32 | 3: 1,588, 4: 26,685, 5: 28,089, 6: 997 | 1.39 / 1.41 | 5.84 |

ARI = 1 for identical partitions, ≈ 0 for unrelated ones. B-bio has exactly HY's structure (asserted in round 6), so HY stands for both.
