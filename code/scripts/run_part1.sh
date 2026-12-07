#!/bin/bash
# Part 1 diagnostics for all subsets (CPU only). Log: logs/part1_diag.log
source /scratch2/lavanya.patil/lattice_trees/env.sh
cd $LT/scripts
for s in ${@:-theoremqa_theorems biology robotics}; do
  CUDA_VISIBLE_DEVICES= /scratch2/lavanya.patil/.conda/envs/lattice/bin/python part1_diagnostics.py --subset $s || echo "FAILED $s"
done
echo PART1_DIAG_DONE
