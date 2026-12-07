#!/bin/bash
# Part 1.3 oracle ceiling: LATTICE search with a perfect subtree scorer, N=40 (CPU only).
source /scratch2/lavanya.patil/lattice_trees/env.sh
cd $LT/scripts
PY=/scratch2/lavanya.patil/.conda/envs/lattice/bin/python
for s in "$@"; do
  for t in $($PY -c "from common import TREES; print(' '.join(TREES['$s']))" 2>/dev/null); do
    CUDA_VISIBLE_DEVICES= $PY sim_walker.py --subset $s --tree $t --scorer oracle --num_iters 40 --workers 16 \
      --out $LT/results/part1/oracle_${s}_${t}.json 2>&1 | grep -v -i warn || echo "FAILED $s $t"
  done
done
echo ORACLE_DONE
