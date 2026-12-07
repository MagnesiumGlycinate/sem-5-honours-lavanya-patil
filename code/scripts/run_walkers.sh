#!/bin/bash
# Part 2 embedding walkers: LATTICE search (N=20, default hparams) with cosine scorer.
# Real trees: desc + centroid node vectors; placebo: centroid only. Waits for each subset's embeddings.
source /scratch2/lavanya.patil/lattice_trees/env.sh
cd $LT/scripts
PY=/scratch2/lavanya.patil/.conda/envs/lattice/bin/python
for s in "$@"; do
  until [ -f $LT/data/emb/$s/embed_info.json ]; do sleep 30; done
  for t in $($PY -c "from common import TREES; print(' '.join(TREES['$s']))" 2>/dev/null); do
    kinds="desc centroid"; [ $t = placebo ] && kinds="centroid"
    for k in $kinds; do
      CUDA_VISIBLE_DEVICES= $PY sim_walker.py --subset $s --tree $t --scorer emb-$k --num_iters 20 --workers 16 \
        --out $LT/results/part2/walker_${s}_${t}_${k}.json 2>&1 | grep -v -i warn || echo "FAILED $s $t $k"
    done
  done
done
echo WALKERS_DONE
