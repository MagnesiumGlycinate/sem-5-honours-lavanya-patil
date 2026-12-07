#!/bin/bash
# Part 2a embeddings on one GPU. Usage: run_embed.sh <gpu> <subset...>
source /scratch2/lavanya.patil/lattice_trees/env.sh
cd $LT/scripts
GPU=$1; shift
for s in "$@"; do
  CUDA_VISIBLE_DEVICES=$GPU /scratch2/lavanya.patil/.conda/envs/lattice/bin/python embed.py --subset $s --device cuda:0 2>&1 | grep -v -i warn || echo "FAILED $s"
done
echo EMBED_DONE
