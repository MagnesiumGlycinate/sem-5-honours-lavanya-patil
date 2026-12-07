#!/bin/bash
# Part 3 main runs: 6 x num_eval_samples=50, sequential, against the single vLLM server on 127.0.0.1:8000.
cd /scratch2/lavanya.patil/lattice_trees
for job in "biology bottom-up" "biology hybrid" "robotics bottom-up" "robotics hybrid" \
           "theoremqa_theorems top-down" "theoremqa_theorems top-down-after-dynamic-updates"; do
  echo "$(date '+%F %T') START $job"
  bash scripts/part3_run.sh $job 50
done
echo "$(date '+%F %T') ALL DONE"
