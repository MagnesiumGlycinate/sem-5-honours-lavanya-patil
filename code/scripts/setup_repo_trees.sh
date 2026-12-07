#!/bin/bash
# Step 0.1-0.2: clone LATTICE at a fixed commit and fetch the 3 subsets' trees at a fixed dataset revision.
set -euo pipefail
source /scratch2/lavanya.patil/lattice_trees/env.sh
COMMIT=d02ee66d6b573d6c19a6a5b330fc0c33a0077ac7
TREES_REV=65694bf4756e802a9402e55eff4bd83240a4ab11
cd $LT
[ -d repo/.git ] || git clone https://github.com/nilesh2797/llm-guided-hierarchical-search repo
git -C repo checkout -q $COMMIT
git -C repo rev-parse HEAD | tee versions/lattice_commit.txt
mkdir -p repo/trees/BRIGHT repo/results
for try in 1 2 3 4 5; do /scratch2/lavanya.patil/miniforge3/bin/hf download quicktensor/lattice-bright-trees --repo-type dataset \
  --revision $TREES_REV --include "biology/*" --include "robotics/*" --include "theoremqa_theorems/*" --local-dir repo/trees/BRIGHT && break; echo "retry $try"; sleep 30; done
echo "quicktensor/lattice-bright-trees@$TREES_REV" > versions/trees_revision.txt
(cd repo/trees/BRIGHT && find . -name '*.pkl' -exec sha256sum {} \;) | tee versions/trees_sha256.txt
echo DONE
