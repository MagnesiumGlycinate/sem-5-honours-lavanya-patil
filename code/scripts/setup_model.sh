#!/bin/bash
# Step 0.4b: fetch Qwen3.5-4B (bf16) into the shared /scratch2 HF cache.
set -euo pipefail
source /scratch2/lavanya.patil/lattice_trees/env.sh
export HF_HUB_DISABLE_XET=1  # xet transfer stalled on this network; plain HTTP ran at ~2 MB/s
for try in 1 2 3 4 5; do /scratch2/lavanya.patil/miniforge3/bin/hf download Qwen/Qwen3.5-4B && break; echo "retry $try"; sleep 60; done
/scratch2/lavanya.patil/miniforge3/bin/python -c "from huggingface_hub import HfApi;print(HfApi().model_info('Qwen/Qwen3.5-4B').sha)" | tee $LT/versions/qwen3.5-4b_revision.txt
echo DONE
