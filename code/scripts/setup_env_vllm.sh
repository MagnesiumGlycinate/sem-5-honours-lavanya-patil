#!/bin/bash
# Step 0.4: `vllm-lattice` env for the vLLM server (separate from graphrag's `vllm-serve`).
# vLLM 0.19.0: torch 2.10 (CUDA 12.x wheel); later releases target CUDA 13, which driver 550.67 (CUDA 12.4) can't run.
# Installed with uv (parallel downloads): pip fetched one file at a time at ~115 kB/s from PyPI here.
set -euo pipefail
source /scratch2/lavanya.patil/lattice_trees/env.sh
source /scratch2/lavanya.patil/miniforge3/etc/profile.d/conda.sh
[ -d /scratch2/lavanya.patil/.conda/envs/vllm-lattice ] || conda create -y -n vllm-lattice python=3.12
PY=/scratch2/lavanya.patil/.conda/envs/vllm-lattice/bin/python
export UV_CACHE_DIR=/scratch2/$USER/.uv UV_HTTP_TIMEOUT=300 UV_CONCURRENT_DOWNLOADS=16
for try in 1 2 3 4 5; do uv pip install --python $PY vllm==0.19.0 && break; echo "retry $try"; sleep 60; done
uv pip freeze --python $PY > $LT/versions/pip_freeze_vllm-lattice.txt
$PY -c "import torch,vllm;print('torch',torch.__version__,'cuda',torch.version.cuda,'vllm',vllm.__version__)" | tee $LT/versions/vllm_torch.txt
echo DONE
