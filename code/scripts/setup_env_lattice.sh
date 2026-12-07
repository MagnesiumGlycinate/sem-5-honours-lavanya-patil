#!/bin/bash
# Step 0.3: `lattice` env for LATTICE's run.py and our CPU/GPU scripts.
set -euo pipefail
source /scratch2/lavanya.patil/lattice_trees/env.sh
source /scratch2/lavanya.patil/miniforge3/etc/profile.d/conda.sh
while [ ! -f $LT/repo/src/requirements.txt ]; do sleep 20; done
conda create -y -n lattice python=3.11
conda activate lattice
for try in 1 2 3 4 5; do pip install --retries 10 --timeout 60 -r $LT/repo/src/requirements.txt openai transformers==4.51.3 && break; echo "retry $try"; sleep 60; done
pip freeze > $LT/versions/pip_freeze_lattice.txt
python -V > $LT/versions/python_lattice.txt
echo DONE
