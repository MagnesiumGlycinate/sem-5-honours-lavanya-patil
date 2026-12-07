#!/bin/bash
# Part 3: one LATTICE run.py run against our single local vLLM server.
# Usage: part3_run.sh <subset> <tree_version> <num_eval_samples> [tag] [extra run.py args...]   (MODEL env overrides the model)
# Records wall time and vLLM /metrics token deltas (run.py's vLLM path doesn't record usage).
set -uo pipefail
source /scratch2/lavanya.patil/lattice_trees/env.sh
source /scratch2/lavanya.patil/miniforge3/etc/profile.d/conda.sh
conda activate lattice
SUBSET=$1; TREE=$2; N=$3; RUN_TAG=${4:-}; shift $(( $# < 4 ? $# : 4 )); EXTRA="$*"
MODEL=${MODEL:-Qwen/Qwen3.5-4B}
TAG=${SUBSET}_${TREE}_n${N}_$(echo $MODEL | tr '/' '_')${RUN_TAG:+_$RUN_TAG}
OUT=$LT/results/part3/$TAG
mkdir -p $OUT
PORT=${VLLM_PORT:-8000}  # round 4 runs two servers (8000, 8001)
export VLLM_BASE_URL=http://localhost:$PORT/v1 WANDB_MODE=disabled

tokens() { curl -s -m 10 http://127.0.0.1:$PORT/metrics | awk '/^vllm:(prompt|generation)_tokens_total/ {s[$1 ~ /prompt/ ? "prompt" : "gen"] += $2} END {printf "%d %d\n", s["prompt"], s["gen"]}'; }

read P0 G0 < <(tokens)
T0=$(date +%s)
CMD="python run.py --subset $SUBSET --tree_version $TREE --num_iters 20 --llm_api_backend vllm --llm $MODEL --num_eval_samples $N $EXTRA"
echo "$CMD" > $OUT/command.txt
(cd $LT/repo/src && $CMD) > $OUT/stdout.log 2>&1
RC=$?
T1=$(date +%s)
read P1 G1 < <(tokens)
cat > $OUT/run_stats.json <<JSON
{"subset": "$SUBSET", "tree": "$TREE", "num_eval_samples": $N, "model": "$MODEL", "tag": "$RUN_TAG", "extra_args": "$EXTRA", "exit_code": $RC,
 "wall_sec": $((T1 - T0)), "prompt_tokens": $((P1 - P0)), "generation_tokens": $((G1 - G0)),
 "command": "cd repo/src && VLLM_BASE_URL=$VLLM_BASE_URL WANDB_MODE=disabled $CMD"}
JSON
echo "[$TAG] exit=$RC wall=$((T1 - T0))s prompt_tok=$((P1 - P0)) gen_tok=$((G1 - G0))"
