#!/bin/bash
# Round 4, GPU B (vLLM on port 8001): biology bottom-up, biology hybrid, robotics bottom-up (released trees, all queries,
# round-2 protocol, seed 0) -> [biology hybrid seed 1 if seed1_rule.py says so] -> stop vLLM.
# Usage: setsid nohup bash scripts/run_round4_gpuB.sh <gpu> > logs/round4_gpuB.log 2>&1 < /dev/null &
cd /scratch2/lavanya.patil/lattice_trees
source env.sh
source /scratch2/lavanya.patil/miniforge3/etc/profile.d/conda.sh && conda activate lattice
GPU=${1:?gpu}; PORT=8001
COMMON="--llm_temperature 0 --structured_output"
log() { echo "$(date '+%F %T') $*"; }
up() { curl -s -m 5 http://127.0.0.1:$1/v1/models >/dev/null; }
used=$(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits)
[ "$used" -lt 1000 ] || { log "GPU $GPU busy ($used MiB used) - not starting"; touch logs/round4_gpuB.done logs/round4_robotics_BU.done; exit 1; }
# start after the port-8000 server is up, so the two servers don't compile into the shared cache at the same time
for i in $(seq 120); do up 8000 && break; sleep 10; done
bash scripts/start_vllm.sh $GPU logs/vllm_server_round4_$PORT.log $PORT
for i in $(seq 120); do up $PORT && break; sleep 10; done
up $PORT || { log "vLLM did not come up"; touch logs/round4_gpuB.done logs/round4_robotics_BU.done; exit 1; }
SERVER=$(cat logs/vllm_server_$PORT.pid)
log "using vLLM server pid $SERVER on GPU $GPU port $PORT"

export VLLM_PORT=$PORT
for run in "biology bottom-up 103 BU --run_seed 0" "biology hybrid 103 HY --run_seed 0" "robotics bottom-up 101 BU --run_seed 0"; do
  log "START LLM run $run"
  bash scripts/part3_run.sh $run $COMMON
done
touch logs/round4_robotics_BU.done
cd scripts
DEC=$(python seed1_rule.py biology 103 2>/dev/null | tail -2)
cd ..
log "seed-1 rule: $(echo "$DEC" | head -1)"
if [ "$(echo "$DEC" | tail -1)" = yes ]; then
  log "START LLM run biology hybrid 103 HY2 --run_seed 1"
  bash scripts/part3_run.sh biology hybrid 103 HY2 --run_seed 1 $COMMON
fi
kill $SERVER; wait $SERVER 2>/dev/null
for i in $(seq 30); do kill -0 $SERVER 2>/dev/null || break; sleep 5; done
log "vLLM server $SERVER stopped"
touch logs/round4_gpuB.done
log "GPU B DONE"
