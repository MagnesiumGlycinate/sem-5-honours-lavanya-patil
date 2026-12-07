#!/bin/bash
# Round 4, GPU A (vLLM on port 8000): G-cen / G-desc upper-node descriptions -> LLM runs G-cen, G-desc (ThT, 76 queries)
# -> robotics hybrid seed 0 -> [robotics hybrid seed 1 if seed1_rule.py says so, once robotics bottom-up is done on GPU B]
# -> stop vLLM -> embeddings + Part 1 + oracle + embedding walkers for G-cen, G-desc -> wait for GPU B -> report.
# Protocol as rounds 2-3: --llm_temperature 0 --structured_output --run_seed 0; Figure 13 descriptions.
# Usage: setsid nohup bash scripts/run_round4_gpuA.sh <gpu> > logs/round4_gpuA.log 2>&1 < /dev/null &
cd /scratch2/lavanya.patil/lattice_trees
source env.sh
source /scratch2/lavanya.patil/miniforge3/etc/profile.d/conda.sh && conda activate lattice
GPU=${1:?gpu}; PORT=8000; S=theoremqa_theorems; R4=$LT/results/round4
COMMON="--llm_temperature 0 --structured_output"
log() { echo "$(date '+%F %T') $*"; }
up() { curl -s -m 5 http://127.0.0.1:$PORT/v1/models >/dev/null; }
used=$(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits)
[ "$used" -lt 1000 ] || { log "GPU $GPU busy ($used MiB used) - not starting"; exit 1; }
bash scripts/start_vllm.sh $GPU logs/vllm_server_round4_$PORT.log $PORT
for i in $(seq 120); do up && break; sleep 10; done
up || { log "vLLM did not come up"; exit 1; }
SERVER=$(cat logs/vllm_server_$PORT.pid)
log "using vLLM server pid $SERVER on GPU $GPU port $PORT"

cd scripts
for spec in "g-cen-nodesc g-cen Gcen" "g-desc-nodesc g-desc Gdesc"; do
  set -- $spec
  if [ ! -f $LT/repo/trees/BRIGHT/$S/tree-$2.pkl ]; then
    log "START descriptions $3 (upper nodes only; $1 -> $2)"
    HF_HUB_OFFLINE=1 python describe_tree.py --subset $S --in_version $1 --out_version $2 --prompt fig13 --keep_height1 \
      --base_url http://127.0.0.1:$PORT/v1 --out_json $R4/describe_$3.json 2>&1 | grep -v -i warn
    [ -f $LT/repo/trees/BRIGHT/$S/tree-$2.pkl ] || { log "descriptions $3 FAILED"; exit 1; }
  fi
  log "DONE descriptions $3"
done
cd ..

export VLLM_PORT=$PORT
for run in "$S g-cen 76 Gcen --run_seed 0" "$S g-desc 76 Gdesc --run_seed 0" "robotics hybrid 101 HY --run_seed 0"; do
  log "START LLM run $run"
  bash scripts/part3_run.sh $run $COMMON
done
log "waiting for robotics bottom-up (GPU B)"
while [ ! -f logs/round4_robotics_BU.done ]; do sleep 120; done
cd scripts
DEC=$(python seed1_rule.py robotics 101 2>/dev/null | tail -2)
cd ..
log "seed-1 rule: $(echo "$DEC" | head -1)"
if [ "$(echo "$DEC" | tail -1)" = yes ]; then
  log "START LLM run robotics hybrid 101 HY2 --run_seed 1"
  bash scripts/part3_run.sh robotics hybrid 101 HY2 --run_seed 1 $COMMON
fi

kill $SERVER; wait $SERVER 2>/dev/null
for i in $(seq 30); do kill -0 $SERVER 2>/dev/null || break; sleep 5; done
log "vLLM server $SERVER stopped"

T4="g-cen g-desc"
cd scripts
log "START embeddings for G-cen, G-desc on GPU $GPU"
CUDA_VISIBLE_DEVICES=$GPU python embed.py --subset $S --trees $T4 2>&1 | grep -v -i warn
log "START Part 1 diagnostics + oracle + walkers for G-cen, G-desc"
CUDA_VISIBLE_DEVICES= python part1_diagnostics.py --subset $S --trees $T4 --round_dir round4 2>&1 | grep -v -i warn
for t in $T4; do
  CUDA_VISIBLE_DEVICES= python sim_walker.py --subset $S --tree $t --scorer oracle --num_iters 40 --workers 16 --out $R4/oracle_${S}_$t.json 2>&1 | grep -v -i warn
  for k in desc centroid; do
    CUDA_VISIBLE_DEVICES= python sim_walker.py --subset $S --tree $t --scorer emb-$k --num_iters 20 --workers 16 --out $R4/walker_${S}_${t}_$k.json 2>&1 | grep -v -i warn
  done
done
cd ..
log "waiting for GPU B to finish"
while [ ! -f logs/round4_gpuB.done ]; do sleep 120; done
cd scripts
python part3_collect.py 2>&1 | grep "^{"
[ -f round4_report.py ] && python round4_report.py 2>&1 | grep -v -i warn
python make_report.py > ../logs/make_report.log 2>&1
log "ALL DONE"
