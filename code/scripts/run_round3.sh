#!/bin/bash
# Round 3 on theoremqa_theorems (all 76 queries), unattended on ONE GPU, same protocol as round 2:
#   Figure 13 descriptions for E, F, C5 -> LLM walker runs E, F, C5 (--run_seed 0 --llm_temperature 0 --structured_output)
#   -> stop vLLM -> embed E, F, C5 -> Part 1 + oracle + embedding walkers -> report.
# Usage: setsid nohup bash scripts/run_round3.sh <gpu> > logs/round3.log 2>&1 < /dev/null &
cd /scratch2/lavanya.patil/lattice_trees
source env.sh
source /scratch2/lavanya.patil/miniforge3/etc/profile.d/conda.sh && conda activate lattice
GPU=${1:?gpu}; S=theoremqa_theorems; N=76; R3=$LT/results/round3
log() { echo "$(date '+%F %T') $*"; }
up() { curl -s -m 5 http://127.0.0.1:8000/v1/models >/dev/null; }

if ! up; then
  bash scripts/start_vllm.sh $GPU logs/vllm_server_round3.log
  for i in $(seq 90); do up && break; sleep 10; done
  up || { log "vLLM did not come up"; exit 1; }
fi
SERVER=$(cat logs/vllm_server.pid)
log "using vLLM server pid $SERVER on GPU $GPU"

cd scripts
for spec in "td-kmleaves-nodesc td-kmleaves E" "kmupper-tdleaves-nodesc kmupper-tdleaves F" "kmeans-d5-nodesc kmeans-d5 C5"; do
  set -- $spec
  if [ ! -f $LT/repo/trees/BRIGHT/$S/tree-$2.pkl ]; then
    log "START descriptions $3 ($1 -> $2)"
    HF_HUB_OFFLINE=1 python describe_tree.py --subset $S --in_version $1 --out_version $2 --prompt fig13 \
      --out_json $R3/describe_$3.json 2>&1 | grep -v -i warn
    [ -f $LT/repo/trees/BRIGHT/$S/tree-$2.pkl ] || { log "descriptions $3 FAILED"; exit 1; }
  fi
  log "DONE descriptions $3"
done
cd ..

COMMON="--llm_temperature 0 --structured_output"
for run in "td-kmleaves E --run_seed 0" "kmupper-tdleaves F --run_seed 0" "kmeans-d5 C5 --run_seed 0"; do
  set -- $run; TREE=$1; TAG=$2; shift 2
  log "START LLM run $TAG ($TREE $*)"
  bash scripts/part3_run.sh $S $TREE $N $TAG $* $COMMON
done

kill $SERVER; wait $SERVER 2>/dev/null
for i in $(seq 30); do kill -0 $SERVER 2>/dev/null || break; sleep 5; done
log "vLLM server $SERVER stopped"

TREES3="td-kmleaves kmupper-tdleaves kmeans-d5"
cd scripts
log "START embeddings for E, F, C5 on GPU $GPU"
CUDA_VISIBLE_DEVICES=$GPU python embed.py --subset $S --trees $TREES3 2>&1 | grep -v -i warn
log "START Part 1 diagnostics + oracle + walkers for E, F, C5"
CUDA_VISIBLE_DEVICES= python part1_diagnostics.py --subset $S --trees $TREES3 --round_dir round3 2>&1 | grep -v -i warn
for t in $TREES3; do
  CUDA_VISIBLE_DEVICES= python sim_walker.py --subset $S --tree $t --scorer oracle --num_iters 40 --workers 16 --out $R3/oracle_${S}_$t.json 2>&1 | grep -v -i warn
  for k in desc centroid; do
    CUDA_VISIBLE_DEVICES= python sim_walker.py --subset $S --tree $t --scorer emb-$k --num_iters 20 --workers 16 --out $R3/walker_${S}_${t}_$k.json 2>&1 | grep -v -i warn
  done
done
python part3_collect.py 2>&1 | grep "^{"
[ -f round3_report.py ] && python round3_report.py 2>&1 | grep -v -i warn
python make_report.py > ../logs/make_report.log 2>&1
log "ALL DONE"
