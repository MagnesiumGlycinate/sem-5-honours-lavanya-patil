#!/bin/bash
# Round 2 on theoremqa_theorems (all 76 queries), fully unattended on ONE GPU:
#   descriptions for B and C -> LLM walker runs A, A2, D, B, C -> stop vLLM -> embed B, C -> Part 1 + walkers for B, C -> report.
# LLM walker settings for every run: --run_seed <s> --llm_temperature 0 --structured_output (deviations from the paper, see RESULTS).
# Usage: setsid nohup bash scripts/run_round2.sh <gpu> > logs/round2.log 2>&1 < /dev/null &
cd /scratch2/lavanya.patil/lattice_trees
source env.sh
source /scratch2/lavanya.patil/miniforge3/etc/profile.d/conda.sh && conda activate lattice
GPU=${1:-1}; S=theoremqa_theorems; N=76
log() { echo "$(date '+%F %T') $*"; }
up() { curl -s -m 5 http://127.0.0.1:8000/v1/models >/dev/null; }

if ! up; then
  bash scripts/start_vllm.sh $GPU logs/vllm_server_round2b.log
  for i in $(seq 90); do up && break; sleep 10; done
  up || { log "vLLM did not come up"; exit 1; }
fi
SERVER=$(cat logs/vllm_server.pid)
log "using vLLM server pid $SERVER"

cd scripts
for spec in "top-down top-down-redesc B" "kmeans-nodesc kmeans C"; do
  set -- $spec
  if [ ! -f $LT/repo/trees/BRIGHT/$S/tree-$2.pkl ]; then
    log "START descriptions $3 ($1 -> $2)"
    HF_HUB_OFFLINE=1 python describe_tree.py --subset $S --in_version $1 --out_version $2 --prompt fig13 \
      --out_json $LT/results/round2/describe_$3.json 2>&1 | grep -v -i warn
    [ -f $LT/repo/trees/BRIGHT/$S/tree-$2.pkl ] || { log "descriptions $3 FAILED"; exit 1; }
  fi
  log "DONE descriptions $3"
done
cd ..

COMMON="--llm_temperature 0 --structured_output"
for run in "top-down A --run_seed 0" "top-down A2 --run_seed 1" "top-down D --run_seed 0 --calibrated_beam" \
           "top-down-redesc B --run_seed 0" "kmeans C --run_seed 0"; do
  set -- $run; TREE=$1; TAG=$2; shift 2
  log "START LLM run $TAG ($TREE $*)"
  bash scripts/part3_run.sh $S $TREE $N $TAG $* $COMMON
done

kill $SERVER; wait $SERVER 2>/dev/null
for i in $(seq 30); do kill -0 $SERVER 2>/dev/null || break; sleep 5; done
log "vLLM server $SERVER stopped"

cd scripts
log "START embeddings for B, C on GPU $GPU"
CUDA_VISIBLE_DEVICES=$GPU python embed.py --subset $S --trees top-down-redesc kmeans 2>&1 | grep -v -i warn
log "START Part 1 diagnostics + oracle + walkers for B, C"
CUDA_VISIBLE_DEVICES= python part1_diagnostics.py --subset $S --trees top-down-redesc kmeans 2>&1 | grep -v -i warn
for t in top-down-redesc kmeans; do
  CUDA_VISIBLE_DEVICES= python sim_walker.py --subset $S --tree $t --scorer oracle --num_iters 40 --workers 16 --out $LT/results/round2/oracle_${S}_$t.json 2>&1 | grep -v -i warn
  for k in desc centroid; do
    CUDA_VISIBLE_DEVICES= python sim_walker.py --subset $S --tree $t --scorer emb-$k --num_iters 20 --workers 16 --out $LT/results/round2/walker_${S}_${t}_$k.json 2>&1 | grep -v -i warn
  done
done
python part3_collect.py 2>&1 | grep "^{"
python round2_report.py 2>&1 | grep -v -i warn
python make_report.py > ../logs/make_report.log 2>&1
log "ALL DONE"
