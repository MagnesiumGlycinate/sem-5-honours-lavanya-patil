#!/bin/bash
# Round 5, one GPU / one vLLM server. Usage: setsid nohup bash scripts/run_round5_gpu.sh <gpu> <H|R> > logs/round5_<H|R>.log 2>&1 < /dev/null &
#   H (GPU 1, port 8000): Figure 13 descriptions for all internal nodes of h-nodesc -> LLM run H (ThT, 76 queries, seed 0)
#   R (GPU 2, port 8001): Figure 13 descriptions for the 258 upper nodes of r-nodesc (--keep_height1) -> LLM run R (seed 0)
#                         -> G-cen with --run_seed 1 (tag Gcen2), only if it can finish before 01:00 (estimate 150 min)
#   then: stop vLLM -> embeddings, Part 1 diagnostics, oracle, both embedding walkers for the tree -> if the other GPU is done: report.
# Protocol as rounds 2-4: --llm_temperature 0 --structured_output; Figure 13 descriptions (T=0, item 300 tok, max 6144, conc. 24).
cd /scratch2/lavanya.patil/lattice_trees
source env.sh
source /scratch2/lavanya.patil/miniforge3/etc/profile.d/conda.sh && conda activate lattice
GPU=${1:?gpu}; WHICH=${2:?H or R}; S=theoremqa_theorems; R5=$LT/results/round5
COMMON="--llm_temperature 0 --structured_output"
if [ $WHICH = H ]; then PORT=8000; TREE=h; KEEP=; else PORT=8001; TREE=r; KEEP=--keep_height1; fi
log() { echo "$(date '+%F %T') $*"; }
up() { curl -s -m 5 http://127.0.0.1:$1/v1/models >/dev/null; }
finish() { touch logs/round5_$WHICH.done; }
used=$(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits)
[ "$used" -lt 1000 ] || { log "GPU $GPU busy ($used MiB used) - not starting"; finish; exit 1; }
# R's server starts after H's is up, so the two don't compile into the shared cache at the same time
[ $WHICH = R ] && for i in $(seq 120); do up 8000 && break; sleep 10; done
bash scripts/start_vllm.sh $GPU logs/vllm_server_round5_$PORT.log $PORT
for i in $(seq 120); do up $PORT && break; sleep 10; done
up $PORT || { log "vLLM did not come up"; finish; exit 1; }
SERVER=$(cat logs/vllm_server_$PORT.pid)
log "using vLLM server pid $SERVER on GPU $GPU port $PORT"

cd scripts
if [ ! -f $LT/repo/trees/BRIGHT/$S/tree-$TREE.pkl ]; then
  log "START descriptions $WHICH ($TREE-nodesc -> $TREE${KEEP:+, upper nodes only})"
  HF_HUB_OFFLINE=1 python describe_tree.py --subset $S --in_version $TREE-nodesc --out_version $TREE --prompt fig13 $KEEP \
    --base_url http://127.0.0.1:$PORT/v1 --out_json $R5/describe_$WHICH.json 2>&1 | grep -v -i warn
  [ -f $LT/repo/trees/BRIGHT/$S/tree-$TREE.pkl ] || { log "descriptions $WHICH FAILED"; kill $SERVER; finish; exit 1; }
fi
log "DONE descriptions $WHICH"
cd ..

export VLLM_PORT=$PORT
log "START LLM run $S $TREE 76 $WHICH --run_seed 0"
bash scripts/part3_run.sh $S $TREE 76 $WHICH --run_seed 0 $COMMON
if [ $WHICH = R ]; then
  now=$(date +%s); limit=$(date -d 'tomorrow 01:00' +%s); [ $(date +%H) -lt 12 ] && limit=$(date -d 'today 01:00' +%s)
  if [ $((now + 9000)) -le $limit ]; then
    log "G-cen seed 1: estimated end $(date -d @$((now + 9000)) '+%F %T') <= 01:00 -> START LLM run $S g-cen 76 Gcen2 --run_seed 1"
    bash scripts/part3_run.sh $S g-cen 76 Gcen2 --run_seed 1 $COMMON
  else
    log "G-cen seed 1: estimated end $(date -d @$((now + 9000)) '+%F %T') > 01:00 -> skipped"
  fi
fi
kill $SERVER; wait $SERVER 2>/dev/null
for i in $(seq 30); do kill -0 $SERVER 2>/dev/null || break; sleep 5; done
log "vLLM server $SERVER stopped"

cd scripts
log "START embeddings for $TREE on GPU $GPU"
CUDA_VISIBLE_DEVICES=$GPU python embed.py --subset $S --trees $TREE 2>&1 | grep -v -i warn
log "START Part 1 diagnostics + oracle + walkers for $TREE"
CUDA_VISIBLE_DEVICES= python part1_diagnostics.py --subset $S --trees $TREE --round_dir round5 2>&1 | grep -v -i warn
CUDA_VISIBLE_DEVICES= python sim_walker.py --subset $S --tree $TREE --scorer oracle --num_iters 40 --workers 16 --out $R5/oracle_${S}_$TREE.json 2>&1 | grep -v -i warn
for k in desc centroid; do
  CUDA_VISIBLE_DEVICES= python sim_walker.py --subset $S --tree $TREE --scorer emb-$k --num_iters 20 --workers 16 --out $R5/walker_${S}_${TREE}_$k.json 2>&1 | grep -v -i warn
done
cd ..
finish
log "$WHICH DONE"
# the second pipeline to finish writes the report (mkdir is atomic: only one of the two gets the lock)
if [ -f logs/round5_H.done ] && [ -f logs/round5_R.done ] && mkdir logs/round5_report.lock 2>/dev/null; then
  cd scripts
  python part3_collect.py 2>&1 | grep "^{"
  [ -f round5_report.py ] && python round5_report.py 2>&1 | grep -v -i warn
  [ -f build_report_pack.py ] && python build_report_pack.py 2>&1 | grep -v -i warn | tail -5
  cd ..
  log "ALL DONE"
fi
