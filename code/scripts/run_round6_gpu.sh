#!/bin/bash
# Round 6 (biology replication of rounds 4-5), one GPU / one vLLM server, two trees.
# Usage: setsid nohup bash scripts/run_round6_gpu.sh <gpu> <1|2> > logs/round6_<1|2>.log 2>&1 < /dev/null &
#   1 (GPU 1, port 8000): G-cen-bio (hy-gcen, tag HYG) then B-bio (hy-b, tag HYB)
#   2 (GPU 2, port 8001): R-bio (hy-r, tag HYR) then F-bio (hy-f, tag HYF)
# Steps: vLLM up -> Figure 13 descriptions of the upper nodes of both trees, concurrently (--keep_height1: HY's leaf-parent
# descriptions kept) -> vLLM down -> embeddings of both trees on this GPU -> Part 1 diagnostics, oracle and both embedding
# walkers on CPU in the background -> vLLM up again -> LLM run tree 1, then tree 2 (biology, all 103 queries, seed 0), each only if
# it can finish before the 07:30 deadline (estimate 160 min) -> vLLM down -> when both GPUs are done: collect + report + report_pack.
# Protocol as rounds 2-5: --llm_temperature 0 --structured_output --run_seed 0; Figure 13 (T=0, item 300 tok, max 6144, conc. 24).
cd /scratch2/lavanya.patil/lattice_trees
source env.sh
source /scratch2/lavanya.patil/miniforge3/etc/profile.d/conda.sh && conda activate lattice
GPU=${1:?gpu}; W=${2:?1 or 2}; S=biology; N=103; R6=$LT/results/round6
COMMON="--llm_temperature 0 --structured_output"
DEADLINE=$(date -d '2026-12-07 07:30' +%s); EST=9600
if [ $W = 1 ]; then PORT=8000; T1=hy-gcen; G1=HYG; T2=hy-b; G2=HYB; else PORT=8001; T1=hy-r; G1=HYR; T2=hy-f; G2=HYF; fi
log() { echo "$(date '+%F %T') $*"; }
up() { curl -s -m 5 http://127.0.0.1:$PORT/v1/models >/dev/null; }
finish() { touch logs/round6_$W.done; }
start_server() {  # one server start at a time across the two pipelines (shared compile cache)
  exec 9>logs/round6_vllm_start.lock; flock 9
  bash scripts/start_vllm.sh $GPU logs/vllm_server_round6_${PORT}_$1.log $PORT
  for i in $(seq 120); do up && break; sleep 10; done
  flock -u 9; exec 9>&-
  up || { log "vLLM did not come up ($1)"; finish; exit 1; }
  SERVER=$(cat logs/vllm_server_$PORT.pid); log "vLLM server pid $SERVER up on GPU $GPU port $PORT ($1)"
}
stop_server() {
  kill $SERVER 2>/dev/null; for i in $(seq 60); do kill -0 $SERVER 2>/dev/null || break; sleep 5; done
  log "vLLM server $SERVER stopped"
}
used=$(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits)
[ "$used" -lt 1000 ] || { log "GPU $GPU busy ($used MiB used) - not starting"; finish; exit 1; }

start_server describe
cd scripts
for pair in "$T1 $G1" "$T2 $G2"; do
  set -- $pair
  ( log "START descriptions $2 ($1-nodesc -> $1, upper nodes only)"
    HF_HUB_OFFLINE=1 python describe_tree.py --subset $S --in_version $1-nodesc --out_version $1 --prompt fig13 --keep_height1 \
      --base_url http://127.0.0.1:$PORT/v1 --out_json $R6/describe_$2.json > $LT/logs/round6_describe_$2.log 2>&1
    log "END descriptions $2: $(tail -1 $LT/logs/round6_describe_$2.log)" ) &
done
wait
cd ..
stop_server
for T in $T1 $T2; do [ -f $LT/repo/trees/BRIGHT/$S/tree-$T.pkl ] || { log "descriptions for $T FAILED"; finish; exit 1; }; done
log "DONE descriptions $G1 $G2"

cd scripts
log "START embeddings for $T1 $T2 on GPU $GPU"
CUDA_VISIBLE_DEVICES=$GPU python embed.py --subset $S --trees $T1 $T2 2>&1 | grep -v -i warn
( for T in $T1 $T2; do
    log "START Part 1 diagnostics + oracle + walkers for $T (CPU)"
    CUDA_VISIBLE_DEVICES= python part1_diagnostics.py --subset $S --trees $T --round_dir round6 2>&1 | grep -v -i warn
    CUDA_VISIBLE_DEVICES= python sim_walker.py --subset $S --tree $T --scorer oracle --num_iters 40 --workers 8 --out $R6/oracle_${S}_$T.json 2>&1 | grep -v -i warn
    for k in desc centroid; do
      CUDA_VISIBLE_DEVICES= python sim_walker.py --subset $S --tree $T --scorer emb-$k --num_iters 20 --workers 8 --out $R6/walker_${S}_${T}_$k.json 2>&1 | grep -v -i warn
    done
    log "DONE no-LLM analyses for $T"
  done ) &
NOLLM=$!
cd ..

start_server runs
export VLLM_PORT=$PORT
for pair in "$T1 $G1" "$T2 $G2"; do
  set -- $pair
  now=$(date +%s)
  if [ $((now + EST)) -le $DEADLINE ]; then
    log "START LLM run $S $1 $N $2 --run_seed 0 (estimated end $(date -d @$((now + EST)) '+%F %T'))"
    bash scripts/part3_run.sh $S $1 $N $2 --run_seed 0 $COMMON
  else
    log "SKIP LLM run $2: estimated end $(date -d @$((now + EST)) '+%F %T') is after the 07:30 deadline"
  fi
done
stop_server
wait $NOLLM
finish
log "PIPELINE $W DONE"
# the second pipeline to finish writes the report (mkdir is atomic: only one of the two gets the lock)
if [ -f logs/round6_1.done ] && [ -f logs/round6_2.done ] && mkdir logs/round6_report.lock 2>/dev/null; then
  cd scripts
  python part3_collect.py 2>&1 | grep "^{"
  [ -f round6_report.py ] && python round6_report.py 2>&1 | grep -v -i warn
  [ -f build_report_pack.py ] && python build_report_pack.py 2>&1 | grep -v -i warn | tail -5
  cd ..
  log "ALL DONE"
fi
