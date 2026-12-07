#!/bin/bash
# Part 3 remaining runs, fully unattended: start our own vLLM server, run the remaining 50-query jobs
# sequentially, collect metrics, rebuild tables/figures, then stop only the server this script started.
# Usage: setsid nohup bash scripts/run_part3_resume.sh <gpu> > logs/part3_resume.log 2>&1 &
cd /scratch2/lavanya.patil/lattice_trees
source env.sh
GPU=${1:-1}
log() { echo "$(date '+%F %T') $*"; }

CUDA_VISIBLE_DEVICES=$GPU /scratch2/lavanya.patil/.conda/envs/vllm-lattice/bin/vllm serve Qwen/Qwen3.5-4B \
  --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --host 127.0.0.1 --port 8000 \
  --gpu-memory-utilization 0.85 --max-model-len 32768 \
  --default-chat-template-kwargs '{"enable_thinking": false}' --limit-mm-per-prompt '{"image":0,"video":0}' \
  --max-num-seqs 64 --max-num-batched-tokens 4096 --seed 0 > logs/vllm_server_resume.log 2>&1 &
SERVER=$!
echo $SERVER > logs/vllm_server.pid
log "vLLM server pid $SERVER on GPU $GPU"
for i in $(seq 90); do
  curl -s -m 5 http://127.0.0.1:8000/v1/models >/dev/null && break
  kill -0 $SERVER 2>/dev/null || { log "SERVER DIED, see logs/vllm_server_resume.log"; exit 1; }
  sleep 10
done
curl -s -m 5 http://127.0.0.1:8000/v1/models >/dev/null || { log "SERVER NOT READY after 15 min"; kill $SERVER; exit 1; }
log "server ready"

for job in "robotics hybrid" "theoremqa_theorems top-down" "theoremqa_theorems top-down-after-dynamic-updates"; do
  log "START $job"
  bash scripts/part3_run.sh $job 50
done

source /scratch2/lavanya.patil/miniforge3/etc/profile.d/conda.sh && conda activate lattice
(cd scripts && python part3_collect.py 2>&1 | grep "^{") 
(cd scripts && python make_report.py > ../logs/make_report.log 2>&1) && log "tables + figs rebuilt"
kill $SERVER; wait $SERVER 2>/dev/null
log "vLLM server $SERVER stopped"
log "ALL DONE"
