#!/bin/bash
# Hard stop for round 6 at 07:30 (Dec 7): if round 6 is not done, stop our round-6 pipelines (process groups from logs/round6_{1,2}.pid,
# each checked against its command line) and our two vLLM servers (logs/vllm_server_800{0,1}.pid, checked for 'vllm serve'),
# then build the report from whatever finished and write the status to logs/round6_deadline.log.
# Usage: setsid nohup bash scripts/round6_deadline.sh > logs/round6_deadline.log 2>&1 < /dev/null &
cd /scratch2/lavanya.patil/lattice_trees
target=$(date -d '2026-12-07 07:30' +%s); now=$(date +%s)
echo "$(date '+%F %T') armed; firing at $(date -d @$target '+%F %T')"
[ $target -gt $now ] && sleep $((target - now))
echo "$(date '+%F %T') 07:30 deadline"
if grep -q 'ALL DONE' logs/round6_1.log logs/round6_2.log 2>/dev/null; then
  echo "round 6 already finished (ALL DONE); nothing to stop"
else
  for w in 1 2; do
    f=logs/round6_$w.pid; [ -f $f ] || continue; p=$(cat $f)
    if ps -o args= -p $p 2>/dev/null | grep -q run_round6_gpu.sh; then
      echo "stopping pipeline $w (process group $p) and its children"; kill -TERM -- -$p 2>/dev/null
    else echo "pipeline $w not running"; fi
  done
  for port in 8000 8001; do
    f=logs/vllm_server_$port.pid; [ -f $f ] || continue; p=$(cat $f)
    if ps -o args= -p $p 2>/dev/null | grep -q 'vllm serve'; then echo "stopping our vLLM server pid $p (port $port)"; kill $p
    else echo "vLLM server on port $port not running"; fi
  done
  sleep 30
  source env.sh; source /scratch2/lavanya.patil/miniforge3/etc/profile.d/conda.sh && conda activate lattice
  cd scripts
  echo "building the report from what finished"
  CUDA_VISIBLE_DEVICES= python part3_collect.py 2>&1 | grep "^{"
  [ -f round6_report.py ] && CUDA_VISIBLE_DEVICES= python round6_report.py 2>&1 | grep -v -i warn | tail -3
  [ -f build_report_pack.py ] && CUDA_VISIBLE_DEVICES= python build_report_pack.py 2>&1 | grep -v -i warn | tail -3
  cd ..
fi
echo "--- finished runs (round 6) ---"
for d in results/part3/biology_hy-*_n103_*; do
  [ -d $d ] || continue
  if [ -f $d/run_stats.json ]; then echo "$(basename $d): $(grep -o '"exit_code": [0-9-]*\|"wall_sec": [0-9]*' $d/run_stats.json | tr '\n' ' ')"
  else echo "$(basename $d): NOT finished (no run_stats.json)"; fi
done
ls logs/round6_*.done 2>/dev/null
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
echo "$(date '+%F %T') deadline script done"
