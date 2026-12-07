#!/bin/bash
# Hard stop for round 5 at 10:00 (Dec 7): stop our round-5 pipelines, their run.py / describe / embedding children and our two
# vLLM servers (pids from logs/round5_*.pid and logs/vllm_server_800{0,1}.pid, each checked against its command line), then
# write what finished to logs/round5_deadline.log. Usage: setsid nohup bash scripts/round5_deadline.sh > logs/round5_deadline.log 2>&1 < /dev/null &
cd /scratch2/lavanya.patil/lattice_trees
target=$(date -d '2026-12-07 10:00' +%s); now=$(date +%s)
echo "$(date '+%F %T') armed; firing at $(date -d @$target '+%F %T')"
[ $target -gt $now ] && sleep $((target - now))
echo "$(date '+%F %T') 10:00 deadline"
for w in H R; do
  f=logs/round5_$w.pid; [ -f $f ] || continue; p=$(cat $f)
  if ps -o args= -p $p 2>/dev/null | grep -q run_round5_gpu.sh; then
    echo "stopping pipeline $w (process group $p) and its children"; kill -TERM -- -$p 2>/dev/null
  else echo "pipeline $w not running"; fi
done
for port in 8000 8001; do
  f=logs/vllm_server_$port.pid; [ -f $f ] || continue; p=$(cat $f)
  if ps -o args= -p $p 2>/dev/null | grep -q 'vllm serve'; then echo "stopping our vLLM server pid $p (port $port)"; kill $p
  else echo "vLLM server on port $port not running"; fi
done
sleep 30
echo "--- finished runs (round 5) ---"
for d in results/part3/theoremqa_theorems_{h,r}_n76_*_{H,R} results/part3/theoremqa_theorems_g-cen_n76_*_Gcen2; do
  [ -d $d ] || continue
  if [ -f $d/run_stats.json ]; then echo "$(basename $d): $(grep -o '"exit_code": [0-9-]*\|"wall_sec": [0-9]*' $d/run_stats.json | tr '\n' ' ')"
  else echo "$(basename $d): NOT finished (no run_stats.json)"; fi
done
ls logs/round5_*.done 2>/dev/null; grep -h 'ALL DONE' logs/round5_H.log logs/round5_R.log
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
echo "$(date '+%F %T') deadline script done"
