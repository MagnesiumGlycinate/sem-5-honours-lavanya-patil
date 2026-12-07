#!/bin/bash
# Start a Qwen3.5-4B vLLM server on one GPU, detached. Usage: start_vllm.sh <gpu> <log> [port=8000]
# writes logs/vllm_server_<port>.pid (and logs/vllm_server.pid for port 8000, as before)
cd /scratch2/lavanya.patil/lattice_trees
source env.sh
CUDA_VISIBLE_DEVICES=$1 setsid nohup /scratch2/lavanya.patil/.conda/envs/vllm-lattice/bin/vllm serve Qwen/Qwen3.5-4B \
  --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --host 127.0.0.1 --port ${3:-8000} \
  --gpu-memory-utilization 0.85 --max-model-len 32768 \
  --default-chat-template-kwargs '{"enable_thinking": false}' --limit-mm-per-prompt '{"image":0,"video":0}' \
  --max-num-seqs 64 --max-num-batched-tokens 4096 --seed 0 > $2 2>&1 < /dev/null &
PID=$!
echo $PID > logs/vllm_server_${3:-8000}.pid
[ "${3:-8000}" = 8000 ] && echo $PID > logs/vllm_server.pid
echo "vLLM pid $PID on GPU $1, port ${3:-8000}, log $2"
