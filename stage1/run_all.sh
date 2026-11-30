#!/bin/bash
# Stage 1 job queue on the Colab VM. Launch detached:  nohup bash /content/ref/run_all.sh > /content/out/run_all.log 2>&1 &
# Each step writes its own log; a step that fails is recorded and the queue moves on.
cd /content/ref
export OUT=${OUT:-/content/out} HF_HOME=${HF_HOME:-/content/hf}
mkdir -p $OUT
step() { echo "[$(date +%H:%M:%S)] START $*"; if python run_stage1.py "$@" > "$OUT/log_$(echo $* | tr ' /' '__').txt" 2>&1; then echo "[$(date +%H:%M:%S)] OK $*"; else echo "[$(date +%H:%M:%S)] FAILED $*"; fi; }
for m in ${MODELS:-gemma qwen llama}; do
  step probe $m
  step gen $m
  step analyze $m
done
[ -d /content/ref/lora16c ] && step gen gemma /content/ref/lora16c
echo "[$(date +%H:%M:%S)] ALL DONE"
