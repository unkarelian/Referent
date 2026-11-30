#!/bin/bash
# Prepare a Colab CLI session for Stage 1 and start a job.
#   bash launch_colab.sh SESSION setup      -> folders, code, frozen bank, LoRA (hash-checked)
#   bash launch_colab.sh SESSION smoke      -> qwen + llama + LoRA on the smoke subset into /content/out_smoke2
#   bash launch_colab.sh SESSION full       -> full Stage 1 queue (gemma qwen llama + LoRA) into /content/out
set -e
SES=$1; WHAT=$2
REF=/home/aureal/Projects/Referent
SCR=/tmp/claude-1000/-home-aureal-AiLiterature/e6299d82-38e3-4abb-a2ef-49d59336d51a/scratchpad
LORA_SHA=0a217fed89ed5d2e
ssh_() { timeout 900 colab ssh -s "$SES" -- "$1" </dev/null > "$SCR/launch_ssh.txt" 2>&1; tail -5 "$SCR/launch_ssh.txt"; }
# detached launch through the kernel (never holds the runtime's single SSH slot)
bg_() { printf '%s\n' "import subprocess" "subprocess.Popen(['bash','-c',$(printf '%q' "$1")], start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)" "print('launched')" | timeout 120 colab exec -s "$SES" 2>&1 | tail -1; }
if [ "$WHAT" = setup ]; then
  ssh_ 'mkdir -p /content/ref/lora16c /content/out /content/out_smoke2 && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader'
  for f in $REF/stage1/refeng.py $REF/stage1/run_stage1.py $REF/stage1/run_all.sh $SCR/gpusmoke/items_gpusmoke.jsonl; do
    timeout 300 colab upload -s "$SES" "$f" "/content/ref/$(basename $f)" 2>&1 | tail -1 | cut -c1-100; done
  timeout 900 colab upload -s "$SES" $REF/bank/frozen/items.jsonl /content/ref/items.jsonl 2>&1 | tail -1 | cut -c1-100
  ssh_ "cd /content/ref && sha256sum items.jsonl | cut -c1-16 && python -c \"from huggingface_hub import snapshot_download; snapshot_download('Aureal/gemma-3-4b-it-roleplay-safety-lora', local_dir='/content/ref/lora16c')\" >/dev/null 2>&1; sha256sum lora16c/adapter_model.safetensors | cut -c1-16"
  echo "expected: items $(cut -c1-16 $REF/bank/BANK_SHA256), lora $LORA_SHA"
elif [ "$WHAT" = smoke ]; then
  bg_ 'cd /content/ref && ITEMS=/content/ref/items_gpusmoke.jsonl MODELS="qwen llama" MAXNEW=24 BATCH=16 OUT=/content/out_smoke2 bash run_all.sh > /content/out_smoke2/run_all.log 2>&1'
elif [ "$WHAT" = full ]; then
  bg_ 'cd /content/ref && MODELS="gemma qwen llama gemma12" BATCH=128 OUT=/content/out bash run_all.sh > /content/out/run_all.log 2>&1'
fi
