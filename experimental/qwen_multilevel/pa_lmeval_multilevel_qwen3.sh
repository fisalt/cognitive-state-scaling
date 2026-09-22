#!/usr/bin/env bash
set -euo pipefail

cd /home/wangning/rsa2_qwen3
export HF_ENDPOINT=https://hf-mirror.com
source /home/wangning/anaconda/etc/profile.d/conda.sh
conda activate wn_rla3
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export PYTHONPATH=/home/wangning/rsa2_qwen3:${PYTHONPATH:-}

ADAPTER=${ADAPTER:-/home/wangning/rsa2_qwen3/Qwen3_4B_LastLayer_MultiLevel8_GDN_Slot128_8k_CPT/checkpoint-23000}
MERGED=${MERGED:-/home/wangning/rsa2_qwen3/eval_checkpoints/qwen3_multilevel8_slot128_step23000_merged}
RESULT_ROOT=${RESULT_ROOT:-/home/wangning/rsa2_qwen3/lm_eval_results/qwen3_multilevel8_slot128_step23000}
EVAL_GPU=${EVAL_GPU:-0}
NIAH4K_BATCH=${NIAH4K_BATCH:-8}
NIAH8K_BATCH=${NIAH8K_BATCH:-4}
MODE=${1:-all}

mkdir -p "$(dirname "$MERGED")" "$RESULT_ROOT"

if [[ "$MODE" == merge || "$MODE" == all ]]; then
  if [[ -f "$MERGED/merge_manifest.json" ]]; then
    echo "Reusing merged checkpoint: $MERGED"
  else
    python merge_qwen3_multilevel_lora.py \
      --adapter "$ADAPTER" \
      --output "$MERGED"
  fi
fi

if [[ "$MODE" == smoke || "$MODE" == all ]]; then
  CUDA_VISIBLE_DEVICES="$EVAL_GPU" python smoke_qwen3_multilevel_merged.py \
    --model "$MERGED"
fi

if [[ "$MODE" == mmlu || "$MODE" == all ]]; then
  CUDA_VISIBLE_DEVICES="$EVAL_GPU" python eval_qwen3_multilevel_lm_eval.py \
    --model "$MERGED" \
    --tasks mmlu \
    --num-fewshot 5 \
    --batch-size auto \
    --max-batch-size 8 \
    --output "$RESULT_ROOT/mmlu_5shot.json"
fi

if [[ "$MODE" == niah4k || "$MODE" == all ]]; then
  CUDA_VISIBLE_DEVICES="$EVAL_GPU" python eval_qwen3_multilevel_lm_eval.py \
    --model "$MERGED" \
    --tasks niah_single_1,niah_single_2,niah_single_3 \
    --max-seq-lengths 4096 \
    --max-length 32768 \
    --batch-size "$NIAH4K_BATCH" \
    --limit 200 \
    --output "$RESULT_ROOT/niah_single_4k_limit200.json"
fi

if [[ "$MODE" == niah8k || "$MODE" == all ]]; then
  CUDA_VISIBLE_DEVICES="$EVAL_GPU" python eval_qwen3_multilevel_lm_eval.py \
    --model "$MERGED" \
    --tasks niah_single_1,niah_single_2,niah_single_3 \
    --max-seq-lengths 8192 \
    --max-length 32768 \
    --batch-size "$NIAH8K_BATCH" \
    --limit 200 \
    --output "$RESULT_ROOT/niah_single_8k_limit200.json"
fi


if [[ "$MODE" == arc_challenge || "$MODE" == all ]]; then
  CUDA_VISIBLE_DEVICES="$EVAL_GPU" python eval_qwen3_multilevel_lm_eval.py \
    --model "$MERGED" \
    --tasks arc_challenge \
    --max-length 32768 \
    --batch-size 24 \
    --output "$RESULT_ROOT/niah_single_8k_limit200.json"
fi