#!/usr/bin/env bash
set -euo pipefail

cd /home/wangning/rsa2_qwen3
export HF_ENDPOINT=https://hf-mirror.com
source /home/wangning/anaconda/etc/profile.d/conda.sh
conda activate wn_rla3
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export PYTHONPATH=/home/wangning/rsa2_qwen3:${PYTHONPATH:-}

# ADAPTER=${ADAPTER:-/home/wangning/rsa2_qwen3/Qwen3_4B_LastLayer_MultiLevel8_GDN_Slot128_8k_CPT/checkpoint-23000}
ADAPTER=${ADAPTER:-/home/wangning/rsa2_qwen3/Qwen3_4B_LastLayer_MultiLevel8_GDN_Slot128_16k_FullResume32500_CPT/checkpoint-35600}
MERGED=${MERGED:-/home/wangning/rsa2_qwen3/eval_checkpoints/qwen3_multilevel8_slot128_16k_step35600_merged}
# MERGED=${MERGED:-/home/wangning/rsa2_qwen3/eval_checkpoints/qwen3_multilevel8_slot128_step23000_merged}
# RESULT_ROOT=${RESULT_ROOT:-/home/wangning/rsa2_qwen3/lm_eval_results/qwen3_multilevel8_slot128_step23000}
RESULT_ROOT=${RESULT_ROOT:-/home/wangning/rsa2_qwen3/lm_eval_results/qwen3_multilevel8_slot128_16k_step35600}
EVAL_GPU=${EVAL_GPU:-0}
CUDA_D=${EVAL_GPU:-0}
MODE=${1:-all}

mkdir -p "$(dirname "$MERGED")" "$RESULT_ROOT"

if [[ "$MODE" == "merge" || "$MODE" == "all" ]]; then
  if [[ -f "$MERGED/merge_manifest.json" ]]; then
    echo "Reusing merged checkpoint: $MERGED"
  else
    python merge_qwen3_multilevel_lora.py \
      --adapter "$ADAPTER" \
      --output "$MERGED"
  fi
fi

# Make config.json and the custom model entry point self-contained. This also
# fixes checkpoints merged before auto_map packaging was added.
python prepare_qwen3_multilevel_auto_map.py --model-dir "$MERGED"

if [[ "$MODE" == "merge" ]]; then
  exit 0
fi

if [[ "$MODE" == "smoke" || "$MODE" == "all" ]]; then
  CUDA_VISIBLE_DEVICES="$EVAL_GPU" python smoke_qwen3_multilevel_merged.py \
    --model "$MERGED"
fi

# if [[ "$MODE" == "arc_challenge" || "$MODE" == "all" ]]; then
#   extra_args=()
#   if [[ -n "${ARC_LIMIT:-}" ]]; then
#     extra_args+=(--limit "$ARC_LIMIT")
#   fi

#   CUDA_VISIBLE_DEVICES="$EVAL_GPU" lm-eval \
#     --model hf \
#     --model_args "pretrained=$MERGED,trust_remote_code=True" \
#     --tasks arc_challenge \
#     --device cuda:0 \
#     --batch_size auto \
#     --max_batch_size 24 \
#     --output_path "$RESULT_ROOT/arc_challenge" \
#     "${extra_args[@]}"
# fi

# if [[ "$MODE" != "merge" && "$MODE" != "smoke" && \
#       "$MODE" != "arc_challenge" && "$MODE" != "all" ]]; then
#   echo "Unknown mode: $MODE" >&2
#   echo "Usage: $0 [arc_challenge|smoke|merge|all]" >&2
#   exit 2
# fi
# BASELINE="/home/wangning/rsa2_qwen3/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c"
# MERGED=$BASELINE
CUDA_VISIBLE_DEVICES=$CUDA_D  lm-eval \
  --model hf \
  --tasks arc_challenge \
  --model_args pretrained=$MERGED,trust_remote_code=True,use_cache=True \
  --device cuda:0 \
  --batch_size 24 \
  --output_path "$RESULT_ROOT/arc_challenge.json"

CUDA_VISIBLE_DEVICES=$CUDA_D  lm-eval \
  --model hf \
  --tasks arc_easy \
  --model_args pretrained=$MERGED,trust_remote_code=True,use_cache=True \
  --device cuda:0 \
  --batch_size 80 \
  --output_path "$RESULT_ROOT/arc_easy.json"

CUDA_VISIBLE_DEVICES=$CUDA_D  lm-eval \
  --model hf \
  --tasks piqa,winogrande,hellaswag \
  --model_args pretrained=$MERGED,trust_remote_code=True,use_cache=True \
  --device cuda:0 \
  --batch_size auto \
  --output_path "$RESULT_ROOT/piqa.json" \
  --log_samples

CUDA_VISIBLE_DEVICES=$CUDA_D  lm-eval \
  --model hf \
  --tasks mmlu \
  --model_args pretrained=$MERGED,trust_remote_code=True,use_cache=True \
  --device cuda:0 \
  --batch_size 8 \
  --num_fewshot 5 \
  --output_path "$RESULT_ROOT/mmlu_5shot2.json"

CUDA_VISIBLE_DEVICES=$CUDA_D  lm-eval \
  --model hf \
  --tasks niah_single_1,niah_single_2,niah_single_3 \
  --model_args pretrained=$MERGED,trust_remote_code=True,use_cache=True,max_length=32768 \
  --metadata '{"max_seq_lengths": [16384]}' \
  --device cuda:0 \
  --batch_size 2 \
  --limit 200 \
  --output_path "$RESULT_ROOT/niah_single8k.json"


CUDA_VISIBLE_DEVICES=$CUDA_D  lm-eval \
  --model hf \
  --tasks niah_single_1,niah_single_2,niah_single_3 \
  --model_args pretrained=$MERGED,trust_remote_code=True,use_cache=True,max_length=32768 \
  --metadata '{"max_seq_lengths": [32768]}' \
  --device cuda:0 \
  --batch_size 1 \
  --limit 200 \
  --output_path "$RESULT_ROOT/niah_single32k.json"

