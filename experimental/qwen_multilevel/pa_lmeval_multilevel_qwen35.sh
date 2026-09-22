#!/usr/bin/env bash
set -euo pipefail

cd /home/wangning/rsa2_qwen3
export HF_ENDPOINT=https://hf-mirror.com
source /home/wangning/anaconda/etc/profile.d/conda.sh
conda activate wn_rla3
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export PYTHONPATH=/home/wangning/rsa2_qwen3:${PYTHONPATH:-}

CHECKPOINT=${CHECKPOINT:-/home/wangning/rsa2_qwen3/Qwen3.5_4B_FullAttention_MultiLevel8_GDN_Slot128_4k_CPT/checkpoint-25000}
BASE_MODEL=${BASE_MODEL:-/home/wangning/rsa2_qwen3/Qwen3.5-4B-Base}
MODEL=${MODEL:-/home/wangning/rsa2_qwen3/eval_checkpoints/qwen35_multilevel8_slot128_step25000_full}
RESULT_ROOT=${RESULT_ROOT:-/home/wangning/rsa2_qwen3/lm_eval_results/qwen35_multilevel8_slot128_step25000}
EVAL_GPU=${EVAL_GPU:-0}
MODE=${1:-arc_challenge}

mkdir -p "$RESULT_ROOT"

if [[ "$MODE" == "prepare" || "$MODE" == "all" ]]; then
  python prepare_qwen35_multilevel_auto_map.py \
    --checkpoint "$CHECKPOINT" \
    --base-model "$BASE_MODEL" \
    --output "$MODEL"
fi

if [[ "$MODE" == "prepare" ]]; then
  exit 0
fi

if [[ "$MODE" == "smoke" || "$MODE" == "all" ]]; then
  CUDA_VISIBLE_DEVICES="$EVAL_GPU" python smoke_qwen35_multilevel_auto.py \
    --model "$MODEL" --device cuda:0
fi

run_eval() {
  local tasks=$1
  local output=$2
  shift 2
  CUDA_VISIBLE_DEVICES="$EVAL_GPU" lm-eval \
    --model hf \
    --model_args "pretrained=$MODEL,trust_remote_code=True,use_cache=True,dtype=bfloat16" \
    --tasks "$tasks" \
    --device cuda:0 \
    --output_path "$RESULT_ROOT/$output" \
    "$@"
}

if [[ "$MODE" == "arc_challenge" || "$MODE" == "all" ]]; then
  arc_args=(--batch_size auto --max_batch_size 8)
  [[ -n "${LIMIT:-}" ]] && arc_args+=(--limit "$LIMIT")
  run_eval arc_challenge arc_challenge "${arc_args[@]}"
fi

if [[ "$MODE" == "mmlu" || "$MODE" == "all" ]]; then
  mmlu_args=(--batch_size auto --max_batch_size 8 --num_fewshot 5)
  [[ -n "${LIMIT:-}" ]] && mmlu_args+=(--limit "$LIMIT")
  run_eval "${MMLU_TASKS:-mmlu}" mmlu_5shot "${mmlu_args[@]}"
fi

if [[ "$MODE" == "niah8k" || "$MODE" == "all" ]]; then
  niah_args=(
    --batch_size 4
    --limit "${LIMIT:-200}"
    # `use_cache=True` is already supplied through --model_args. Repeating it
    # here makes lm-eval pass the keyword twice to GenerationMixin.generate.
    --gen_kwargs "max_gen_toks=${NIAH_MAX_GEN_TOKS:-128}"
  )
  run_eval niah_single_1,niah_single_2,niah_single_3 niah_8k \
    "${niah_args[@]}" --metadata '{"max_seq_lengths":[8192]}'
fi


if [[ "$MODE" == "niah4k" || "$MODE" == "all" ]]; then
  niah_args=(
    --batch_size 8
    --limit "${LIMIT:-200}"
    # `use_cache=True` is already supplied through --model_args. Repeating it
    # here makes lm-eval pass the keyword twice to GenerationMixin.generate.
    --gen_kwargs "max_gen_toks=${NIAH_MAX_GEN_TOKS:-128}"
  )
  run_eval niah_single_1,niah_single_2,niah_single_3 niah_4k \
    "${niah_args[@]}" --metadata '{"max_seq_lengths":[4096]}'
fi

if [[ "$MODE" != "prepare" && "$MODE" != "smoke" && \
      "$MODE" != "arc_challenge" && "$MODE" != "mmlu" && \
      "$MODE" != "niah8k" && "$MODE" != "all" ]]; then
  echo "Usage: $0 [prepare|smoke|arc_challenge|mmlu|niah8k|all]" >&2
  exit 2
fi
