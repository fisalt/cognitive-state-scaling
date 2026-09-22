#!/usr/bin/env bash
set -euo pipefail

cd /home/wangning/rsa2_qwen3
export HF_ENDPOINT=https://hf-mirror.com
source /home/wangning/anaconda/etc/profile.d/conda.sh
conda activate wn_rla3
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export PYTHONPATH=/home/wangning/rsa2_qwen3:${PYTHONPATH:-}

# The 32K run continued from this already-merged step-46500 model.  It must be
# the merge base; using vanilla Qwen3 here would discard all earlier LoRA work.
BASE_MODEL=${BASE_MODEL:-/home/wangning/rsa2_qwen3/eval_checkpoints/qwen3_multilevel8_slot128_step46500_merged}
ADAPTER=${ADAPTER:-/home/wangning/rsa2_qwen3/Qwen3_4B_LastLayer_MultiLevel8_GDN_Slot128_32k_Stage3_Merged46500_CPT/checkpoint-2700}
MERGED=${MERGED:-/home/wangning/rsa2_qwen3/eval_checkpoints/qwen3_multilevel8_slot128_32k_step2700_merged}
RESULT_ROOT=${RESULT_ROOT:-/home/wangning/rsa2_qwen3/lm_eval_results/qwen3_multilevel8_slot128_32k_step2700}
EVAL_GPU=${EVAL_GPU:-0}
MODE=${1:-all}

mkdir -p "$(dirname "$MERGED")" "$RESULT_ROOT"

if [[ ! -f "$MERGED/merge_manifest.json" ]]; then
  python merge_qwen3_multilevel_lora.py \
    --base-model "$BASE_MODEL" \
    --adapter "$ADAPTER" \
    --output "$MERGED"
else
  echo "Reusing merged checkpoint: $MERGED"
fi

# Package auto_map and the custom entry point so lm-eval can load the model
# directly through AutoModelForCausalLM(trust_remote_code=True).
python prepare_qwen3_multilevel_auto_map.py --model-dir "$MERGED"

if [[ "$MODE" == "merge" ]]; then
  exit 0
fi

run_smoke() {
  CUDA_VISIBLE_DEVICES="$EVAL_GPU" python smoke_qwen3_multilevel_merged.py \
    --model "$MERGED"
}

run_arc_challenge() {
  local extra_args=()
  [[ -n "${ARC_LIMIT:-}" ]] && extra_args+=(--limit "$ARC_LIMIT")
  CUDA_VISIBLE_DEVICES="$EVAL_GPU" lm-eval \
    --model hf \
    --tasks arc_challenge \
    --model_args "pretrained=$MERGED,trust_remote_code=True,use_cache=True" \
    --device cuda:0 \
    --batch_size 24 \
    --output_path "$RESULT_ROOT/arc_challenge.json" \
    "${extra_args[@]}"
}

run_arc_easy() {
  CUDA_VISIBLE_DEVICES="$EVAL_GPU" lm-eval \
    --model hf \
    --tasks arc_easy \
    --model_args "pretrained=$MERGED,trust_remote_code=True,use_cache=True" \
    --device cuda:0 \
    --batch_size 80 \
    --output_path "$RESULT_ROOT/arc_easy.json"
}

run_commonsense() {
  CUDA_VISIBLE_DEVICES="$EVAL_GPU" lm-eval \
    --model hf \
    --tasks piqa,winogrande,hellaswag \
    --model_args "pretrained=$MERGED,trust_remote_code=True,use_cache=True" \
    --device cuda:0 \
    --batch_size auto \
    --output_path "$RESULT_ROOT/commonsense.json" \
    --log_samples
}

run_mmlu() {
  CUDA_VISIBLE_DEVICES="$EVAL_GPU" lm-eval \
    --model hf \
    --tasks mmlu \
    --model_args "pretrained=$MERGED,trust_remote_code=True,use_cache=True" \
    --device cuda:0 \
    --batch_size 8 \
    --num_fewshot 5 \
    --output_path "$RESULT_ROOT/mmlu_5shot.json"
}

run_niah16k() {
  CUDA_VISIBLE_DEVICES="$EVAL_GPU" lm-eval \
    --model hf \
    --tasks niah_single_1,niah_single_2,niah_single_3 \
    --model_args "pretrained=$MERGED,trust_remote_code=True,use_cache=True,max_length=32768" \
    --metadata '{"max_seq_lengths": [16384]}' \
    --device cuda:0 \
    --batch_size 2 \
    --limit "${NIAH_LIMIT:-200}" \
    --output_path "$RESULT_ROOT/niah_single16k.json"
}

run_niah32k() {
  CUDA_VISIBLE_DEVICES="$EVAL_GPU" lm-eval \
    --model hf \
    --tasks niah_single_1,niah_single_2,niah_single_3 \
    --model_args "pretrained=$MERGED,trust_remote_code=True,use_cache=True,max_length=32768" \
    --metadata '{"max_seq_lengths": [32768]}' \
    --device cuda:0 \
    --batch_size 1 \
    --limit "${NIAH_LIMIT:-200}" \
    --output_path "$RESULT_ROOT/niah_single32k.json"
}

case "$MODE" in
  smoke) run_smoke ;;
  arc_challenge) run_arc_challenge ;;
  arc_easy) run_arc_easy ;;
  commonsense) run_commonsense ;;
  mmlu) run_mmlu ;;
  niah16k) run_niah16k ;;
  niah32k) run_niah32k ;;
  all)
    run_smoke
    run_arc_challenge
    run_arc_easy
    run_commonsense
    run_mmlu
    run_niah16k
    run_niah32k
    ;;
  *)
    echo "Unknown mode: $MODE" >&2
    echo "Usage: $0 [merge|smoke|arc_challenge|arc_easy|commonsense|mmlu|niah16k|niah32k|all]" >&2
    exit 2
    ;;
esac
