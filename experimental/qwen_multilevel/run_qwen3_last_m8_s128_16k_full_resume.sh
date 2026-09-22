#!/usr/bin/env bash
set -euo pipefail

cd /home/wangning/rsa2_qwen3
export HF_ENDPOINT=https://hf-mirror.com
source /home/wangning/anaconda/etc/profile.d/conda.sh
conda activate wn_rla3
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export PYTHONPATH=/home/wangning/rsa2_qwen3:${PYTHONPATH:-}
export PYTORCH_ALLOC_CONF=expandable_segments:True

BASE_MODEL=/home/wangning/rsa2_qwen3/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c
RESUME_CHECKPOINT=/home/wangning/rsa2_qwen3/Qwen3_4B_LastLayer_MultiLevel8_GDN_Slot128_8k_CPT/checkpoint-32500
OUTPUT_DIR=${OUTPUT_DIR:-Qwen3_4B_LastLayer_MultiLevel8_GDN_Slot128_16k_FullResume32500_CPT}
MASTER_PORT_16K=${MASTER_PORT_16K:-29739}

exec torchrun --nproc_per_node=8 --master_port="$MASTER_PORT_16K" \
  RLALM_train_PL_qwen_CPT3_multilevel_delta.py \
  --bf16 true \
  --tf32 true \
  --output_dir "$OUTPUT_DIR" \
  --model_name_or_path "$BASE_MODEL" \
  --model_max_length 16384 \
  --multi_delta_replace_layers=-1 \
  --multi_delta_levels 8 \
  --multi_delta_slot_sizes 128,128,128,128,128,128,128,128 \
  --multi_delta_execution fused \
  --multi_delta_activation_checkpointing true \
  --multi_delta_backward_scale 1.0 \
  --multi_delta_mode gated \
  --multi_delta_bridge softmax \
  --multi_delta_bridge_temperature 1.0 \
  --multi_delta_beta_init 0.1 \
  --multi_delta_beta_max 1.0 \
  --multi_delta_decay_scale 64.0 \
  --multi_delta_decay_init 0.01 \
  --multi_delta_dynamic_scale 0.1 \
  --multi_delta_state_std 0.002 \
  --multi_delta_residual_scale 0.1 \
  --multi_delta_cross_grad_scale 0.1 \
  --multi_delta_control_grad_scale 1.0 \
  --multi_delta_state_grad_scale 1.0 \
  --multi_delta_route_residual_scale 0.01 \
  --multi_delta_direct_residual true \
  --cache_dir ./ \
  --use_flash_attn false \
  --fuse_cross_entropy false \
  --low_rank_training true \
  --gradient_checkpointing true \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 4 \
  --max_grad_norm 0.2 \
  --save_strategy steps \
  --save_steps 100 \
  --save_total_limit 5 \
  --learning_rate 2e-4 \
  --weight_decay 0.01 \
  --warmup_steps 10 \
  --lr_scheduler_type cosine \
  --deepspeed ds_configs/stage0.json \
  --logging_steps 1 \
  --logging_nan_inf_filter false \
  --report_to none \
  --ignore_data_skip true \
  --resume_from_checkpoint "$RESUME_CHECKPOINT" \
  --max_steps 200000
