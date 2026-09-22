#!/usr/bin/env bash
set -euo pipefail
cd /home/wangning/rsa2_qwen3
export HF_ENDPOINT=https://hf-mirror.com
source /home/wangning/anaconda/etc/profile.d/conda.sh
conda activate wn_rla3
unset http_proxy
unset https_proxy

exec torchrun --nproc_per_node=8 --master_port=29726 \
  RLALM_train_PL_qwen_CPT3_multilevel_delta.py \
  --bf16 true --tf32 true \
  --output_dir MultiLevel4_TwoStageGDN_Phase3_DirectResidual_FusedOutput_qwen3_4B_8k_CPT \
  --model_name_or_path /home/wangning/rsa2_qwen3/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c \
  --model_max_length 8192 \
  --multi_delta_levels 4 --multi_delta_slot_sizes 64,64,64,64 \
  --multi_delta_execution fused --multi_delta_slot_group_size 16 \
  --multi_delta_backward_scale 1.0 --multi_delta_mode gated \
  --multi_delta_bridge softmax --multi_delta_bridge_temperature 1.0 \
  --multi_delta_beta_init 0.1 --multi_delta_beta_max 1.0 \
  --multi_delta_decay_scale 64.0 --multi_delta_decay_init 0.01 \
  --multi_delta_dynamic_scale 0.1 --multi_delta_state_std 0.002 \
  --multi_delta_residual_scale 0.1 --multi_delta_cross_grad_scale 0.1 \
  --multi_delta_control_grad_scale 1.0 --multi_delta_state_grad_scale 1.0 \
  --multi_delta_route_residual_scale 0.01 \
  --multi_delta_direct_residual true --multi_delta_fused_next_slot false \
  --cache_dir ./ --use_flash_attn false --low_rank_training true \
  --per_device_train_batch_size 1 --gradient_accumulation_steps 8 \
  --max_grad_norm 1.0 --save_strategy steps --save_steps 100 \
  --save_total_limit 5 --learning_rate 2e-4 --weight_decay 0.01 \
  --warmup_steps 10 --lr_scheduler_type cosine \
  --deepspeed ds_configs/stage0.json --logging_steps 1 \
  --logging_nan_inf_filter false --report_to none \
  --resume_from_checkpoint /home/wangning/rsa2_qwen3/MultiLevel4_TwoStageGDN_Phase3_DirectResidual_FusedOutput_qwen3_4B_8k_CPT/checkpoint-3200 \
  --max_steps 200000
