#!/usr/bin/env bash
set -u
cd /home/wangning/rsa2_qwen3
export HF_ENDPOINT=https://hf-mirror.com
source /home/wangning/anaconda/etc/profile.d/conda.sh
conda activate wn_rla3
unset http_proxy
unset https_proxy
export TOKENIZERS_PARALLELISM=false
torchrun --nproc_per_node=4 --master_port=29653 RLALM_train_PL_qwen_CPT3_multilevel_delta.py \
  --bf16 true --tf32 true \
  --output_dir MultiLevel4_GatedDelta_grad_debug \
  --model_name_or_path /home/wangning/rsa2_qwen3/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c \
  --model_max_length 8192 \
  --multi_delta_levels 4 --multi_delta_mode gated --multi_delta_bridge softmax \
  --multi_delta_beta_init 0.1 --multi_delta_beta_max 1.0 \
  --multi_delta_decay_init 0.01 --multi_delta_dynamic_scale 0.1 \
  --multi_delta_state_std 0.002 --multi_delta_residual_scale 0.1 \
  --multi_delta_cross_grad_scale 0.1 \
  --multi_delta_control_grad_scale 0.1 \
  --multi_delta_state_grad_scale 0.1 \
  --multi_delta_route_residual_scale 0.01 \
  --cache_dir ./ --use_flash_attn false --low_rank_training true \
  --per_device_train_batch_size 1 --gradient_accumulation_steps 1 \
  --max_grad_norm 0 --learning_rate 0 --weight_decay 0 --warmup_steps 0 \
  --save_strategy no --deepspeed ds_configs/stage0.json --logging_steps 1 \
  --logging_nan_inf_filter false --report_to none --debug_gradient_norms true \
  --max_steps 1 > multi_level4_gated_delta_grad_debug.log 2>&1
status=$?
printf 'EXIT=%s\n' "$status" >> multi_level4_gated_delta_grad_debug.log
exit "$status"
