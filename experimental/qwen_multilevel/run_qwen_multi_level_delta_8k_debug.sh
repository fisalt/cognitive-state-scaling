#!/usr/bin/env bash
set -u
cd /home/wangning/rsa2_qwen3
export HF_ENDPOINT=https://hf-mirror.com
export MULTI_DELTA_DEBUG_FINITE=1
export MULTI_DELTA_DEBUG_VERBOSE=0
source /home/wangning/anaconda/etc/profile.d/conda.sh
conda activate wn_rla3
unset http_proxy
unset https_proxy
export TOKENIZERS_PARALLELISM=false
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29653 RLALM_train_PL_qwen_CPT3_multilevel_delta.py \
  --bf16 true --tf32 true --output_dir MultiLevel4_GDN_debug \
  --model_name_or_path /home/wangning/rsa2_qwen3/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c \
  --model_max_length 8192 --multi_delta_levels 4 \
  --multi_delta_slot_sizes 64,64,64,64 --multi_delta_execution fused \
  --multi_delta_slot_group_size 16 --multi_delta_mode gated --multi_delta_bridge softmax \
  --multi_delta_backward_scale 1e-2 \
  --multi_delta_beta_init 0.1 --multi_delta_beta_max 0.9 --multi_delta_decay_scale 64.0 \
  --multi_delta_state_std 0.002 --multi_delta_residual_scale 0.1 \
  --multi_delta_cross_grad_scale 0.1 --multi_delta_control_grad_scale 0.1 \
  --multi_delta_state_grad_scale 0.1 --multi_delta_route_residual_scale 0.01 \
  --cache_dir ./ --use_flash_attn false --low_rank_training true \
  --per_device_train_batch_size 1 --gradient_accumulation_steps 1 --max_grad_norm 1.0 \
  --save_strategy no --learning_rate 2e-4 --weight_decay 0.01 --warmup_steps 1 \
  --deepspeed ds_configs/stage0.json --logging_steps 1 --logging_nan_inf_filter false \
  --debug_gradient_norms true --report_to none --max_steps 1
