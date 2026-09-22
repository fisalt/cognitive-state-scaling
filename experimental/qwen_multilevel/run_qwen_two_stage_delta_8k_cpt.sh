#!/usr/bin/env bash
set -u
cd /home/wangning/rsa2_qwen3
export HF_ENDPOINT=https://hf-mirror.com
source /home/wangning/anaconda/etc/profile.d/conda.sh
conda activate wn_rla3
unset http_proxy
unset https_proxy
export TOKENIZERS_PARALLELISM=false
torchrun --nproc_per_node=4 --master_port=29642 RLALM_train_PL_qwen_CPT3.py \
  --bf16 true \
  --tf32 true \
  --output_dir TwoStage_GatedDelta_qwen3_4B_8k_CPT \
  --model_name_or_path /home/wangning/rsa2_qwen3/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c \
  --model_max_length 8192 \
  --two_stage_delta_mode gated \
  --two_stage_delta_bridge softmax \
  --two_stage_delta_bridge_temperature 1.0 \
  --two_stage_delta_beta_init 0.1 \
  --two_stage_delta_beta_max 1.0 \
  --two_stage_delta_decay_init 0.01 \
  --two_stage_delta_dynamic_scale 0.1 \
  --two_stage_delta_state_std 0.002 \
  --cache_dir ./ \
  --use_flash_attn false \
  --low_rank_training true \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 4 \
  --max_grad_norm 1.0 \
  --save_strategy steps \
  --save_steps 100 \
  --save_total_limit 5 \
  --learning_rate 2e-4 \
  --weight_decay 0.01 \
  --warmup_steps 100 \
  --lr_scheduler_type cosine \
  --deepspeed ds_configs/stage0.json \
  --logging_steps 1 \
  --logging_nan_inf_filter false \
  --report_to none \
  --max_steps 200000 > two_stage_gated_delta_qwen3_4B_8k_cpt.log 2>&1
status=$?
printf 'EXIT=%s\n' "$status" >> two_stage_gated_delta_qwen3_4B_8k_cpt.log
exit "$status"
