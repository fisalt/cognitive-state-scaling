#!/usr/bin/env bash
set -euo pipefail

cd /home/wangning/rsa2_qwen3
export HF_ENDPOINT=https://hf-mirror.com
source /home/wangning/anaconda/etc/profile.d/conda.sh
conda activate wn_rla3
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export PYTHONPATH=/home/wangning/rsa2_qwen3:${PYTHONPATH:-}
export PYTORCH_ALLOC_CONF=expandable_segments:True
# DeepSpeed CPUAdam was built against GLIBCXX_3.4.30, while wn_rla3 ships
# libstdc++.so.6.0.29. The host library is ABI-compatible and provides 3.4.30.
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}

MODEL_PATH=${MODEL_PATH:-/home/wangning/rsa2_qwen3/eval_checkpoints/qwen3_multilevel8_slot128_step46500_merged}
OUTPUT_DIR=${OUTPUT_DIR:-Qwen3_4B_LastLayer_MultiLevel8_GDN_Slot128_32k_Stage3_Merged46500_CPT}
MASTER_PORT_32K=${MASTER_PORT_32K:-29739}

exec torchrun --nproc_per_node=8 --master_port="$MASTER_PORT_32K" \
  RLALM_train_PL_qwen_CPT3_multilevel_delta.py \
  --bf16 true \
  --tf32 true \
  --output_dir "$OUTPUT_DIR" \
  --model_name_or_path "$MODEL_PATH" \
  --model_max_length 32768 \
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
  --use_flash_attn true \
  --fuse_cross_entropy false \
  --fused_cross_entropy_chunks 32 \
  --low_rank_training true \
  --reset_multi_delta_on_load false \
  --defer_zero3_model_init true \
  --gradient_checkpointing true \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 2 \
  --max_grad_norm 0.2 \
  --save_strategy steps \
  --save_steps 100 \
  --save_total_limit 5 \
  --learning_rate 1.745e-4 \
  --weight_decay 0.01 \
  --warmup_steps 1 \
  --lr_scheduler_type cosine \
  --deepspeed ds_configs/stage3.json \
  --logging_steps 1 \
  --logging_nan_inf_filter false \
  --report_to none \
  --ignore_data_skip true \
  --max_steps 200000
