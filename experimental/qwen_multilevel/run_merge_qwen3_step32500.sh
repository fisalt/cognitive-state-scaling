#!/usr/bin/env bash
set -euo pipefail

cd /home/wangning/rsa2_qwen3
export HF_ENDPOINT=https://hf-mirror.com
source /home/wangning/anaconda/etc/profile.d/conda.sh
conda activate wn_rla3
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
exec > >(tee /home/wangning/rsa2_qwen3/logs_merge_qwen3_step32500.txt) 2>&1

exec python merge_qwen3_multilevel_lora.py \
  --adapter /home/wangning/rsa2_qwen3/Qwen3_4B_LastLayer_MultiLevel8_GDN_Slot128_8k_CPT/checkpoint-32500 \
  --output /home/wangning/rsa2_qwen3/eval_checkpoints/qwen3_multilevel8_slot128_step32500_merged \
  --max-shard-size 2GB
