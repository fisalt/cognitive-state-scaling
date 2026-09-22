#!/usr/bin/env bash
set -euo pipefail

source /home/wangning/anaconda/etc/profile.d/conda.sh
conda activate wn_rla3
unset http_proxy https_proxy
export TRITON_CACHE_DIR=/tmp/learned_prefix_triton_cache_0901b
cd /home/wangning/rsa2_qwen3
CUDA_VISIBLE_DEVICES=0 python -u test_learned_prefix_state.py --levels 4 --slots 64
CUDA_VISIBLE_DEVICES=0 python -u test_learned_prefix_state.py --levels 16 --slots 128
