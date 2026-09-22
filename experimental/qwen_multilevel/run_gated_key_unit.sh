#!/usr/bin/env bash
set -euo pipefail
cd /home/wangning/rsa2_qwen3
source /home/wangning/anaconda/etc/profile.d/conda.sh
conda activate wn_rla3
unset http_proxy
unset https_proxy
python -u test_multi_level_two_stage_delta.py \
  --mode gated --length 128 --levels 4 --slots 13 --execution unrolled
