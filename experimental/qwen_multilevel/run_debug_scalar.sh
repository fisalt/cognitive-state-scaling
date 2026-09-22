#!/usr/bin/env bash
set -euo pipefail
cd /home/wangning/rsa2_qwen3
source /home/wangning/anaconda/etc/profile.d/conda.sh
conda activate wn_rla3
unset http_proxy
unset https_proxy
python -u debug_scalar_grad.py
