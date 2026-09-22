#!/usr/bin/env bash
set -u
cd /home/wangning/rsa2_qwen3
export HF_ENDPOINT=https://hf-mirror.com
source /home/wangning/anaconda/etc/profile.d/conda.sh
conda activate wn_rla3
unset http_proxy
unset https_proxy
python bench_refine.py --seq-len 512 --refinements 0 --iters 3 > rsa_opt_compile.log 2>&1
status=$?
printf 'EXIT=%s\n' "$status" >> rsa_opt_compile.log
exit "$status"
