#!/bin/bash
# MODEL_PATH="MQVAx2_noSW/checkpoint-5400"

MODEL_PATH="RLA__4bookk__ok_add_maxoki__qoksigmoid_addq__no_split_v_l24_d2048_mlpd6144__hasout_gate__shortconv4__4levels___hasresidualkvz_gla__norelation_nothreshold_1e3B/rrr19000"
MODEL_PATH="/home/wangning/158/wangning/models/Qwen/models--Qwen--Qwen2.5-7B/snapshots/d149729398750b98c0af14eb82c78cfe92750796"

CUDA_D=0
export HF_ENDPOINT=https://hf-mirror.com

export PYTHONPATH=/home/wangning/rsa2_qwen3:$PYTHONPATH

export HF_HOME=/home/wangning/Recurrent_LM
CUDA_VISIBLE_DEVICES=$CUDA_D  lm-eval \
    --model hf \
    --tasks arc_challenge \
    --model_args pretrained=$MODEL_PATH,trust_remote_code=True,use_cache=True \
    --device cuda:0 \
    --batch_size 24 \
    --output_path output/test \
    --log_samples

CUDA_VISIBLE_DEVICES=$CUDA_D  lm-eval \
    --model hf \
    --tasks arc_easy \
    --model_args pretrained=$MODEL_PATH,trust_remote_code=True,use_cache=True \
    --device cuda:0 \
    --batch_size 80 \
    --output_path output/test \
    --log_samples


CUDA_VISIBLE_DEVICES=$CUDA_D  lm-eval \
    --model hf \
    --tasks piqa,winogrande,hellaswag \
    --model_args pretrained=$MODEL_PATH,trust_remote_code=True,use_cache=True \
    --device cuda:0 \
    --batch_size auto \
    --output_path output/test \
    --log_samples

CUDA_VISIBLE_DEVICES=$CUDA_D  lm-eval \
    --model hf \
    --tasks mmlu \
    --model_args pretrained=$MODEL_PATH,trust_remote_code=True,use_cache=True \
    --device cuda:0 \
    --batch_size auto \
    --num_fewshot 5 \
    --output_path output/test 

# CUDA_VISIBLE_DEVICES=$CUDA_D  lm-eval \
#     --model hf \
#     --tasks triviaqa \
#     --model_args pretrained=$MODEL_PATH,trust_remote_code=True,use_cache=True \
#     --device cuda:0 \
#     --limit 640 \
#     --batch_size 16 \
#     --num_fewshot 5 \
#     --output_path output/test \
#     --log_samples

CUDA_VISIBLE_DEVICES=$CUDA_D lm-eval \
    --model hf \
    --tasks niah_single_1,niah_single_2,niah_single_3 \
    --model_args pretrained=$MODEL_PATH,trust_remote_code=True,use_cache=True,max_length=32768 \
    --metadata '{"max_seq_lengths": [8192]}' \
    --device cuda:0 \
    --batch_size 4 \
    --limit 200 \
    --output_path output/ruler_test \
    --log_samples

CUDA_VISIBLE_DEVICES=$CUDA_D lm-eval \
    --model hf \
    --tasks niah_single_1,niah_single_2,niah_single_3 \
    --model_args pretrained=$MODEL_PATH,trust_remote_code=True,use_cache=True,max_length=32768 \
    --metadata '{"max_seq_lengths": [4096]}' \
    --device cuda:0 \
    --batch_size 8 \
    --limit 200 \
    --output_path output/ruler_test \
    --log_samples
# CUDA_VISIBLE_DEVICES=$CUDA_D  lm-eval \
#     --model hf \
#     --tasks swde \
#     --model_args pretrained=$MODEL_PATH,trust_remote_code=True,use_cache=True \
#     --device cuda:0 \
#     --batch_size auto \
#     --output_path output/test \
#     --log_samples


    