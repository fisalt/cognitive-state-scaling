#!/bin/bash
# STEPS=5400
# STEPS=17800
# STEPS=59400
# STEPS=10600
# STEPS=37400
# STEPS=6000
STEPS=13200
# STEPS=8000
LEN=65536
CUDA_D=0
export HF_ENDPOINT=https://hf-mirror.com

MODEL_PATH="RLA__qwen2e5_7B__book3__nometala3__8k__flashattn_splitkv_from9600steps/checkpoint-$STEPS"
MODEL_PATH="RLA__qwen2e5_7B__book3__nometala3__8k__nometala3_splitkvno2/checkpoint-$STEPS"
MODEL_PATH="RLA__qwen2e5_7B__book3__nometala3__8k__flashattn_splitkv_from9600steps_new/checkpoint-$STEPS"
MODEL_PATH="RLA__qwen2e5_7B__book3__nometala3__8k__flashattn_splitkv_from9600steps_new/checkpoint-$STEPS"
MODEL_PATH="RLA__qwen2e5_7B__book3__nometala3__8k__hasresidual_useq_kvz_gla_hasrelation/checkpoint-$STEPS"
MODEL_PATH="RLA__qwen2e5_7B__book3__nometala3__8k__nometala3_splitkvzzz_sparse_reading/checkpoint-$STEPS"
# MODEL_PATH="RLA__qwen2e5_7B__book3__nometala3__8k__hasresidual_useq_kvz_gla_norelation_nothreshold/checkpoint-$STEPS"
MODEL_PATH="RLA__qwen2e5_3B__book3__nometala3__8k__hasresidual_useq_kvz_gla__norelation_nothreshold/checkpoint-$STEPS"
MODEL_PATH="RLA__qwen2e5_7B__book3__nometala3__8k__hasresidual_useq_kvz_gla_norelation_nothreshold/checkpoint-$STEPS"
MODEL_PATH="RLA__qwen2e5_7B__book3__nometala3__8k__hasresidual_useq_kvz_gla_norelation_nothreshold/rrr$STEPS"
MODEL_PATH="RLA__qwen2e5_3B__book3__nometala3__8k__hasresidual_useq_kvz_gla__norelation_nothreshold/rrr$STEPS"
MODEL_PATH="RLA__qwen2e5_7B__book3__nometala3__8k__hasresidual_useq_kvz_gla_norelation_nothreshold_cc88/checkpoint-$STEPS"
MODEL_PATH="RLA__qwen2e5_3B__book3__nometala3__8k__hasresidual_useq_kvz_gla__norelation_hasthresholdcc_normkvz/rrr$STEPS"
# MODEL_PATH="RLA__qwen2e5_3B__book3__nometala3__8k__hasresidual_useq_kvz_gla__norelation_nothresholdcc_test/rrr$STEPS"
# MODEL_PATH="RLA__qwen2e5_7B__book3__nometala3__8k__hasresidual_useq_kvz_gla_norelation_nothreshold_cc88_cc96/rrr$STEPS"
# MODEL_PATH="RLA__qwen2e5_7B__book3__nometala3__8k__hasresidual_useq_kvz_gla_norelation_hasthreshold_normzz/rrr$STEPS"
# MODEL_PATH="RLA__qwen2e5_7B__book3__nometala3__8k__flashattn_splitkv_from9600steps_newc/checkpoint-$STEPS"
MODEL_PATH="RLA__qwen2e5_7B__book3__nometala3__8k__hasresidual_useq_kvz_gla_norelation_nothreshold_cc88_cc96/checkpoint-$STEPS"
MODEL_PATH="RLA__qwen2e5_7B__book3__nometala3__8k__hasresidual_useq_kvz_gla_norelation_nothreshold_cc88_cc96_decay64/checkpoint-$STEPS"
MODEL_PATH="RLA__qwen2e5_7B__book3__nometala3__8k__hasresidual_useq_kvz_gla__norelation_nothresholdz_hasmetala_fromc96_rrr7600/checkpoint-$STEPS"
# MODEL_PATH="RLA__qwen2e5_7B__book3__nometala3__8k__hasresidual_useq_kvz_gla_norelation_nothresholdz_hasmetala/checkpoint-$STEPS"
# MODEL_PATH="RLA__qwen2e5_7B__book3__nometala3__8k__hasresidual_useq_kvz_gla__hasthresholdgelu__hasrelation_oneqokr_zz/checkpoint-$STEPS"
MODEL_PATH="RLA__qwen2e5_7B__book3__nometala3__8k__hasresidual_useq_kvz_gla__hasthresholdgelu__hasrelation_oneqokrgla_zz/checkpoint-$STEPS"
MODEL_PATH="RLA__qwen2e5_7B__book3__nometala3__8k__hasresidual_useq_kvz_gla__norelation_nothresholdz_hasmetala_qwdelta_fromc96_rrr7600/rrr$STEPS"
MODEL_PATH="RLA__qwen2e5_7B__book3__nometala3__8k__hasresidual_useq_kvz_gla__norelation_nothresholdz2k_qkvup/checkpoint-$STEPS"
MODEL_PATH="RLA__qwen2e5_7B__book3__nometala3__8k__hasresidual_useq_kvz_gla__norelation_nothresholdz2k_qkvup/rrr$STEPS"
MODEL_PATH="RLA__qwen2e5_7B__book3__nometala3__8k__hasresidual_useq_kvz_gla__norelation_nothresholdz2k_qkvupc56/rrr$STEPS"
# MODEL_PATH="RLA__qwen2e5_7B__book3__nometala3__8k__hasresidual_useq_kvz_gla__norelation_nothresholdz2k_qkvupc56/checkpoint-$STEPS"
# MODEL_PATH="RLA__qwen2e5_7B__book3__nometala3__8k__hasresidual_useq_kvz_gla__norelation_nothresholdz2k_qkvupc56/checkpoint-$STEPS"
# MODEL_PATH="RLA__qwen2e5_7B__book3__nometala3__8k__hasresidual_useq_kvz_gla_norelation_nothresholdz_hasmetala_LAdeltaruleck_hz/checkpoint-$STEPS"
# MODEL_PATH="RLA__qwen2e5_7B__book3__nometala3__8k__hasresidual_useq_kvz_gla__norelation_nothresholdz__halfdeltar/checkpoint-$STEPS"
# MODEL_PATH="RLA__qwen2e5_7B__book3__nometala3__8k__hasresidual_useq_kvz_gla__norelation_nothresholdz__halfdeltarc/checkpoint-$STEPS"
# MODEL_PATH="RLA__qwen2e5_7B__book3__nometala3__8k__hasresidual_useq_kvz_gla_norelation_nothresholdz_halfdeltar_sigmiod/checkpoint-$STEPS"
MODEL_PATH="RLA__qwen2e5_7B__book4__8k__useq_kvz_RSA_distill/checkpoint-$STEPS"
MODEL_PATH="RLA__qwen2e5_7B__book4__8k__useq_kvz_RSA_distill_fromnorelation_nothreshold_cc88_cc96/checkpoint-$STEPS"
MODEL_PATH="RLA__qwen2e5_3B__book4__8k__useq_kvz_RSA_distill/checkpoint-$STEPS"
MODEL_PATH="diffusionLM_Llama3e1_onlyforwardz/rrr$STEPS"
MODEL_PATH="diffusionLM_Llama3e1_onlyforwardz/checkpoint-$STEPS"
cd $MODEL_PATH
# cd $MODEL_PATH/global_step$STEPS
# 创建Python脚本
# python zero_to_fp32.py . .
python zero_to_fp32.py . ./pytorch_model.bin
cd ../
cd ../
# python get_trainable_weights2.py --checkpoint_path $MODEL_PATH --trainable_params "embed,norm,book,o_proj,k_proj,q_proj,v_proj"
python get_trainable_weights2.py --checkpoint_path $MODEL_PATH --trainable_params "embed,norm,book,o_proj,k_proj,q_proj,v_proj"
BASE_PATH=meta-llama/Llama-3.2-1B
BASE_PATH=Qwen/Qwen2.5-7B
BASE_PATH=../wangning/rla/RLA__qwen2e5_7B__book3__nometala3__8k__flashattn_splitkv/checkpoint-9600-merged
BASE_PATH=RLA__qwen2e5_7B__book3__nometala3__8k__flashattn_splitkv_from9600steps_new/checkpoint-2400-merged
BASE_PATH=Qwen/Qwen2.5-3B
BASE_PATH=Qwen/Qwen2.5-7B
BASE_PATH="Qwen/Qwen2.5-14B"
BASE_PATH="meta-llama/Llama-3.1-8B"
BASE_PATH="diffusionLM_Llama3e1_onlyforwardz/rrr900-merged"
# # BASE_PATH=RLA__qwen2e5_7B__book3__nometala3__8k__hasresidual_useq_kvz_gla__norelation_nothresholdz2k_qkvup/rrr19000-merged
# # BASE_PATH=RLA__qwen2e5_7B__book3__nometala3__8k__hasresidual_useq_kvz_gla__norelation_nothresholdz__halfdeltar/checkpoint-3600-merged
# # BASE_PATH=RLA__qwen2e5_7B__book3__nometala3__8k__hasresidual_useq_kvz_gla_norelation_nothreshold/rrr21800-merged
# # BASE_PATH=RLA__qwen2e5_3B__book3__nometala3__8k__hasresidual_useq_kvz_gla__norelation_nothreshold/rrr59400-merged
# BASE_PATH=RLA__qwen2e5_7B__book3__nometala3__8k__hasresidual_useq_kvz_gla_norelation_nothreshold_cc88_cc96/checkpoint-7600-merged
# BASE_PATH=meta-llama/Llama-2-13b-hf
# CUDA_D=7
CUDA_VISIBLE_DEVICES=$CUDA_D torchrun merge_lora_weights_and_save_hf_modell3.py \
        --base_model $BASE_PATH \
        --peft_model $MODEL_PATH \
        --cache_dir /home/wangning/llama3e1 \
        --context_size 65536 \
        --save_path $MODEL_PATH-merged

CUDA_VISIBLE_DEVICES=$CUDA_D torchrun passkey_retrivial.py \
        --context_size 65536 \
        --base_model $MODEL_PATH-merged \
        --max_tokens 32768 \
        --interval 4096


