import os
import torch
import argparse
import transformers
from peft import PeftModel
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def parse_config():
    parser = argparse.ArgumentParser(description='arg parser')
    parser.add_argument('--base_model', type=str, default="/data/pretrained-models/llama-7b-hf")
    parser.add_argument('--peft_model', type=str, default=None, help='')
    parser.add_argument('--context_size', type=int, default=-1, help='context size during fine-tuning')
    parser.add_argument('--save_path', type=str, default=None, help='')
    parser.add_argument('--cache_dir', type=str, default=None, help='./cache_dir')
    args = parser.parse_args()
    return args


def main(args):
    device = "cuda:0"
    torch.cuda.set_device(device)

    print("base model", args.base_model)
    print("peft model", args.peft_model)
    # from modeling_qwen2c_cpt_b import Qwen2ForCausalLM
    from modeling_qwen2c_cpt_b import Qwen2ForCausalLM
    # from modeling_llamac import LlamaForCausalLMEfficientBidirectional

    # Load model and tokenizer
    model = Qwen2ForCausalLM.from_pretrained(
        args.base_model,
        cache_dir=args.cache_dir,
        torch_dtype=torch.bfloat16,
    )

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.base_model,
        cache_dir=args.cache_dir,
        model_max_length=args.context_size,
        padding_side="right",
        use_fast=True,
    )
    print("Loaded base model and tokenizer")

    # Load PEFT model
    trainable_params = os.path.join(args.peft_model, "trainable_params.bin")
    if os.path.isfile(trainable_params):
        print("Loading trainable params...")
        model.load_state_dict(torch.load(trainable_params, map_location=model.device), strict=False)
    
    print("Loading PEFT model...")
    model = PeftModel.from_pretrained(
        model,
        args.peft_model,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    model = model.to("cuda")
    
    print("Merging and unloading...")
    with torch.no_grad():
        model = model.merge_and_unload()
    
    print("Saving model with Transformers...")
    
    # 方案1：使用Transformers保存（安全序列化）
    try:
        # 方法A：尝试使用安全序列化（safetensors格式）
        model.save_pretrained(
            args.save_path,
            safe_serialization=True,  # 使用safetensors格式，更安全
            # max_shard_size="2GB"      # 分片保存，避免单个文件过大
        )
    except:
        # 方法B：如果不支持safetensors，使用传统的pytorch格式
        print("Safe serialization not supported, using pytorch format...")
        model.save_pretrained(
            args.save_path,
            safe_serialization=False,
            # max_shard_size="2GB"
        )
    
    # 保存tokenizer
    tokenizer.save_pretrained(args.save_path)
    
    # 保存配置
    model.config.save_pretrained(args.save_path)
    
    print(f"Model successfully saved to {args.save_path}")
    print(f"Model size: {sum(p.numel() for p in model.parameters())} parameters")
    
    # 验证保存是否成功
    print("Verifying saved model...")
    try:
        # 尝试重新加载以验证
        loaded_model = Qwen2ForCausalLM.from_pretrained(
            args.save_path,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        loaded_tokenizer = transformers.AutoTokenizer.from_pretrained(args.save_path)
        print("✓ Model verification successful!")
    except Exception as e:
        print(f"⚠ Verification failed with error: {e}")


if __name__ == "__main__":
    args = parse_config()
    main(args)