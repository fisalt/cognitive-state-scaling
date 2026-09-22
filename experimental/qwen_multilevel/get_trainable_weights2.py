import os
import json
import glob
import torch
import argparse
from collections import OrderedDict


def parse_config():
    parser = argparse.ArgumentParser(description='arg parser')
    parser.add_argument('--checkpoint_path', type=str, default="/dataset/models/checkpoint-1000")
    parser.add_argument('--trainable_params', type=str, default="embed,norm,book")
    args = parser.parse_args()
    return args


def load_checkpoint_weights(checkpoint_path):
    """
    通用加载函数：支持单文件和分片模型权重
    """
    # 1. 首先检查是否存在 index.json 文件（分片模型）
    index_file = os.path.join(checkpoint_path, "pytorch_model.bin.index.json")
    single_file = os.path.join(checkpoint_path, "pytorch_model.bin")
    
    if os.path.isfile(index_file):
        # 分片模型加载
        print(f"检测到分片模型权重，从 {index_file} 加载索引...")
        with open(index_file, 'r', encoding='utf-8') as f:
            index = json.load(f)
        
        weight_map = index.get("weight_map", {})
        
        # 获取所有唯一的分片文件名
        shard_files = sorted(set(weight_map.values()))
        print(f"发现 {len(shard_files)} 个分片文件: {shard_files}")
        
        # 按顺序加载所有分片并合并
        state_dict = OrderedDict()
        for shard_file in shard_files:
            shard_path = os.path.join(checkpoint_path, shard_file)
            if not os.path.isfile(shard_path):
                raise FileNotFoundError(f"找不到分片文件: {shard_path}")
            
            print(f"正在加载: {shard_file}")
            shard_weights = torch.load(shard_path, map_location="cpu")
            state_dict.update(shard_weights)
        
        print(f"成功合并所有分片，共 {len(state_dict)} 个参数")
        return state_dict
    
    elif os.path.isfile(single_file):
        # 单文件模型加载
        print(f"检测到单文件模型权重: {single_file}")
        return torch.load(single_file, map_location="cpu")
    
    else:
        # 尝试查找其他可能的权重文件
        # 例如: model.safetensors, model-00001-of-00003.safetensors 等
        safetensors_index = os.path.join(checkpoint_path, "model.safetensors.index.json")
        if os.path.isfile(safetensors_index):
            raise NotImplementedError(
                "检测到 Safetensors 格式的分片模型，请安装 safetensors 库并使用 "
                "from safetensors.torch import load_file 进行加载，或先转换为 pytorch 格式"
            )
        
        # 尝试通配符匹配
        pattern = os.path.join(checkpoint_path, "pytorch_model*.bin")
        matching_files = glob.glob(pattern)
        if matching_files:
            raise FileNotFoundError(
                f"找到权重文件但缺少索引文件: {matching_files}\n"
                f"请确保 {index_file} 存在，或提供正确的 checkpoint 路径"
            )
        
        raise FileNotFoundError(
            f"在 {checkpoint_path} 中找不到模型权重文件。\n"
            f"期望找到以下之一:\n"
            f"  - 单文件: pytorch_model.bin\n"
            f"  - 分片模型: pytorch_model.bin.index.json + pytorch_model-000xx-of-000xx.bin"
        )


def main(args):
    path = args.checkpoint_path
    trainable_params = args.trainable_params.split(",")

    # 使用通用加载函数
    weights_all = load_checkpoint_weights(path)

    weights_trainable = {}
    weights_lora = {}
    
    for k in weights_all:
        if "lora" in k:
            # 清理 LoRA 权重名称
            k_new = k.replace("default.", "") if "default." in k else k
            weights_lora[k_new] = weights_all[k]
        else:
            # 检查是否为可训练参数
            if any([n in k for n in trainable_params]):
                # 移除 'base_model.model.' 前缀（17个字符）
                k_clean = k[17:] if k.startswith("base_model.model.") else k
                weights_trainable[k_clean] = weights_all[k]

    # 保存路径
    adapter_model_path = os.path.join(path, "adapter_model.bin")
    trainable_params_path = os.path.join(path, "trainable_params.bin")
    
    # 保存 LoRA 权重
    if weights_lora:
        if not os.path.isfile(adapter_model_path):
            torch.save(weights_lora, adapter_model_path)
            print(f"已保存 LoRA 权重到: {adapter_model_path} ({len(weights_lora)} 个参数)")
        else:
            print(f"LoRA 权重文件已存在，跳过保存: {adapter_model_path}")
    else:
        print("警告: 未发现 LoRA 权重")
    
    # 保存可训练参数
    if weights_trainable:
        torch.save(weights_trainable, trainable_params_path)
        print(f"已保存可训练参数到: {trainable_params_path} ({len(weights_trainable)} 个参数)")
    else:
        print(f"警告: 未找到匹配 {trainable_params} 的可训练参数")


if __name__ == "__main__":
    args = parse_config()
    main(args)