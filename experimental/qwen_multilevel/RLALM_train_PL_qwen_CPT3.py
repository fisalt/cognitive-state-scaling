import os
import math
from dataclasses import dataclass, field
from functools import partial
from typing import Dict, Optional, Sequence

import torch
import transformers
from torch.utils.data import Dataset,IterableDataset, DataLoader
from transformers import Trainer,AutoTokenizer, DataCollatorForLanguageModeling
# from transformers.models.llama.modeling_llama import LlamaForCausalLM

from peft import LoraConfig, get_peft_model
from torch.distributed import barrier


from datasets import load_dataset, DatasetDict



@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default="mistralai/Mistral-7B-v0.1")
    # model_name_or_path: Optional[str] = field(default="EleutherAI/pythia-1.4b-deduped")
    model_type: Optional[str] = field(default="llama")

@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default="/data/wangning/models/mistralai")
    optim: str = field(default="adamw_torch")
    model_max_length: int = field(
        default=8192 * 2,
        metadata={"help": "Maximum sequence length. Sequences will be right padded (and possibly truncated)."},
    )
    use_flash_attn: bool = field(
        default=True,
        metadata={"help": "Whether use flash attention for training."},
    )
    low_rank_training: bool = field(
        default=True,
        metadata={"help": "Whether use low rank adaptation for training."},
    )
    trainable_params: str = field(
        default="embed,norm",
        metadata={"help": "Additional trainable parameters except LoRA weights, if low rank training."},
    )
    replace_l: int = field(
        default=7,
        metadata={"help": "Maximum sequence length. Sequences will be right padded (and possibly truncated)."},
    )
    replace_lm: int = field(
        default=0,
        metadata={"help": "Maximum sequence length. Sequences will be right padded (and possibly truncated)."},
    )
    chunksize: int = field(
        default=4096,
        metadata={"help": "chunk size. Sequences will be right padded (and possibly truncated)."},
    )
    rsa_chunk_size: int = field(
        default=128,
        metadata={"help": "True-RSA boundary refresh interval."},
    )
    rsa_routing_beta: float = field(
        default=1.0,
        metadata={"help": "Temperature multiplier for nonlinear RSA routing."},
    )
    rsa_route_grad_scale: float = field(
        default=1.0,
        metadata={"help": "Backward-only damping for current-state route Jacobians."},
    )
    two_stage_delta_mode: str = field(
        default="gated",
        metadata={"help": "delta, gated, inner_gated, or outer_gated."},
    )
    two_stage_delta_bridge: str = field(
        default="softmax",
        metadata={"help": "Bridge between DeltaNet stages: softmax or identity."},
    )
    two_stage_delta_bridge_temperature: float = field(default=1.0)
    two_stage_delta_beta_init: float = field(default=0.1)
    two_stage_delta_beta_max: float = field(default=1.0)
    two_stage_delta_decay_init: float = field(default=0.01)
    two_stage_delta_dynamic_scale: float = field(default=0.1)
    two_stage_delta_state_std: float = field(default=0.002)
    mult: int = field(
        default=3,
        metadata={"help": "chunk size. Sequences will be right padded (and possibly truncated)."},
    )
    layers_num: int = field(
        default=16,
        metadata={"help": "chunk size. Sequences will be right padded (and possibly truncated)."},
    )
    dim: int = field(
        default=1024,
        metadata={"help": "chunk size. Sequences will be right padded (and possibly truncated)."},
    )
    heads: int = field(
        default=4,
        metadata={"help": "chunk size. Sequences will be right padded (and possibly truncated)."},
    )
    selectLA: int = field(
        default=1,
        metadata={"help": "chunk size. Sequences will be right padded (and possibly truncated)."},
    )
    selectW: int = field(
        default=1,
        metadata={"help": "chunk size. Sequences will be right padded (and possibly truncated)."},
    )



def tokenize_fn(tokenizer, example):
    context_length = tokenizer.model_max_length
    outputs = tokenizer(
        tokenizer.eos_token.join(example["text"]),
        truncation=False,
        return_tensors="pt",
        pad_to_multiple_of=context_length,
        padding=True,
    )
    return {"input_ids": outputs["input_ids"].view(-1, context_length)}

def collate_fn(tokenizer,batch,max_length=32768):
    texts = [example['text'] for example in batch]
    # encoded = tokenizer(texts, padding=True, truncation=True, return_tensors="pt", max_length=max_length)
    context_length = tokenizer.model_max_length
    encoded = tokenizer(
        tokenizer.eos_token.join(texts),
        truncation=False,
        return_tensors="pt",
        pad_to_multiple_of=context_length,
        padding=True,
    )
    return {
        'input_ids': encoded['input_ids'],
        'attention_mask': encoded['attention_mask'],
        'labels': encoded['input_ids'].clone()
    }

# def tokenize_function(tokenizer,examples):
#     return tokenizer(examples['text'], padding='max_length', truncation=True, max_length=32768)
import os
from datasets import load_dataset, DatasetDict, concatenate_datasets
# 定义数据集加载函数，使用流式加载
def load_chunked_dataset(data_dir, split):
    chunk_dirs = [os.path.join(data_dir, d) for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
    datasets = [load_dataset('json', data_files=os.path.join(chunk_dir, '*.jsonl.zst'), streaming=True, split=split) for chunk_dir in chunk_dirs]
    return concatenate_datasets(datasets)

def tokenize_function(examples, tokenizer):
    return tokenizer(examples['text'], padding='max_length', truncation=True, max_length=16384)



from torch.utils.data import IterableDataset
from transformers import AutoTokenizer
import json

from torch.utils.data import get_worker_info

from torch.utils.data import DataLoader

import numpy as np
class StreamDatasetZ(IterableDataset):
    def __init__(self, files, tokenizer, block_size=32768, seed=88):
        """
        Parameters:
            files (list): List of file paths.
            tokenizer: Tokenizer object.
            block_size (int): Block size for tokenization.
            seed (int): Seed for reproducible shuffling.
        """
        self.files = files
        self.tokenizer = tokenizer
        self.block_size = block_size
        self.seed = seed

    def _tokenize_file(self, file_path):
        dataset = load_dataset('json', data_files=file_path, split='train', streaming=True)
        buffer = []
        for sample in dataset:
            tokenized_sample = self.tokenizer(sample["text"], return_special_tokens_mask=True)
            buffer.extend(tokenized_sample["input_ids"] + [self.tokenizer.eos_token_id])
            while len(buffer) >= self.block_size:
                yield {"input_ids": buffer[:self.block_size], "labels": buffer[:self.block_size]}
                buffer = buffer[self.block_size:]
    
    def __iter__(self):
        # Create a reproducible shuffled order of files using the provided seed
        files = list(self.files)  # Ensure we have a list copy
        rng = np.random.default_rng(self.seed)
        rng.shuffle(files)
        
        worker_info = get_worker_info()
        if worker_info is None:  # Single process
            for file in files:
                yield from self._tokenize_file(file)
        else:  # Multi-process: Split the shuffled files among workers
            per_worker = int(len(files) / worker_info.num_workers)
            worker_id = worker_info.id
            start = worker_id * per_worker
            end = min(start + per_worker, len(files))
            for file in files[start:end]:
                yield from self._tokenize_file(file)


class StreamDatasetfineweb(IterableDataset):
    def __init__(self, files, tokenizer, block_size=32768, seed=88):
        """
        Parameters:
            files (list): List of file paths.
            tokenizer: Tokenizer object.
            block_size (int): Block size for tokenization.
            seed (int): Seed for reproducible shuffling.
        """
        self.files = files
        self.tokenizer = tokenizer
        self.block_size = block_size
        self.seed = seed

    def _tokenize_file(self, file_path):
        # dataset = load_dataset('json', data_files=file_path, split='train', streaming=True)
        dataset = load_dataset('parquet', data_files=file_path, split='train', streaming=True)
        buffer = []
        for sample in dataset:
            tokenized_sample = self.tokenizer(sample["text"], return_special_tokens_mask=True)
            buffer.extend(tokenized_sample["input_ids"] + [self.tokenizer.eos_token_id])
            while len(buffer) >= self.block_size:
                yield {"input_ids": buffer[:self.block_size], "labels": buffer[:self.block_size]}
                buffer = buffer[self.block_size:]
    
    def __iter__(self):
        # Create a reproducible shuffled order of files using the provided seed
        files = list(self.files)  # Ensure we have a list copy
        rng = np.random.default_rng(self.seed)
        rng.shuffle(files)
        
        worker_info = get_worker_info()
        if worker_info is None:  # Single process
            for file in files:
                yield from self._tokenize_file(file)
        else:  # Multi-process: Split the shuffled files among workers
            per_worker = int(len(files) / worker_info.num_workers)
            worker_id = worker_info.id
            start = worker_id * per_worker
            end = min(start + per_worker, len(files))
            for file in files[start:end]:
                yield from self._tokenize_file(file)




def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train():
    parser = transformers.HfArgumentParser((ModelArguments, TrainingArguments))
    model_args, training_args = parser.parse_args_into_dataclasses()

    config = transformers.AutoConfig.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
    )
    config.rsa_chunk_size = training_args.rsa_chunk_size
    config.rsa_routing_beta = training_args.rsa_routing_beta
    config.rsa_route_grad_scale = training_args.rsa_route_grad_scale
    config.two_stage_delta_mode = training_args.two_stage_delta_mode
    config.two_stage_delta_bridge = training_args.two_stage_delta_bridge
    config.two_stage_delta_bridge_temperature = training_args.two_stage_delta_bridge_temperature
    config.two_stage_delta_beta_init = training_args.two_stage_delta_beta_init
    config.two_stage_delta_beta_max = training_args.two_stage_delta_beta_max
    config.two_stage_delta_decay_init = training_args.two_stage_delta_decay_init
    config.two_stage_delta_dynamic_scale = training_args.two_stage_delta_dynamic_scale
    config.two_stage_delta_state_std = training_args.two_stage_delta_state_std


    # from modeling_qwen2c_cptz import Qwen2ForCausalLM
    from modeling_qwen3_two_stage_delta import Qwen3TwoStageDeltaForCausalLM as Qwen3ForCausalLM
    # from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM
    # from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
    # from modeling_qwen3c import Qwen3ForCausalLM
    
    # model = Qwen2ForCausalLM.from_pretrained(
    #     "RLA__4bookk__ok_add_maxoki__qoksigmoid_addq__no_split_v_l24_d2048_mlpd6144__hasout_gate__shortconv4__4levels__noflashcluster_relationXindependent_postqok_mk64_h100/checkpoint-3400",
    #     config=config,
    #     # torch_dtype=torch.bfloat16,
    # )
    model = Qwen3ForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        config=config,
        cache_dir=training_args.cache_dir,
        torch_dtype=torch.bfloat16,
        ignore_mismatched_sizes=True,
    )
    # model = Qwen2ForCausalLM(
    #     config=config,
    #     # torch_dtype=torch.bfloat16,
    # )
    print("Model parameters:", count_parameters(model), count_parameters(model)/1e6, "M")

    from transformers import GPT2Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        # "Qwen/Qwen2.5-3B",
        # "Qwen/Qwen3-4B",
        model_args.model_name_or_path,
        # "mistralai/Mistral-7B-v0.1",
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=True,)
    
    vocab_size = tokenizer.vocab_size
    chunksize=training_args.chunksize
    max_len = training_args.model_max_length
    # from mss_transformer_LM import MCForCausalLM

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # rank = int(os.environ.get('RANK', -1))
    # if rank > 0:
    #     barrier()
    # 数据收集器
    # 获取所有数据文件的路径
        # train_files = [os.path.join(root, file) for root, _, files in os.walk(os.path.join(data_dir, 'train')) for file in files if file.endswith('.jsonl.zst')]
    # train_files = [os.path.join(root, file) for root, _, files in os.walk(os.path.join(data_dir, 'chunk1')) for file in files if file.endswith('.jsonl.zst')]
    # val_files = [os.path.join(root, file) for root, _, files in os.walk(os.path.join(data_dir, 'validation')) for file in files if file.endswith('.jsonl.zst')]
    data_dir = '/home/wangning/llama_data'
    # data_dir = '/home/wangning/llama_data/train'
    data_dir = '/home/wangning/flash-linear-attention-main/fineweb-edu'
    # data_dir = '/home/wangning/data/Nemotron-Pretraining-SFT-v1'
    # train_files = [os.path.join(root, file) for root, _, files in os.walk(os.path.join(data_dir, 'train')) for file in files if file.endswith('.jsonl.zst')]
    # train_files = [os.path.join(root, file) for root, _, files in os.walk(os.path.join(data_dir, 'chunk1')) for file in files if file.endswith('.jsonl.zst')]
    # val_files = [os.path.join(root, file) for root, _, files in os.walk(os.path.join(data_dir, 'validation')) for file in files if file.endswith('.jsonl.zst')]
    train_files = [os.path.join(root, file) for root, _, files in os.walk(os.path.join(data_dir, 'data')) for file in files if file.endswith('.parquet')]
    # train_files = [os.path.join(root, file) for root, _, files in os.walk(os.path.join(data_dir, 'Nemotron-SFT-General')) for file in files if file.endswith('.parquet')]

    train_data = StreamDatasetfineweb(train_files, tokenizer, block_size=training_args.model_max_length, seed=56)
    # train_data = SimpleRobustStreamDataset(train_files, tokenizer, block_size=training_args.model_max_length, seed=42, state_path="./stream_data_state_cptqwen3_4B.json")
    # train_data = StreamDatasetfinewebContinuous(train_files, tokenizer, block_size=training_args.model_max_length, seed=42)
    # train_data = StreamDatasetfinewebWithFilter(train_files, tokenizer, block_size=training_args.model_max_length, seed=42)
    # train_data = OptimizedStreamDataset(train_files, tokenizer, block_size=training_args.model_max_length, seed=42)
    # train_data = ParallelShardStreamDataset(train_files, tokenizer, block_size=training_args.model_max_length, seed=42)
    # train_data = StreamDatasetZ(train_files, tokenizer, block_size=training_args.model_max_length, seed=42)
    # train_data.num_shards=training_args.dataloader_num_workers
    # for n, p in model.named_parameters():
            
    #     p.requires_grad_()
    if training_args.low_rank_training:
        
        targets=["q_proj", "k_proj", "v_proj"]
        # targets=["q_proj", "k_proj", "down_proj", "v_proj", "up_proj", "o_proj"]
        targets=["q_proj", "k_proj", "down_proj", "v_proj", "up_proj", "o_proj", "gate_proj"]
        # targets=["q_proj", "k_proj", "v_proj", "o_proj"]

        config = LoraConfig(
            r=256,
            lora_alpha=512,
            target_modules=targets,
            modules_to_save=["state0", "out_norm", "delta_controls"],
            # lora_dropout=0,
            # bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, config)
        
        # Keep manually-unfrozen parameters aligned with modules_to_save so the
        # resulting PEFT checkpoint is self-contained.
        for n, p in model.named_parameters():
            if "state0" in n or "out_norm" in n or "delta_controls" in n:
                p.requires_grad_()

    else:
        pass
    training_args.dataloader_num_workers=0
    training_args.dataloader_pin_memory=True
    from transformers import Trainer
    # trainer = Trainer(
    #     model=model, tokenizer=tokenizer, args=training_args,
    #     train_dataset=train_data,
    #     eval_dataset=None,
    # )
    trainer = Trainer(
            model=model, args=training_args,
            train_dataset=train_data,
            eval_dataset=None,
        )
    # trainer.train()
    trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
    trainer.save_state()
    trainer.save_model(output_dir=training_args.output_dir)
    # trainer.save_model(output_dir=training_args.output_dir)
    
    

if __name__ == "__main__":
    train()
