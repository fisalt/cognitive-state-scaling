import os
import math
from dataclasses import dataclass, field
from functools import partial
from typing import Dict, Optional, Sequence

import torch
import transformers
from torch.utils.data import Dataset,IterableDataset, DataLoader
from transformers import Trainer,AutoTokenizer, DataCollatorForLanguageModeling
from transformers import TrainerCallback
# from transformers.models.llama.modeling_llama import LlamaForCausalLM

from peft import (
    LoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from safetensors.torch import load_file as load_safetensors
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
    fuse_cross_entropy: bool = field(
        default=False,
        metadata={"help": "Fuse and chunk the LM head plus cross entropy during training."},
    )
    fused_cross_entropy_chunks: int = field(
        default=8,
        metadata={"help": "Number of sequence chunks used by fused linear cross entropy."},
    )
    low_rank_training: bool = field(
        default=True,
        metadata={"help": "Whether use low rank adaptation for training."},
    )
    adapter_resume_path: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Load trainable PEFT/model weights from this checkpoint while "
                "starting a fresh optimizer and scheduler."
            )
        },
    )
    reset_multi_delta_on_load: bool = field(
        default=True,
        metadata={
            "help": (
                "Initialize multi-delta parameters after loading a vanilla Qwen "
                "checkpoint. Set this to false when model_name_or_path already "
                "contains trained multi-delta weights (for example a merged "
                "checkpoint), otherwise those weights would be destroyed."
            )
        },
    )
    defer_zero3_model_init: bool = field(
        default=False,
        metadata={
            "help": (
                "Load the complete pretrained model before enabling the global "
                "Transformers ZeRO-3 construction hook. This is required for "
                "custom Qwen/multi-delta checkpoints whose nested parameters "
                "are not restored correctly when constructed directly inside "
                "deepspeed.zero.Init. Trainer still partitions the fully loaded "
                "model with ZeRO-3 afterwards."
            )
        },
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
    multi_delta_levels: int = field(default=4)
    multi_delta_slot_sizes: str = field(default="64,64,64,64")
    multi_delta_mode: str = field(default="gated")
    multi_delta_bridge: str = field(default="softmax")
    multi_delta_bridge_temperature: float = field(default=1.0)
    multi_delta_beta_init: float = field(default=0.1)
    multi_delta_beta_max: float = field(default=0.9)
    multi_delta_decay_scale: float = field(default=64.0)
    multi_delta_execution: str = field(default="fused")
    multi_delta_slot_group_size: int = field(default=16)
    multi_delta_backward_scale: float = field(default=1e-2)
    multi_delta_decay_init: float = field(default=0.01)
    multi_delta_dynamic_scale: float = field(default=0.1)
    multi_delta_state_std: float = field(default=0.002)
    multi_delta_residual_scale: float = field(default=0.1)
    multi_delta_cross_grad_scale: float = field(default=0.1)
    multi_delta_control_grad_scale: float = field(default=0.1)
    multi_delta_state_grad_scale: float = field(default=0.1)
    multi_delta_route_residual_scale: float = field(default=0.01)
    multi_delta_direct_residual: bool = field(
        default=False,
        metadata={"help": "Use exact k-out/v-out inter-level residuals without expansion MLPs."},
    )
    multi_delta_fused_next_slot: bool = field(
        default=False,
        metadata={"help": "Fuse next-level slot projection into the two-stage output kernel."},
    )
    multi_delta_replace_layers: str = field(
        default="",
        metadata={"help": "Comma-separated decoder layers to replace; -1 is the last layer. Empty preserves legacy all-layer behavior."},
    )
    multi_delta_activation_checkpointing: bool = field(
        default=False,
        metadata={"help": "Checkpoint each multi-level recurrence during training."},
    )
    debug_gradient_norms: bool = field(default=False)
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


class GradientNormDebugCallback(TrainerCallback):
    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        if model is None or not state.is_world_process_zero:
            return
        rows = []
        groups = {}
        for name, parameter in model.named_parameters():
            if parameter.grad is None:
                continue
            norm = parameter.grad.detach().float().norm().item()
            rows.append((norm, name, parameter.numel()))
            if "multi_delta.state0" in name:
                group = "state0"
            elif "multi_delta.controls" in name:
                group = "controls"
            elif "multi_delta.route_mixer" in name:
                group = "route_mixer"
            elif "multi_delta.residual_adapters" in name:
                group = "residual_adapters"
            elif "multi_delta.level_logits" in name:
                group = "level_logits"
            elif "lora_" in name:
                group = "lora"
            elif "out_norm" in name:
                group = "out_norm"
            else:
                group = "other"
            groups[group] = groups.get(group, 0.0) + norm * norm
        rows.sort(reverse=True)
        print("GRAD_GROUP_NORMS", {key: value ** 0.5 for key, value in groups.items()}, flush=True)
        print("GRAD_TOP_TENSORS", rows[:30], flush=True)

def train():
    parser = transformers.HfArgumentParser((ModelArguments, TrainingArguments))
    model_args, training_args = parser.parse_args_into_dataclasses()

    config = transformers.AutoConfig.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
    )
    # This flag previously existed only as a CLI option and was never applied
    # to the model config.  FlashAttention-2 is important for 32K training: it
    # avoids materializing the quadratic attention score matrix in the native
    # Qwen3 layers that are not replaced by multi-level GDN.
    if training_args.use_flash_attn:
        config._attn_implementation = "flash_attention_2"
    config.fuse_cross_entropy = training_args.fuse_cross_entropy
    config.fused_cross_entropy_chunks = training_args.fused_cross_entropy_chunks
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
    config.multi_delta_levels = training_args.multi_delta_levels
    config.multi_delta_slot_sizes = training_args.multi_delta_slot_sizes
    config.multi_delta_mode = training_args.multi_delta_mode
    config.multi_delta_bridge = training_args.multi_delta_bridge
    config.multi_delta_bridge_temperature = training_args.multi_delta_bridge_temperature
    config.multi_delta_beta_init = training_args.multi_delta_beta_init
    config.multi_delta_beta_max = training_args.multi_delta_beta_max
    config.multi_delta_decay_scale = training_args.multi_delta_decay_scale
    config.multi_delta_execution = training_args.multi_delta_execution
    config.multi_delta_slot_group_size = training_args.multi_delta_slot_group_size
    config.multi_delta_backward_scale = training_args.multi_delta_backward_scale
    config.multi_delta_decay_init = training_args.multi_delta_decay_init
    config.multi_delta_dynamic_scale = training_args.multi_delta_dynamic_scale
    config.multi_delta_state_std = training_args.multi_delta_state_std
    config.multi_delta_residual_scale = training_args.multi_delta_residual_scale
    config.multi_delta_cross_grad_scale = training_args.multi_delta_cross_grad_scale
    config.multi_delta_control_grad_scale = training_args.multi_delta_control_grad_scale
    config.multi_delta_state_grad_scale = training_args.multi_delta_state_grad_scale
    config.multi_delta_route_residual_scale = training_args.multi_delta_route_residual_scale
    config.multi_delta_direct_residual = training_args.multi_delta_direct_residual
    config.multi_delta_fused_next_slot = training_args.multi_delta_fused_next_slot
    config.multi_delta_replace_layers = (
        training_args.multi_delta_replace_layers or None)
    config.multi_delta_activation_checkpointing = (
        training_args.multi_delta_activation_checkpointing)


    # from modeling_qwen2c_cptz import Qwen2ForCausalLM
    from modeling_qwen3_multi_level_two_stage_delta import Qwen3MultiLevelTwoStageDeltaForCausalLM as Qwen3ForCausalLM
    # from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM
    # from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
    # from modeling_qwen3c import Qwen3ForCausalLM
    
    # model = Qwen2ForCausalLM.from_pretrained(
    #     "RLA__4bookk__ok_add_maxoki__qoksigmoid_addq__no_split_v_l24_d2048_mlpd6144__hasout_gate__shortconv4__4levels__noflashcluster_relationXindependent_postqok_mk64_h100/checkpoint-3400",
    #     config=config,
    #     # torch_dtype=torch.bfloat16,
    # )
    # HfArgumentParser constructs HfTrainerDeepSpeedConfig before model loading.
    # For ZeRO-3 this globally redirects from_pretrained through zero.Init.  The
    # custom nested multi-delta parameters were then left as empty/incorrect
    # partitions (the tell-tale symptom was "Model parameters: 0" and an
    # immediate loss around 33 even from a verified merged checkpoint).  Load
    # the complete checkpoint first and restore the hook before Trainer is
    # created; DeepSpeed will partition this correctly populated model during
    # engine initialization.
    deferred_hf_ds_config = None
    if training_args.defer_zero3_model_init:
        deferred_hf_ds_config = getattr(
            training_args, "hf_deepspeed_config", None)
        if deferred_hf_ds_config is not None and deferred_hf_ds_config.is_zero3():
            from transformers.integrations.deepspeed import unset_hf_deepspeed_config
            unset_hf_deepspeed_config()
            if training_args.local_rank in (-1, 0):
                print(
                    "Loading full pretrained checkpoint before ZeRO-3 partitioning",
                    flush=True,
                )
        else:
            deferred_hf_ds_config = None
    try:
        model = Qwen3ForCausalLM.from_pretrained(
            model_args.model_name_or_path,
            config=config,
            cache_dir=training_args.cache_dir,
            torch_dtype=torch.bfloat16,
            ignore_mismatched_sizes=True,
        )
    finally:
        if deferred_hf_ds_config is not None:
            from transformers.integrations.deepspeed import set_hf_deepspeed_config
            set_hf_deepspeed_config(deferred_hf_ds_config)
    if training_args.reset_multi_delta_on_load:
        # Nested ParameterList entries created on the meta device are not
        # reliably initialized by transformers' missing-key path when loading a
        # vanilla Qwen checkpoint. Initialize those newly added parameters
        # explicitly and identically on every DDP rank.
        from multi_level_two_stage_delta_attention import MultiLevelTwoStageDeltaAttention
        from modeling_qwen3_multi_level_two_stage_delta import Qwen3MultiLevelTwoStageDeltaAttention
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(training_args.seed)
            for module in model.modules():
                if isinstance(module, MultiLevelTwoStageDeltaAttention):
                    module.reset_stable_parameters()
                elif isinstance(module, Qwen3MultiLevelTwoStageDeltaAttention):
                    # This norm does not exist in the source Qwen checkpoint.
                    # Explicit initialization is required after meta-device loading.
                    with torch.no_grad():
                        module.out_norm.weight.fill_(1.0)
    elif training_args.local_rank in (-1, 0):
        print(
            "Preserving trained multi-delta parameters from model_name_or_path",
            flush=True,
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
            modules_to_save=["multi_delta", "out_norm"],
            # lora_dropout=0,
            # bias="none",
            task_type="CAUSAL_LM",
        )
        if training_args.adapter_resume_path:
            # A full Trainer/DeepSpeed resume maps the multi-GB optimizer state
            # on every rank and can stall for a long time.  Loading the PEFT
            # checkpoint directly restores LoRA plus modules_to_save (including
            # multi_delta) without restoring the poisoned loss accumulator or
            # optimizer state.
            # PEFT's ModulesToSaveWrapper normally requires an exact module
            # key set and raises a KeyError when a newer architecture adds
            # parameters inside multi_delta.  Construct the new wrapper first,
            # augment the old checkpoint with only the freshly initialized
            # has-q bridge, then let PEFT perform its normal key remapping.
            model = get_peft_model(model, config)
            adapter_file = os.path.join(
                training_args.adapter_resume_path, "adapter_model.safetensors")
            checkpoint_state = load_safetensors(adapter_file, device="cpu")
            initialized_state = get_peft_model_state_dict(model)
            added_keys = []
            for key, value in initialized_state.items():
                if key not in checkpoint_state and "outer_query_bridge" in key:
                    checkpoint_state[key] = value.detach().cpu()
                    added_keys.append(key)
            load_result = set_peft_model_state_dict(
                model, checkpoint_state, adapter_name="default")
            if training_args.local_rank in (-1, 0):
                print(
                    f"Loaded adapter checkpoint with {len(added_keys)} "
                    "newly initialized has-q tensors",
                    flush=True,
                )
                unexpected = getattr(load_result, "unexpected_keys", ())
                if unexpected:
                    print("Unexpected adapter keys:", unexpected, flush=True)
        else:
            model = get_peft_model(model, config)
        
        # Keep manually-unfrozen parameters aligned with modules_to_save so the
        # resulting PEFT checkpoint is self-contained.
        for n, p in model.named_parameters():
            if "multi_delta" in n or "out_norm" in n:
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
    debug_grad_rows = {}
    debug_grad_handles = []
    if training_args.debug_gradient_norms:
        for debug_name, debug_parameter in model.named_parameters():
            if not debug_parameter.requires_grad:
                continue
            def record_grad(grad, name=debug_name, numel=debug_parameter.numel()):
                debug_grad_rows[name] = max(
                    debug_grad_rows.get(name, (0.0, numel)),
                    (grad.detach().float().norm().item(), numel),
                )
                return grad
            debug_grad_handles.append(debug_parameter.register_hook(record_grad))

    trainer = Trainer(
            model=model, args=training_args,
            train_dataset=train_data,
            eval_dataset=None,
        )
    if training_args.debug_gradient_norms:
        trainer.add_callback(GradientNormDebugCallback())
    # trainer.train()
    trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
    if training_args.debug_gradient_norms and training_args.local_rank in (-1, 0):
        rows = sorted(((value[0], name, value[1]) for name, value in debug_grad_rows.items()), reverse=True)
        groups = {}
        for norm, name, _ in rows:
            if "multi_delta.state0" in name:
                group = "state0"
            elif "multi_delta.controls" in name:
                group = "controls"
            elif "multi_delta.route_mixer" in name:
                group = "route_mixer"
            elif "multi_delta.residual_adapters" in name:
                group = "residual_adapters"
            elif "multi_delta.level_logits" in name:
                group = "level_logits"
            elif "lora_" in name:
                group = "lora"
            elif "out_norm" in name:
                group = "out_norm"
            else:
                group = "other"
            groups[group] = groups.get(group, 0.0) + norm * norm
        print("HOOK_GRAD_GROUP_NORMS", {key: value ** 0.5 for key, value in groups.items()}, flush=True)
        print("HOOK_GRAD_TOP_TENSORS", rows[:40], flush=True)
    for debug_handle in debug_grad_handles:
        debug_handle.remove()
    if not training_args.debug_gradient_norms:
        trainer.save_state()
        trainer.save_model(output_dir=training_args.output_dir)
    # trainer.save_model(output_dir=training_args.output_dir)
    
    

if __name__ == "__main__":
    train()
