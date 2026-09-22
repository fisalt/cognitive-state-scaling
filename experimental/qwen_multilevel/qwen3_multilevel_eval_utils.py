"""Shared loading helpers for the Qwen3 multi-level two-stage GDN model."""

from __future__ import annotations

from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer
from transformers.cache_utils import DynamicCache as TransformersDynamicCache

import modeling_qwen3c_cptz as qwen3_base
from modeling_qwen3_multi_level_two_stage_delta import (
    Qwen3MultiLevelTwoStageDeltaForCausalLM,
)


DEFAULT_BASE_MODEL = (
    "/home/wangning/rsa2_qwen3/models--Qwen--Qwen3-4B/"
    "snapshots/1cfa9a7208912126459214e8b04321603b3df60c"
)


MULTILEVEL_CONFIG = {
    "multi_delta_replace_layers": "-1",
    "multi_delta_levels": 8,
    "multi_delta_slot_sizes": "128,128,128,128,128,128,128,128",
    "multi_delta_execution": "fused",
    "multi_delta_activation_checkpointing": False,
    "multi_delta_backward_scale": 1.0,
    "multi_delta_mode": "gated",
    "multi_delta_bridge": "softmax",
    "multi_delta_bridge_temperature": 1.0,
    "multi_delta_beta_init": 0.1,
    "multi_delta_beta_max": 1.0,
    "multi_delta_decay_scale": 64.0,
    "multi_delta_decay_init": 0.01,
    "multi_delta_dynamic_scale": 0.1,
    "multi_delta_state_std": 0.002,
    "multi_delta_residual_scale": 0.1,
    "multi_delta_cross_grad_scale": 0.1,
    "multi_delta_control_grad_scale": 1.0,
    "multi_delta_state_grad_scale": 1.0,
    "multi_delta_route_residual_scale": 0.01,
    "multi_delta_direct_residual": True,
    "multi_delta_fused_next_slot": False,
}


def build_multilevel_config(model_path: str):
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    for name, value in MULTILEVEL_CONFIG.items():
        if not hasattr(config, name):
            setattr(config, name, value)
    # Evaluation never needs activation checkpointing. Generation overrides
    # use_cache=True, while MMLU leaves it disabled to avoid allocating cache.
    config.multi_delta_activation_checkpointing = False
    return config


def patch_generation_cache() -> None:
    """Use HF's KV cache; the custom attention stores recurrence beside it."""
    qwen3_base.DynamicCache = TransformersDynamicCache


def load_multilevel_model(
    model_path: str,
    *,
    device: str = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
):
    patch_generation_cache()
    config = build_multilevel_config(model_path)
    model = Qwen3MultiLevelTwoStageDeltaForCausalLM.from_pretrained(
        model_path,
        config=config,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model.eval()
    model.requires_grad_(False)
    model.to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    return model, tokenizer


def assert_merged_checkpoint(model_path: str) -> None:
    path = Path(model_path)
    if not path.is_dir():
        raise FileNotFoundError(f"Merged checkpoint does not exist: {path}")
    if not (path / "config.json").is_file():
        raise FileNotFoundError(f"Missing config.json in merged checkpoint: {path}")
    if not any(path.glob("*.safetensors")):
        raise FileNotFoundError(f"No safetensors weights found in: {path}")
