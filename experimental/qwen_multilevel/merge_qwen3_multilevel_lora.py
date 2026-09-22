#!/usr/bin/env python3
"""Merge a PEFT checkpoint into the custom Qwen3 multi-level GDN model."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoTokenizer

from modeling_qwen3_multi_level_two_stage_delta import (
    Qwen3MultiLevelTwoStageDeltaForCausalLM,
)
from qwen3_multilevel_eval_utils import DEFAULT_BASE_MODEL, MULTILEVEL_CONFIG, build_multilevel_config


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-shard-size", default="2GB")
    return parser.parse_args()


def main():
    args = parse_args()
    adapter_path = Path(args.adapter).resolve()
    output_path = Path(args.output).resolve()
    if not (adapter_path / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Not a PEFT checkpoint: {adapter_path}")
    if output_path.exists() and any(output_path.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {output_path}")
    output_path.mkdir(parents=True, exist_ok=True)

    config = build_multilevel_config(args.base_model)
    # Save the architecture values in the merged config even when the base
    # config did not originally contain them.
    for name, value in MULTILEVEL_CONFIG.items():
        setattr(config, name, value)
    config.multi_delta_activation_checkpointing = False
    config.use_cache = False

    print(f"Loading base model: {args.base_model}", flush=True)
    model = Qwen3MultiLevelTwoStageDeltaForCausalLM.from_pretrained(
        args.base_model,
        config=config,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        ignore_mismatched_sizes=True,
    )
    print(f"Loading adapter and modules_to_save: {adapter_path}", flush=True)
    peft_model = PeftModel.from_pretrained(
        model,
        str(adapter_path),
        is_trainable=False,
        low_cpu_mem_usage=True,
    )
    print("Merging LoRA matrices into the base weights", flush=True)
    merged = peft_model.merge_and_unload(safe_merge=True)
    merged.eval()
    merged.requires_grad_(False)
    merged.config.use_cache = False
    merged.config.architectures = ["Qwen3MultiLevelTwoStageDeltaForCausalLM"]
    merged.config.auto_map = {
        "AutoModelForCausalLM": (
            "modeling_qwen3_multi_level_two_stage_delta."
            "Qwen3MultiLevelTwoStageDeltaForCausalLM"
        )
    }

    merged.save_pretrained(
        output_path,
        safe_serialization=True,
        max_shard_size=args.max_shard_size,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    tokenizer.save_pretrained(output_path)
    model_source = Path(__file__).with_name(
        "modeling_qwen3_multi_level_two_stage_delta.py"
    )
    if not model_source.is_file():
        raise FileNotFoundError(f"Custom model source is missing: {model_source}")
    shutil.copy2(model_source, output_path / model_source.name)
    manifest = {
        "base_model": str(Path(args.base_model).resolve()),
        "adapter_checkpoint": str(adapter_path),
        "merged_output": str(output_path),
        "torch_dtype": "bfloat16",
        "architecture": "Qwen3MultiLevelTwoStageDeltaForCausalLM",
        "multilevel_config": MULTILEVEL_CONFIG,
    }
    (output_path / "merge_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Merged checkpoint saved to: {output_path}", flush=True)


if __name__ == "__main__":
    main()
