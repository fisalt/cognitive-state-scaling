#!/usr/bin/env python3
"""Package a trained Qwen3.5 multi-level checkpoint for AutoModel/lm-eval."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import load_file, save_file


MODEL_SOURCE_FILES = (
    "modeling_qwen3_5_multi_level_delta.py",
    "modeling_qwen3_5_cptz.py",
    "multi_level_two_stage_delta_attention.py",
)
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "chat_template.jinja",
    "special_tokens_map.json",
)


def copy_or_link(source: Path, destination: Path, *, hardlink: bool) -> None:
    if destination.exists():
        if os.path.samefile(source, destination):
            return
        destination.unlink()
    if hardlink:
        try:
            os.link(source, destination)
            return
        except OSError:
            pass
    shutil.copy2(source, destination)


def normalize_text_model_keys(source: Path, destination: Path) -> bool:
    """Rewrite Trainer's model.language_model.* keys for the text-only class."""
    with safe_open(source, framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
    prefix = "model.language_model."
    if not any(key.startswith(prefix) for key in keys):
        return False

    state = load_file(source, device="cpu")
    normalized = {}
    for key, tensor in state.items():
        mapped = "model." + key[len(prefix):] if key.startswith(prefix) else key
        if mapped in normalized:
            raise KeyError(f"Key collision while normalizing {key} -> {mapped}")
        normalized[mapped] = tensor
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    if temporary.exists():
        temporary.unlink()
    save_file(normalized, temporary, metadata={"format": "pt"})
    os.replace(temporary, destination)
    print(
        f"Normalized {len(state)} tensors: model.language_model.* -> model.*",
        flush=True,
    )
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--copy-weights",
        action="store_true",
        help="Copy weights instead of using same-filesystem hard links.",
    )
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint).resolve()
    base_model = Path(args.base_model).resolve()
    output = Path(args.output).resolve()
    repo = Path(__file__).resolve().parent

    config_path = checkpoint / "config.json"
    weight_files = sorted(checkpoint.glob("*.safetensors"))
    if not config_path.is_file() or not weight_files:
        raise FileNotFoundError(
            f"Checkpoint must contain config.json and safetensors: {checkpoint}"
        )
    output.mkdir(parents=True, exist_ok=True)

    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["architectures"] = ["Qwen3_5MultiLevelForCausalLM"]
    config["auto_map"] = {
        "AutoModelForCausalLM": (
            "modeling_qwen3_5_multi_level_delta."
            "Qwen3_5MultiLevelForCausalLM"
        )
    }
    # Both the native linear blocks and the replacement multi-level blocks
    # expose recurrent final states through the shared Qwen3.5 Cache object.
    config["use_cache"] = True
    config["multi_delta_activation_checkpointing"] = False
    (output / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    for filename in ("generation_config.json",):
        source = checkpoint / filename
        if source.is_file():
            shutil.copy2(source, output / filename)

    normalized_weights = False
    for source in weight_files:
        destination = output / source.name
        if normalize_text_model_keys(source, destination):
            normalized_weights = True
        else:
            copy_or_link(
                source, destination, hardlink=not args.copy_weights
            )
    index_file = checkpoint / "model.safetensors.index.json"
    if index_file.is_file():
        shutil.copy2(index_file, output / index_file.name)

    for filename in TOKENIZER_FILES:
        source = base_model / filename
        if source.is_file():
            shutil.copy2(source, output / filename)

    for filename in MODEL_SOURCE_FILES:
        source = repo / filename
        if not source.is_file():
            raise FileNotFoundError(f"Missing custom model source: {source}")
        shutil.copy2(source, output / filename)

    manifest = {
        "source_checkpoint": str(checkpoint),
        "base_model": str(base_model),
        "output": str(output),
        "weight_files": [path.name for path in weight_files],
        "weight_mode": (
            "normalized_copy"
            if normalized_weights
            else ("copy" if args.copy_weights else "hardlink_or_copy")
        ),
        "auto_map": config["auto_map"],
    }
    (output / "eval_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Prepared Qwen3.5 lm-eval checkpoint: {output}")


if __name__ == "__main__":
    main()
