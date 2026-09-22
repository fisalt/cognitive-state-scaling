#!/usr/bin/env python3
"""Make an existing merged checkpoint loadable by HF AutoModel."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


ARCHITECTURE = "Qwen3MultiLevelTwoStageDeltaForCausalLM"
MODULE_NAME = "modeling_qwen3_multi_level_two_stage_delta.py"
AUTO_MAP = {
    "AutoModelForCausalLM": (
        "modeling_qwen3_multi_level_two_stage_delta."
        "Qwen3MultiLevelTwoStageDeltaForCausalLM"
    )
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument(
        "--source",
        default=str(Path(__file__).with_name(MODULE_NAME)),
        help="Custom modeling source to copy beside config.json",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    model_dir = Path(args.model_dir).resolve()
    source = Path(args.source).resolve()
    config_path = model_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing model config: {config_path}")
    if not source.is_file():
        raise FileNotFoundError(f"Missing custom model source: {source}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["architectures"] = [ARCHITECTURE]
    config["auto_map"] = AUTO_MAP
    config["use_cache"] = False

    temporary = config_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(config_path)
    shutil.copy2(source, model_dir / MODULE_NAME)

    print(f"Prepared AutoModel checkpoint: {model_dir}")
    print(f"auto_map={AUTO_MAP}")
    print(f"model_source={model_dir / MODULE_NAME}")


if __name__ == "__main__":
    main()
