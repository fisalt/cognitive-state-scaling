#!/usr/bin/env python3
"""Run lm-eval on a merged Qwen3 multi-level two-stage GDN checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from lm_eval import simple_evaluate
from lm_eval.models.huggingface import HFLM

from qwen3_multilevel_eval_utils import assert_merged_checkpoint, load_multilevel_model


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--tasks", required=True, help="Comma-separated lm-eval tasks")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", default="1")
    parser.add_argument("--max-batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=32768)
    parser.add_argument("--num-fewshot", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-seq-lengths", default="")
    parser.add_argument("--bootstrap-iters", type=int, default=0)
    return parser.parse_args()


def json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def main():
    args = parse_args()
    assert_merged_checkpoint(args.model)
    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model, tokenizer = load_multilevel_model(args.model, device=args.device)
    # HFLM always requests use_cache=True for generation, and leaves it off for
    # MMLU log-likelihood calls through the model config.
    model.config.use_cache = False
    lm = HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        max_batch_size=args.max_batch_size,
        max_length=args.max_length,
        logits_cache=True,
    )
    metadata = {
        "pretrained": str(Path(args.model).resolve()),
        "tokenizer": str(Path(args.model).resolve()),
    }
    if args.max_seq_lengths:
        metadata["max_seq_lengths"] = [
            int(item) for item in args.max_seq_lengths.split(",") if item.strip()
        ]

    results = simple_evaluate(
        model=lm,
        tasks=[item.strip() for item in args.tasks.split(",") if item.strip()],
        num_fewshot=args.num_fewshot,
        limit=args.limit,
        bootstrap_iters=args.bootstrap_iters,
        log_samples=False,
        metadata=metadata,
    )
    output_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False, default=json_default) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(results.get("results", {}), indent=2, ensure_ascii=False, default=json_default))
    print(f"Full lm-eval result: {output_path}")


if __name__ == "__main__":
    main()
