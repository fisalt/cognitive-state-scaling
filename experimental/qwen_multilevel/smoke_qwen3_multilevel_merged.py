#!/usr/bin/env python3
"""Forward/generation smoke test for a merged custom Qwen3 checkpoint."""

from __future__ import annotations

import argparse

import torch

from qwen3_multilevel_eval_utils import assert_merged_checkpoint, load_multilevel_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    assert_merged_checkpoint(args.model)
    model, tokenizer = load_multilevel_model(args.model, device=args.device)
    encoded = tokenizer("The capital of France is", return_tensors="pt").to(args.device)
    with torch.inference_mode():
        logits = model(**encoded, use_cache=False).logits
        generated = model.generate(
            **encoded,
            max_new_tokens=8,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
        )
    assert torch.isfinite(logits).all(), "non-finite logits"
    assert generated.shape[1] == encoded.input_ids.shape[1] + 8
    print(f"forward_shape={tuple(logits.shape)} finite=True")
    print(tokenizer.decode(generated[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
