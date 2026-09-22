#!/usr/bin/env python3
"""Small AutoModel forward check for the packaged Qwen3.5 checkpoint."""

from __future__ import annotations

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to(args.device).eval()
    encoded = tokenizer(
        "The capital of France is Paris.", return_tensors="pt"
    ).to(args.device)
    with torch.inference_mode():
        output = model(**encoded, labels=encoded.input_ids, use_cache=False)
    assert torch.isfinite(output.loss), output.loss
    assert torch.isfinite(output.logits).all()
    print(
        {
            "class": model.__class__.__name__,
            "shape": tuple(output.logits.shape),
            "loss": float(output.loss),
            "finite": True,
        },
        flush=True,
    )

    # A cached prefill followed by one decode token must agree with an
    # ordinary full-sequence causal forward at the final position.
    input_ids = encoded.input_ids
    attention_mask = encoded.attention_mask
    with torch.inference_mode():
        full = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        ).logits[:, -1].float()
        prefill = model(
            input_ids=input_ids[:, :-1],
            attention_mask=attention_mask[:, :-1],
            use_cache=True,
        )
        cached = model(
            input_ids=input_ids[:, -1:],
            attention_mask=attention_mask,
            past_key_values=prefill.past_key_values,
            use_cache=True,
        ).logits[:, -1].float()
    max_abs = float((full - cached).abs().max())
    mean_abs = float((full - cached).abs().mean())
    assert torch.isfinite(cached).all()
    # bf16 chunk prefill and one-token recurrence need not be bit identical.
    if mean_abs > 0.05:
        raise AssertionError(
            f"cache mismatch: mean_abs={mean_abs:.6f}, max_abs={max_abs:.6f}"
        )
    print(
        {
            "use_cache": True,
            "cached_layers": len(prefill.past_key_values),
            "mean_abs": mean_abs,
            "max_abs": max_abs,
        },
        flush=True,
    )

    # Exercise GenerationMixin itself: unlike the direct forward above it
    # creates its own Transformers DynamicCache, which is also the path used
    # by lm-eval's generate_until.
    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            max_new_tokens=1,
            do_sample=False,
            use_cache=True,
        )
    assert generated.shape[1] == input_ids.shape[1] + 1
    print({"generate_use_cache": True, "shape": tuple(generated.shape)}, flush=True)


if __name__ == "__main__":
    main()
