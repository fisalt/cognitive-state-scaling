"""Tensor loading and MLP helpers for the RoPE teacher."""
from pathlib import Path
import os
import json
import numpy as np
import torch
from safetensors import safe_open

root = Path(os.environ["QWEN_SNAPSHOT"])
files = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]


def get(name):
    k = "model." + name + ".weight"
    with safe_open(root / files[k], framework="pt", device="cpu") as f:
        return f.get_tensor(k).cuda()


def rms(x, w):
    t = x.float()
    return (t * torch.rsqrt(t.square().mean(-1, keepdim=True) + 1.0e-6)).bfloat16() * w


def tokens(start, n):
    a = np.memmap(os.environ["FINEWEB_U24"], dtype=np.uint8, mode="r").reshape(-1, 3)
    assert len(a) >= start + n
    return torch.as_tensor(
        a[start : start + n].astype("i4") @ np.array([1, 256, 65536], dtype="i4"),
        device="cuda",
        dtype=torch.long,
    )


def weights(i):
    return [
        get(f"layers.{i}." + n)
        for n in (
            "input_layernorm",
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.q_norm",
            "self_attn.k_norm",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
            "post_attention_layernorm",
        )
    ]


def finish(x, o, w):
    y = x + o.reshape(len(x), 4096).bfloat16() @ w[6].T
    f = rms(y, w[10])
    return y + (torch.nn.functional.silu(f @ w[7].T) * (f @ w[8].T)) @ w[9].T
