import argparse
import statistics
import time

import torch
import torch.nn.functional as F
import triton

from chunk_o_residual import chunk_fwd_o_residual
from fla.ops.common.chunk_o import chunk_fwd_o


def metric(a, b):
    a, b = a.float(), b.float()
    return {
        "max": (a - b).abs().max().item(),
        "rel": ((a - b).norm() / b.norm().clamp_min(1e-12)).item(),
        "cos": F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item(),
    }


def bench(fn, warmup, iters):
    values = []
    for i in range(warmup + iters):
        torch.cuda.synchronize(); start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        if i >= warmup:
            values.append((time.perf_counter() - start) * 1000)
    return statistics.median(values)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--length", type=int, default=8192)
    p.add_argument("--heads", type=int, default=32)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=20)
    a = p.parse_args()
    torch.manual_seed(7)
    b, t, h, k, v, bt = 1, a.length, a.heads, 64, 128, 64
    nt = triton.cdiv(t, bt)
    q = torch.randn(b, t, h, k, device="cuda", dtype=torch.bfloat16)
    key = torch.randn_like(q)
    value = torch.randn(b, t, h, v, device="cuda", dtype=torch.bfloat16)
    state = torch.randn(b * nt, h, k, v, device="cuda", dtype=torch.bfloat16) * .01
    gate = (-torch.rand(b, t // bt, bt, h, device="cuda") * .02).cumsum(2).view(b, t, h)
    residual_key = torch.randn_like(value)
    residual_value = torch.randn_like(value)

    def reference():
        out = chunk_fwd_o(q, key, value, state, g=gate, scale=1.0)
        return out, residual_key - out, residual_value - out

    def fused():
        return chunk_fwd_o_residual(
            q, key, value, state, residual_key, residual_value, g=gate, scale=1.0)

    ref = reference(); got = fused()
    print("correctness", [metric(x, y) for x, y in zip(got, ref)])
    tr = bench(reference, a.warmup, a.iters)
    tf = bench(fused, a.warmup, a.iters)
    print("performance", {"reference_ms": tr, "fused_ms": tf, "speedup": tr / tf})


if __name__ == "__main__":
    main()
