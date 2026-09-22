import argparse
import time

import torch

from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from two_stage_delta_attention import two_stage_delta_attention


def timed(fn, warmup, iters):
    for _ in range(warmup):
        loss = fn()
        loss.backward()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        loss = fn()
        loss.backward()
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - start) / iters


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seq-len", type=int, default=8192)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--iters", type=int, default=5)
    args = p.parse_args()
    torch.manual_seed(1)
    b, t, h, d = 1, args.seq_len, args.heads, args.dim
    dtype, device = torch.bfloat16, "cuda"
    base = [torch.randn(b, t, h, d, device=device, dtype=dtype) for _ in range(3)]
    beta0 = torch.full((b, t, h), 0.1, device=device, dtype=dtype)
    g0 = torch.full((b, t, h), -0.01, device=device)
    h0 = torch.randn(b, h, d, d, device=device, dtype=dtype) * 0.002

    def one_gdn():
        q, k, v = [x.detach().requires_grad_(True) for x in base]
        beta = beta0.detach().requires_grad_(True)
        g = g0.detach().requires_grad_(True)
        out, _ = chunk_gated_delta_rule(
            q, k, v, g, beta, scale=1.0,
            use_qk_l2norm_in_kernel=True, output_final_state=False,
        )
        return out.float().square().mean()

    def two(gated, bridge):
        q, k, v = [x.detach().requires_grad_(True) for x in base]
        b1 = beta0.detach().requires_grad_(True)
        b2 = beta0.detach().requires_grad_(True)
        g1 = g0.detach().requires_grad_(True) if gated else None
        g2 = g0.detach().requires_grad_(True) if gated else None
        s1 = h0.detach().requires_grad_(True)
        s2 = h0.detach().requires_grad_(True)
        out, _ = two_stage_delta_attention(
            q, k, v, b1, b2, g_inner=g1, g_outer=g2,
            initial_inner=s1, initial_outer=s2, bridge=bridge,
        )
        return out.float().square().mean()

    one = timed(one_gdn, 2, args.iters)
    gated = timed(lambda: two(True, "softmax"), 2, args.iters)
    delta = timed(lambda: two(False, "softmax"), 2, args.iters)
    identity = timed(lambda: two(True, "identity"), 2, args.iters)
    print(f"B={b} T={t} H={h} D={d} forward+backward")
    print(f"one Gated DeltaNet:              {one:.3f} ms")
    print(f"two-stage gated + softmax:       {gated:.3f} ms ({gated/one:.2f}x one GDN)")
    print(f"two-stage DeltaNet + softmax:    {delta:.3f} ms ({delta/one:.2f}x one GDN)")
    print(f"two-stage gated + identity:      {identity:.3f} ms ({identity/one:.2f}x one GDN)")


if __name__ == "__main__":
    main()
