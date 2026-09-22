import argparse
import time

import torch

from linear_state_attention_triton_v3_cache import triton_recurrent_suffix_autograd
from linear_state_attention_chunk import (
    chunkwise_recurrent_state_attention,
    parallel_refine_recurrent_state_attention,
)
from fla.ops.gated_delta_rule import chunk_gated_delta_rule


def bench(fn, warmup=2, iters=5):
    for _ in range(warmup):
        loss = fn()
        loss.backward()
    torch.cuda.synchronize()
    begin = time.perf_counter()
    for _ in range(iters):
        loss = fn()
        loss.backward()
    torch.cuda.synchronize()
    return (time.perf_counter() - begin) / iters


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--slots", type=int, default=64)
    p.add_argument("--chunk", type=int, default=32)
    p.add_argument("--iters", type=int, default=3)
    args = p.parse_args()
    device = "cuda"
    dtype = torch.bfloat16
    b, h, n, d, m = args.batch, args.heads, args.seq_len, args.dim, args.slots
    torch.manual_seed(1)
    q0 = torch.randn(b, h, n, d, device=device, dtype=dtype)
    k0 = torch.randn_like(q0)
    v0 = torch.randn_like(q0)
    sk00 = torch.randn(b, h, m, d, device=device, dtype=torch.float32)
    sv00 = torch.randn_like(sk00)
    l00 = torch.ones(b, h, m, device=device, dtype=torch.float32)

    def rsa_step():
        q, k, v, sk, sv = (x.detach().requires_grad_(True) for x in (q0, k0, v0, sk00, sv00))
        o, skf, svf, lf = triton_recurrent_suffix_autograd(
            q, k, v, sk, sv, l00, chunk_size=min(args.chunk, 64),
            routing_scale=d**-0.5, output_scale=d**-0.5,
        )
        return o.float().square().mean() + 1e-5 * (skf.square().mean() + svf.square().mean())

    def chunk_step():
        q, k, v, sk, sv = (x.detach().requires_grad_(True) for x in (q0, k0, v0, sk00, sv00))
        o, state = chunkwise_recurrent_state_attention(
            q, k, v, sk, sv, l00, chunk_size=args.chunk,
            routing_scale=d**-0.5, output_scale=d**-0.5,
        )
        return o.float().square().mean() + 1e-5 * (state.sk.square().mean() + state.sv.square().mean())

    def refine_step():
        q, k, v, sk, sv = (x.detach().requires_grad_(True) for x in (q0, k0, v0, sk00, sv00))
        o, state = parallel_refine_recurrent_state_attention(
            q, k, v, sk, sv, l00, refinements=1,
            routing_scale=d**-0.5, output_scale=d**-0.5,
        )
        return o.float().square().mean() + 1e-5 * (state.sk.square().mean() + state.sv.square().mean())

    # Gated DeltaNet uses [B,T,H,K/V]. Match recurrent-state size M*D.
    # One D*D DeltaNet state equals the two M*D RSA states when D=2M.
    qg0 = torch.randn(b, n, h, d, device=device, dtype=dtype)
    kg0 = torch.randn_like(qg0)
    vg0 = torch.randn(b, n, h, d, device=device, dtype=dtype)
    gg0 = torch.nn.functional.logsigmoid(torch.randn(b, n, h, device=device)).float()
    bg0 = torch.sigmoid(torch.randn(b, n, h, device=device, dtype=dtype))

    def gdn_step():
        q, k, v, g, beta = (x.detach().requires_grad_(True) for x in (qg0, kg0, vg0, gg0, bg0))
        o, state = chunk_gated_delta_rule(
            q, k, v, g, beta, scale=d**-0.5,
            output_final_state=True, head_first=False,
        )
        return o.float().square().mean() + 1e-5 * state.square().mean()

    rsa = bench(rsa_step, iters=args.iters)
    chunked = bench(chunk_step, iters=args.iters)
    refined = bench(refine_step, iters=args.iters)
    gdn = bench(gdn_step, iters=args.iters)
    print(f"B={b} H={h} N={n} D={d} M={m} chunk={args.chunk}")
    print(f"RSA exact train: {rsa*1e3:.3f} ms")
    print(f"RSA chunk train: {chunked*1e3:.3f} ms")
    print(f"RSA refine train:{refined*1e3:8.3f} ms")
    print(f"GatedDeltaNet:   {gdn*1e3:.3f} ms")
    print(f"exact/GDN:       {rsa/gdn:.2f}x")
    print(f"chunk/GDN:       {chunked/gdn:.2f}x")
    print(f"refine/GDN:      {refined/gdn:.2f}x")


if __name__ == "__main__":
    main()
