import argparse
import time

import torch

from linear_state_attention_chunk import fast_static_abc_state_attention
from linear_state_attention_triton_v3_cache import triton_recurrent_suffix_autograd
from fla.ops.gated_delta_rule import chunk_gated_delta_rule


def bench(fn, warmup=2, iters=5):
    for _ in range(warmup):
        fn().backward()
    torch.cuda.synchronize()
    begin = time.perf_counter()
    for _ in range(iters):
        fn().backward()
    torch.cuda.synchronize()
    return (time.perf_counter() - begin) / iters


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seq-len", type=int, default=8192)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--iters", type=int, default=5)
    p.add_argument("--final-state", action="store_true")
    p.add_argument("--exact", action="store_true")
    args = p.parse_args()
    b, h, n, d, m = args.batch, args.heads, args.seq_len, 128, 64
    dt = torch.bfloat16
    q, k, v = [torch.randn(b, h, n, d, device="cuda", dtype=dt) for _ in range(3)]
    sk, sv = [torch.randn(b, h, m, d, device="cuda", dtype=torch.float32) for _ in range(2)]
    rsa_g = -(torch.rand(b, h, n, device="cuda", dtype=torch.float32) * 0.01 + 0.001)

    def rsa():
        xs = [x.detach().requires_grad_(True) for x in (q, k, v, sk, sv)]
        o, st = fast_static_abc_state_attention(
            *xs[:3], *xs[3:], output_final_state=args.final_state,
        )
        loss = o.float().square().mean()
        if args.final_state:
            loss = loss + 1e-5 * (st.sk.square().mean() + st.sv.square().mean())
        return loss

    def exact():
        xs = [x.detach().requires_grad_(True) for x in (q, k, v, sk, sv)]
        l0 = torch.ones((b, h, m), device="cuda", dtype=torch.float32)
        o, skf, svf, _ = triton_recurrent_suffix_autograd(
            *xs[:3], *xs[3:], l0, chunk_size=64,
            routing_scale=d**-0.5, output_scale=d**-0.5,
        )
        loss = o.float().square().mean()
        if args.final_state:
            loss = loss + 1e-5 * (skf.square().mean() + svf.square().mean())
        return loss

    def gated_rsa():
        xs = [x.detach().requires_grad_(True) for x in (q, k, v, sk, sv, rsa_g)]
        o, st = fast_static_abc_state_attention(
            *xs[:3], *xs[3:5], log_decay=xs[5], output_final_state=args.final_state,
        )
        loss = o.float().square().mean()
        if args.final_state:
            loss = loss + 1e-5 * (st.sk.square().mean() + st.sv.square().mean())
        return loss

    qg, kg, vg = [torch.randn(b, n, h, d, device="cuda", dtype=dt) for _ in range(3)]
    g = torch.nn.functional.logsigmoid(torch.randn(b, n, h, device="cuda")).float()
    beta = torch.sigmoid(torch.randn(b, n, h, device="cuda", dtype=dt))

    def gdn():
        xs = [x.detach().requires_grad_(True) for x in (qg, kg, vg, g, beta)]
        o, st = chunk_gated_delta_rule(*xs, output_final_state=args.final_state)
        loss = o.float().square().mean()
        if args.final_state:
            loss = loss + 1e-5 * st.square().mean()
        return loss

    torch.cuda.reset_peak_memory_stats()
    rt = bench(rsa, iters=args.iters)
    rsa_mem = torch.cuda.max_memory_allocated() / 2**20
    torch.cuda.reset_peak_memory_stats()
    grt = bench(gated_rsa, iters=args.iters)
    gated_rsa_mem = torch.cuda.max_memory_allocated() / 2**20
    et = None
    if args.exact:
        torch.cuda.reset_peak_memory_stats()
        et = bench(exact, warmup=1, iters=args.iters)
    torch.cuda.reset_peak_memory_stats()
    gt = bench(gdn, iters=args.iters)
    gdn_mem = torch.cuda.max_memory_allocated() / 2**20
    print(f"B={b} H={h} N={n} D={d} M={m}")
    print(f"RSA-ABC fwd+bwd: {rt*1e3:.3f} ms, peak={rsa_mem:.1f} MiB")
    print(f"Gated RSA f+b:   {grt*1e3:.3f} ms, peak={gated_rsa_mem:.1f} MiB")
    print(f"GatedDelta f+b:  {gt*1e3:.3f} ms, peak={gdn_mem:.1f} MiB")
    print(f"ratios: RSA/GDN={rt/gt:.2f}x, GatedRSA/GDN={grt/gt:.2f}x, gate overhead={grt/rt:.2f}x")
    if et is not None:
        print(f"RSA exact fwd+bwd: {et*1e3:.3f} ms; exact/fast={et/rt:.2f}x")


if __name__ == "__main__":
    main()
