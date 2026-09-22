import argparse
import time
import torch

from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from linear_state_attention_chunk import chunkwise_recurrent_state_attention
from linear_state_attention_triton_v3_cache import triton_recurrent_suffix_autograd
from linear_state_attention_triton_v4 import triton_true_chunkwise_rsa


def bench(fn, warmup=2, iters=3):
    for _ in range(warmup):
        fn().backward()
    torch.cuda.synchronize()
    begin = time.perf_counter()
    for _ in range(iters):
        fn().backward()
    torch.cuda.synchronize()
    return (time.perf_counter() - begin) / iters


def bench_forward(fn, warmup=2, iters=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    begin = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - begin) / iters


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seq-len", type=int, default=8192)
    p.add_argument("--chunk", type=int, default=64)
    p.add_argument("--iters", type=int, default=3)
    p.add_argument("--all", action="store_true")
    args = p.parse_args()
    b, h, t, d, m = 1, 8, args.seq_len, 128, 64
    dt = torch.bfloat16
    q, k, v = [torch.randn(b, h, t, d, device="cuda", dtype=dt) for _ in range(3)]
    sk, sv = [torch.randn(b, h, m, d, device="cuda") for _ in range(2)]
    l0 = torch.ones(b, h, m, device="cuda")

    def loss_for(op):
        xs = [x.detach().requires_grad_(True) for x in (q, k, v, sk, sv, l0)]
        o, state = op(*xs[:3], *xs[3:5], xs[5])
        return o.float().square().mean() + 1e-5 * (state.sk.square().mean() + state.sv.square().mean() + state.l.square().mean())

    def v4():
        return loss_for(lambda *x: triton_true_chunkwise_rsa(*x, chunk_size=args.chunk))

    def torch_chunk():
        return loss_for(lambda *x: chunkwise_recurrent_state_attention(*x, chunk_size=args.chunk, routing_scale=d**-0.5, output_scale=d**-0.5))

    def exact():
        xs = [x.detach().requires_grad_(True) for x in (q, k, v, sk, sv, l0)]
        o, skf, svf, lf = triton_recurrent_suffix_autograd(*xs, chunk_size=64, routing_scale=d**-0.5, output_scale=d**-0.5)
        return o.float().square().mean() + 1e-5 * (skf.square().mean() + svf.square().mean() + lf.square().mean())

    qg, kg, vg = [torch.randn(b, t, h, d, device="cuda", dtype=dt) for _ in range(3)]
    gg = torch.nn.functional.logsigmoid(torch.randn(b, t, h, device="cuda"))
    beta = torch.sigmoid(torch.randn(b, t, h, device="cuda", dtype=dt))
    def gdn():
        xs = [x.detach().requires_grad_(True) for x in (qg, kg, vg, gg, beta)]
        o, st = chunk_gated_delta_rule(*xs, output_final_state=True)
        return o.float().square().mean() + 1e-5 * st.square().mean()

    torch.cuda.reset_peak_memory_stats()
    vf = bench_forward(lambda: triton_true_chunkwise_rsa(q, k, v, sk, sv, l0, chunk_size=args.chunk), iters=max(args.iters, 5))
    vt = bench(v4, iters=args.iters)
    vm = torch.cuda.max_memory_allocated() / 2**20
    gt = bench(gdn, iters=args.iters)
    print(f"B={b} H={h} T={t} D={d} M={m} chunk={args.chunk}")
    print(f"Triton-v4 true RSA: fwd={vf*1e3:.3f} ms fwd+bwd={vt*1e3:.3f} ms peak={vm:.1f} MiB")
    print(f"Gated DeltaNet:     {gt*1e3:.3f} ms ratio={vt/gt:.2f}x")
    if args.all:
        tt = bench(torch_chunk, warmup=1, iters=args.iters)
        et = bench(exact, warmup=1, iters=args.iters)
        print(f"Torch chunk RSA:    {tt*1e3:.3f} ms speedup={tt/vt:.2f}x")
        print(f"Exact Triton v3:    {et*1e3:.3f} ms speedup={et/vt:.2f}x")


if __name__ == "__main__":
    main()
