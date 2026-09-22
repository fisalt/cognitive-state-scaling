import argparse
import time

import torch

from linear_state_attention_chunk import chunkwise_recurrent_state_attention
from fla.ops.gated_delta_rule import chunk_gated_delta_rule


def bench(fn, warmup, iters):
    for _ in range(warmup):
        fn().backward()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn().backward()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seq-len", type=int, default=8192)
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--iters", type=int, default=3)
    args = p.parse_args()
    b, h, n, d, m = args.batch, args.heads, args.seq_len, 128, 64
    dtype, device = torch.bfloat16, "cuda"
    data = [torch.randn(b, h, n, d, device=device, dtype=dtype) for _ in range(3)]
    states = [torch.randn(b, h, m, d, device=device, dtype=torch.float32) for _ in range(2)]
    l0 = torch.ones(b, h, m, device=device)

    def rsa():
        q, k, v, sk, sv = [x.detach().requires_grad_(True) for x in (*data, *states)]
        o, st = chunkwise_recurrent_state_attention(q, k, v, sk, sv, l0, chunk_size=args.chunk)
        return o.float().square().mean() + 1e-5 * (st.sk.square().mean() + st.sv.square().mean())

    # Equal total state elements: RSA has two 64x128 states, GDN one 128x128.
    qg, kg, vg = [torch.randn(b, n, h, d, device=device, dtype=dtype) for _ in range(3)]
    g = torch.nn.functional.logsigmoid(torch.randn(b, n, h, device=device)).float()
    beta = torch.sigmoid(torch.randn(b, n, h, device=device, dtype=dtype))

    def gdn():
        xs = [x.detach().requires_grad_(True) for x in (qg, kg, vg, g, beta)]
        o, st = chunk_gated_delta_rule(*xs, output_final_state=True, head_first=False)
        return o.float().square().mean() + 1e-5 * st.square().mean()

    rt = bench(rsa, 2, args.iters)
    gt = bench(gdn, 2, args.iters)
    peak = torch.cuda.max_memory_allocated() / 2**20
    print(f"B={b} H={h} N={n} D={d} M={m} chunk={args.chunk}")
    print(f"RSA chunk fwd+bwd: {rt*1e3:.3f} ms")
    print(f"GatedDelta fwd+bwd: {gt*1e3:.3f} ms")
    print(f"ratio: {rt/gt:.2f}x  peak_allocated={peak:.1f} MiB")


if __name__ == "__main__":
    main()
