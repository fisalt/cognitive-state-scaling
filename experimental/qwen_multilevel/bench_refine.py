import argparse
import time

import torch

from linear_state_attention_chunk import parallel_refine_recurrent_state_attention
from fla.ops.gated_delta_rule import chunk_gated_delta_rule


def timed(fn, warmup=2, iters=5):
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
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--refinements", type=int, default=0)
    p.add_argument("--iters", type=int, default=3)
    args = p.parse_args()
    b, h, n, d, m = 1, 8, args.seq_len, 128, 64
    dt = torch.bfloat16
    q, k, v = [torch.randn(b, h, n, d, device="cuda", dtype=dt) for _ in range(3)]
    sk, sv = [torch.randn(b, h, m, d, device="cuda", dtype=torch.float32) for _ in range(2)]
    l = torch.ones(b, h, m, device="cuda")

    def rsa():
        xs = [x.detach().requires_grad_(True) for x in (q, k, v, sk, sv)]
        o, st = parallel_refine_recurrent_state_attention(
            *xs[:3], *xs[3:], l, refinements=args.refinements,
        )
        return o.float().square().mean() + 1e-5 * (st.sk.square().mean() + st.sv.square().mean())

    qg, kg, vg = [torch.randn(b, n, h, d, device="cuda", dtype=dt) for _ in range(3)]
    g = torch.nn.functional.logsigmoid(torch.randn(b, n, h, device="cuda")).float()
    beta = torch.sigmoid(torch.randn(b, n, h, device="cuda", dtype=dt))

    def gdn():
        xs = [x.detach().requires_grad_(True) for x in (qg, kg, vg, g, beta)]
        o, st = chunk_gated_delta_rule(*xs, output_final_state=True)
        return o.float().square().mean() + 1e-5 * st.square().mean()

    rt = timed(rsa, iters=args.iters)
    gt = timed(gdn, iters=args.iters)
    print(f"N={n} refinements={args.refinements} RSA={rt*1e3:.3f}ms GDN={gt*1e3:.3f}ms ratio={rt/gt:.2f}x", flush=True)


if __name__ == "__main__":
    main()
