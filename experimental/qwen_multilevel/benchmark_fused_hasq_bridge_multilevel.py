import argparse

import torch
import torch.nn.functional as F
import triton

from fused_hasq_bridge_multilevel import fused_hasq_bridge8, fused_hasq_bridge16


def eager(inner, q, up, down, wrs, wqs, previous, crosses):
    p = F.softmax(inner.float(), dim=-1).to(inner.dtype)
    route = p + 0.01 * F.linear(F.gelu(F.linear(p, up)), down)
    for source, weight in zip(previous, crosses):
        route = route * (2.0 * torch.sigmoid(F.linear(source, weight)))
    outer = F.linear(route, wrs) + F.linear(q / 16.0, wqs)
    return route, outer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--levels", type=int, choices=(8, 16), required=True)
    parser.add_argument("--m", type=int, choices=(128, 256, 512), required=True)
    parser.add_argument("--n", type=int, default=4096)
    args = parser.parse_args()
    p = args.levels - 1
    m, d, n = args.m, 256, args.n
    dtype = torch.bfloat16
    torch.manual_seed(1)
    tensors = [
        torch.randn(n, m, device="cuda", dtype=dtype, requires_grad=True),
        torch.randn(n, d, device="cuda", dtype=dtype, requires_grad=True),
        torch.randn(2 * m, m, device="cuda", dtype=dtype, requires_grad=True) * 0.01,
        torch.randn(m, 2 * m, device="cuda", dtype=dtype, requires_grad=True) * 0.01,
        torch.randn(m, m, device="cuda", dtype=dtype, requires_grad=True) * 0.01,
        torch.randn(m, d, device="cuda", dtype=dtype, requires_grad=True) * 0.01,
    ]
    # Multiplication above creates non-leaf parameters; detach once for a fair
    # grad-to-none benchmark.
    tensors = [x.detach().requires_grad_(True) for x in tensors]
    previous = [
        torch.randn(n, m, device="cuda", dtype=dtype, requires_grad=True)
        for _ in range(p)
    ]
    crosses = [
        (torch.randn(m, m, device="cuda", dtype=dtype) * 0.01)
        .detach().requires_grad_(True)
        for _ in range(p)
    ]
    upstream = [
        torch.randn(n, m, device="cuda", dtype=dtype),
        torch.randn(n, m, device="cuda", dtype=dtype),
    ]
    op = fused_hasq_bridge8 if args.levels == 8 else fused_hasq_bridge16

    def fused_forward():
        return op(
            *tensors, previous, crosses,
            cross_grad_scale=1.0, route_parameter_grad_scale=1.0,
        )

    def eager_forward():
        return eager(*tensors, previous, crosses)

    leaves = [*tensors, *previous, *crosses]

    def fused_fb():
        route, outer = fused_forward()
        (route * upstream[0] + outer * upstream[1]).sum().backward()

    def eager_fb():
        route, outer = eager_forward()
        (route * upstream[0] + outer * upstream[1]).sum().backward()

    # Compile all kernels before timing.
    fused_fb()
    for leaf in leaves:
        leaf.grad = None
    eager_fb()
    for leaf in leaves:
        leaf.grad = None
    fused_fwd_ms = triton.testing.do_bench(
        fused_forward, warmup=20, rep=50)
    eager_fwd_ms = triton.testing.do_bench(
        eager_forward, warmup=20, rep=50)
    fused_fb_ms = triton.testing.do_bench(
        fused_fb, warmup=20, rep=30, grad_to_none=leaves)
    eager_fb_ms = triton.testing.do_bench(
        eager_fb, warmup=20, rep=30, grad_to_none=leaves)
    print({
        "levels": args.levels,
        "m": m,
        "n": n,
        "fused_fwd_ms": fused_fwd_ms,
        "eager_fwd_ms": eager_fwd_ms,
        "fwd_speedup": eager_fwd_ms / fused_fwd_ms,
        "fused_fb_ms": fused_fb_ms,
        "eager_fb_ms": eager_fb_ms,
        "fb_speedup": eager_fb_ms / fused_fb_ms,
    }, flush=True)


if __name__ == "__main__":
    main()
