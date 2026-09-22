import argparse
import time

import torch
import torch.nn.functional as F

from fused_hasq_bridge import fused_hasq_bridge


def scale_gradient(x, scale):
    return x.detach() + scale * (x - x.detach())


def torch_bridge(inner, q, up, down, wrs, wqs, previous, crosses,
                 temperature=1.0, residual_scale=0.01, query_scale=1/16,
                 cross_grad_scale=0.1, route_parameter_grad_scale=0.1):
    p = F.softmax(inner.float() / temperature, dim=-1).to(inner.dtype)
    route = p + residual_scale * F.linear(F.gelu(F.linear(p, up)), down)
    for prev, cross in zip(previous, crosses):
        route = route * (2 * torch.sigmoid(F.linear(
            scale_gradient(prev, cross_grad_scale), cross)))
    outer = F.linear(route, scale_gradient(wrs, route_parameter_grad_scale))
    outer = outer + F.linear(q * query_scale, wqs)
    return route, outer


def metric(a, b):
    af, bf = a.float(), b.float()
    return {
        "max": (af - bf).abs().max().item(),
        "rel": ((af - bf).norm() / bf.norm().clamp_min(1e-12)).item(),
        "cos": F.cosine_similarity(af.flatten(), bf.flatten(), dim=0).item(),
    }


def make_leaf(shape, dtype, scale=0.02):
    return (torch.randn(shape, device="cuda", dtype=dtype) * scale).requires_grad_()


def clone_leaf(x):
    return x.detach().clone().requires_grad_()


def correctness(level, dtype, length):
    torch.manual_seed(100 + level)
    b, t, h, m, d = 1, length, 2, 64, 128
    inner = make_leaf((b, t, h, m), dtype, 0.5)
    q = make_leaf((b, t, h, d), dtype, 0.5)
    up = make_leaf((2*m, m), dtype)
    down = make_leaf((m, 2*m), dtype)
    wrs = torch.eye(m, device="cuda", dtype=dtype).requires_grad_()
    wqs = make_leaf((m, d), dtype, 0.005)
    previous = [make_leaf((b, t, h, m), dtype, 0.5) for _ in range(level)]
    crosses = [make_leaf((m, m), dtype, 0.01) for _ in range(level)]
    source = [inner, q, up, down, wrs, wqs, *previous, *crosses]
    ref = [clone_leaf(x) for x in source]
    ri, rq, rup, rdown, rwrs, rwqs = ref[:6]
    rprev = ref[6:6+level]
    rcross = ref[6+level:]

    route, outer = fused_hasq_bridge(
        inner, q, up, down, wrs, wqs, previous, crosses)
    route_ref, outer_ref = torch_bridge(
        ri, rq, rup, rdown, rwrs, rwqs, rprev, rcross)
    print(f"level={level} route", metric(route, route_ref),
          "outer", metric(outer, outer_ref))

    dr = torch.randn_like(route)
    do = torch.randn_like(outer)
    (route.float()*dr.float()).sum().add((outer.float()*do.float()).sum()).backward()
    (route_ref.float()*dr.float()).sum().add((outer_ref.float()*do.float()).sum()).backward()
    names = ["inner", "q", "up", "down", "wrs", "wqs"]
    names += [f"prev{i}" for i in range(level)] + [f"cross{i}" for i in range(level)]
    for name, actual, expected in zip(names, source, ref):
        print(f"  grad {name:7s}", metric(actual.grad, expected.grad))
        assert torch.isfinite(actual.grad).all()


def benchmark(level, dtype, length, heads, iters):
    torch.manual_seed(200 + level)
    b, t, h, m, d = 1, length, heads, 64, 128
    tensors = [
        make_leaf((b, t, h, m), dtype, 0.5),
        make_leaf((b, t, h, d), dtype, 0.5),
        make_leaf((2*m, m), dtype), make_leaf((m, 2*m), dtype),
        torch.eye(m, device="cuda", dtype=dtype).requires_grad_(),
        make_leaf((m, d), dtype, 0.005),
    ]
    previous = [make_leaf((b, t, h, m), dtype, 0.5) for _ in range(level)]
    crosses = [make_leaf((m, m), dtype, 0.01) for _ in range(level)]
    inner, q, up, down, wrs, wqs = tensors

    def run_fused(backward=False):
        route, outer = fused_hasq_bridge(
            inner, q, up, down, wrs, wqs, previous, crosses)
        if backward:
            torch.autograd.backward((route, outer), (torch.ones_like(route), torch.ones_like(outer)))

    def run_torch(backward=False):
        route, outer = torch_bridge(
            inner, q, up, down, wrs, wqs, previous, crosses)
        if backward:
            torch.autograd.backward((route, outer), (torch.ones_like(route), torch.ones_like(outer)))

    for fn in (run_fused, run_torch):
        for _ in range(3):
            fn(False)
        torch.cuda.synchronize()
    for backward in (False, True):
        rows = []
        for name, fn in (("torch", run_torch), ("fused", run_fused)):
            for x in tensors + previous + crosses:
                x.grad = None
            for _ in range(3):
                fn(backward)
                for x in tensors + previous + crosses:
                    x.grad = None
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(iters):
                fn(backward)
                for x in tensors + previous + crosses:
                    x.grad = None
            torch.cuda.synchronize()
            rows.append((name, (time.perf_counter()-start)*1e3/iters))
        values = dict(rows)
        print("benchmark", "fwd+bwd" if backward else "fwd", rows,
              "speedup", values["torch"] / values["fused"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    p.add_argument("--length", type=int, default=17)
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--skip-correctness", action="store_true")
    p.add_argument("--only-level", type=int, choices=range(4))
    p.add_argument("--bench-length", type=int, default=512)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--iters", type=int, default=20)
    args = p.parse_args()
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    if not args.skip_correctness:
        levels = range(4) if args.only_level is None else (args.only_level,)
        for level in levels:
            correctness(level, dtype, args.length)
    if args.benchmark:
        benchmark(3, dtype, args.bench_length, args.heads, args.iters)


if __name__ == "__main__":
    main()
