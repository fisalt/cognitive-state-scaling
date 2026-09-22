import argparse

import torch
import torch.nn.functional as F

from fused_hasq_bridge_multilevel import (
    fused_hasq_bridge8,
    fused_hasq_bridge16,
)


def clone_leaf(x):
    return x.detach().clone().requires_grad_(True)


def reference(inner, q, up, down, wrs, wqs, previous, crosses):
    p = F.softmax(inner.float(), dim=-1).to(inner.dtype)
    base = p + 0.01 * F.linear(F.gelu(F.linear(p, up)), down)
    route = base
    for source, weight in zip(previous, crosses):
        route = route * (2.0 * torch.sigmoid(F.linear(source, weight)))
    outer = F.linear(route, wrs) + F.linear(q / 16.0, wqs)
    return route, outer


def cosine(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    if a.norm() == 0 and b.norm() == 0:
        return 1.0
    return F.cosine_similarity(a, b, dim=0).item()


def run(max_levels, m, nprev):
    torch.manual_seed(1234 + m + nprev)
    dtype = torch.bfloat16
    shape = (1, 8, 2, m)
    q_shape = (1, 8, 2, 256)
    raw = [
        torch.randn(shape, device="cuda", dtype=dtype) * 0.2,
        torch.randn(q_shape, device="cuda", dtype=dtype) * 0.2,
        torch.randn(2 * m, m, device="cuda", dtype=dtype) * 0.02,
        torch.randn(m, 2 * m, device="cuda", dtype=dtype) * 0.02,
        torch.randn(m, m, device="cuda", dtype=dtype) * 0.02,
        torch.randn(m, 256, device="cuda", dtype=dtype) * 0.02,
    ]
    raw_previous = [
        torch.randn(shape, device="cuda", dtype=dtype) * 0.2
        for _ in range(nprev)
    ]
    raw_crosses = [
        torch.randn(m, m, device="cuda", dtype=dtype) * 0.02
        for _ in range(nprev)
    ]
    upstream = [
        torch.randn(shape, device="cuda", dtype=dtype) * 0.1,
        torch.randn(shape, device="cuda", dtype=dtype) * 0.1,
    ]

    ref = [clone_leaf(x) for x in raw]
    ref_previous = [clone_leaf(x) for x in raw_previous]
    ref_crosses = [clone_leaf(x) for x in raw_crosses]
    ref_route, ref_outer = reference(
        *ref, ref_previous, ref_crosses)
    (ref_route * upstream[0] + ref_outer * upstream[1]).sum().backward()

    fused = [clone_leaf(x) for x in raw]
    fused_previous = [clone_leaf(x) for x in raw_previous]
    fused_crosses = [clone_leaf(x) for x in raw_crosses]
    op = fused_hasq_bridge8 if max_levels == 8 else fused_hasq_bridge16
    route, outer = op(
        *fused, fused_previous, fused_crosses,
        temperature=1.0, residual_scale=0.01, query_scale=1.0 / 16.0,
        cross_grad_scale=1.0, route_parameter_grad_scale=1.0,
    )
    (route * upstream[0] + outer * upstream[1]).sum().backward()

    ref_tensors = [*ref, *ref_previous, *ref_crosses]
    fused_tensors = [*fused, *fused_previous, *fused_crosses]
    grad_cos = [cosine(a.grad, b.grad) for a, b in zip(ref_tensors, fused_tensors)]
    result = {
        "levels": max_levels,
        "m": m,
        "nprev": nprev,
        "route_max_abs": (ref_route - route).float().abs().max().item(),
        "outer_max_abs": (ref_outer - outer).float().abs().max().item(),
        "route_cos": cosine(ref_route, route),
        "outer_cos": cosine(ref_outer, outer),
        "min_grad_cos": min(grad_cos),
        "finite": bool(
            torch.isfinite(route).all() and torch.isfinite(outer).all()
            and all(torch.isfinite(x.grad).all() for x in fused_tensors)
        ),
    }
    print(result, flush=True)
    if (
        not result["finite"]
        or result["route_cos"] < 0.999
        or result["outer_cos"] < 0.999
        or result["min_grad_cos"] < 0.985
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--levels", type=int, choices=(8, 16), required=True)
    parser.add_argument("--m", type=int, choices=(64, 128, 256, 512), required=True)
    parser.add_argument("--nprev", type=int, required=True)
    args = parser.parse_args()
    if not 0 <= args.nprev < args.levels:
        parser.error("nprev must be in [0, levels)")
    run(args.levels, args.m, args.nprev)
