import argparse

import torch

from chunk_gdn_transpose_v2 import chunk_gdn_transpose_g
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from fused_hasq_bridge import fused_hasq_bridge
from fused_two_stage_gdn import fused_two_stage_gdn


def metric(a, b):
    af, bf = a.float(), b.float()
    return {
        "max": (af - bf).abs().max().item(),
        "rel": ((af - bf).norm() / bf.norm().clamp_min(1e-12)).item(),
        "cos": torch.nn.functional.cosine_similarity(
            af.flatten(), bf.flatten(), dim=0).item(),
    }


def make_inputs(B, T, H, D, M, nprev, device):
    def leaf(shape, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(shape, device=device, dtype=dtype) * scale).requires_grad_()
    q = leaf((B, T, H, D))
    k = leaf((B, T, H, D))
    slot = leaf((B, T, H, M), 0.4)
    value = leaf((B, T, H, D))
    gi = (torch.full((B, T, H), -0.01, device=device) +
          0.001 * torch.randn((B, T, H), device=device)).requires_grad_()
    go = (torch.full((B, T, H), -0.01, device=device) +
          0.001 * torch.randn((B, T, H), device=device)).requires_grad_()
    bi = torch.sigmoid(torch.randn((B, T, H), device=device)).requires_grad_()
    bo = torch.sigmoid(torch.randn((B, T, H), device=device)).requires_grad_()
    hi = leaf((B, H, D, M), 0.01, torch.float32)
    ho = leaf((B, H, M, D), 0.01, torch.float32)
    up = leaf((2 * M, M), 0.08)
    down = leaf((M, 2 * M), 0.01)
    wrs = (torch.eye(M, device=device, dtype=torch.bfloat16) +
           0.01 * torch.randn((M, M), device=device, dtype=torch.bfloat16)).requires_grad_()
    wqs = leaf((M, D), 0.01)
    prevs = [leaf((B, T, H, M), 0.2) for _ in range(nprev)]
    crosses = [leaf((M, M), 0.01) for _ in range(nprev)]
    return [q, k, slot, value, gi, bi, go, bo, hi, ho, up, down, wrs, wqs], prevs, crosses


def run_reference(xs, prevs, crosses):
    q, k, slot, value, gi, bi, go, bo, hi, ho, up, down, wrs, wqs = xs
    inner, hti = chunk_gdn_transpose_g(
        q, k, slot, gi, bi.to(q.dtype), initial_state=hi,
        output_final_state=True, scale=1.0, use_qk_l2norm_in_kernel=True)
    route, oq = fused_hasq_bridge(
        inner, q, up, down, wrs, wqs, prevs, crosses,
        temperature=1.0, residual_scale=0.01, query_scale=1.0 / 16.0,
        cross_grad_scale=0.1, route_parameter_grad_scale=0.1)
    out, hto = chunk_gated_delta_rule(
        oq, slot, value, go, bo.to(q.dtype), initial_state=ho,
        output_final_state=True, scale=1.0, use_qk_l2norm_in_kernel=True)
    return out, route, hti, hto


def run_fused(xs, prevs, crosses):
    q, k, slot, value, gi, bi, go, bo, hi, ho, up, down, wrs, wqs = xs
    return fused_two_stage_gdn(
        q, k, slot, value, gi, bi.to(q.dtype), go, bo.to(q.dtype), hi, ho,
        up, down, wrs, wqs, prevs, crosses, temperature=1.0,
        residual_scale=0.01, query_scale=1.0 / 16.0,
        cross_grad_scale=0.1, route_parameter_grad_scale=0.1,
        output_final_state=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--length", type=int, default=128)
    ap.add_argument("--heads", type=int, default=2)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--slots", type=int, default=32)
    ap.add_argument("--nprev", type=int, default=2)
    args = ap.parse_args()
    torch.manual_seed(7)
    base, pbase, cbase = make_inputs(1, args.length, args.heads, args.dim,
                                     args.slots, args.nprev, "cuda")
    fused = [x.detach().clone().requires_grad_(x.requires_grad) for x in base]
    pfused = [x.detach().clone().requires_grad_() for x in pbase]
    cfused = [x.detach().clone().requires_grad_() for x in cbase]
    yr = run_reference(base, pbase, cbase)
    yf = run_fused(fused, pfused, cfused)
    for name, a, b in zip(("out", "route", "hti", "hto"), yf, yr):
        print(name, metric(a, b))
    # Training consumes out/route; final states are detached cache outputs.
    wr = [torch.randn_like(yr[0]) * 0.01, torch.randn_like(yr[1]) * 0.01,
          torch.zeros_like(yr[2]), torch.zeros_like(yr[3])]
    lr = sum((a.float() * w.float()).sum() for a, w in zip(yr, wr))
    lf = sum((a.float() * w.float()).sum() for a, w in zip(yf, wr))
    # FLA's value-gate boundary kernel uses atomic reductions.  Its Triton
    # autotuner evaluates several configs on the first backward, so warm that
    # one-time path before collecting gradients.
    lr.backward(retain_graph=True)
    for x in base + pbase + cbase:
        x.grad = None
    lf.backward(retain_graph=True)
    for x in fused + pfused + cfused:
        x.grad = None
    lr.backward(); lf.backward()
    names = ["q", "k", "slot", "value", "gi", "bi", "go", "bo",
             "hi", "ho", "up", "down", "wrs", "wqs"]
    for name, a, b in zip(names, fused, base):
        print("grad", name, metric(a.grad, b.grad))
    for i, (a, b) in enumerate(zip(pfused, pbase)):
        print("grad prev", i, metric(a.grad, b.grad))
    for i, (a, b) in enumerate(zip(cfused, cbase)):
        print("grad cross", i, metric(a.grad, b.grad))


if __name__ == "__main__":
    main()
