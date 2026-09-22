import argparse
import copy
import statistics
import time

import torch

from multi_level_two_stage_delta_attention import MultiLevelTwoStageDeltaAttention


def make_module(heads, kv_heads, dim, slots):
    return MultiLevelTwoStageDeltaAttention(
        head_dim=dim,
        num_heads=heads,
        num_kv_heads=kv_heads,
        levels=4,
        slot_sizes=(slots,) * 4,
        mode="gated",
        bridge="softmax",
        execution="fused",
        control_grad_scale=1.0,
        state_grad_scale=1.0,
    ).cuda().to(torch.bfloat16)


def set_mode(module, name):
    module.phase2_enabled = name != "phase1"
    module.phase2_dual_enabled = name in ("dual", "both", "direct", "direct_noslot")
    module.phase2_residual_enabled = name in ("residual", "both", "direct", "direct_noslot")
    module.phase2_direct_residual = name in ("direct", "direct_noslot")
    module.phase2_fused_next_slot = name != "direct_noslot"


def clear(module, tensors):
    for p in module.parameters():
        p.grad = None
    for x in tensors:
        x.grad = None


def bench(module, base, backward, warmup, iters):
    values = []
    for i in range(warmup + iters):
        clear(module, base)
        q, k, v = [x.detach().clone().requires_grad_(backward) for x in base]
        torch.cuda.synchronize()
        start = time.perf_counter()
        if backward:
            out, _ = module(q, k, v)
            out.float().square().mean().backward()
        else:
            with torch.no_grad():
                module(q, k, v)
        torch.cuda.synchronize()
        if i >= warmup:
            values.append((time.perf_counter() - start) * 1000)
    return statistics.median(values)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--length", type=int, default=512)
    p.add_argument("--heads", type=int, default=32)
    p.add_argument("--kv-heads", type=int, default=8)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--slots", type=int, default=64)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--iters", type=int, default=5)
    p.add_argument("--modes", nargs="+", choices=("phase1", "residual", "dual", "both", "direct", "direct_noslot"),
                   default=("phase1", "residual", "dual", "both"))
    a = p.parse_args()
    torch.manual_seed(19)
    reference = make_module(a.heads, a.kv_heads, a.dim, a.slots)
    base = [torch.randn(1, a.heads, a.length, a.dim, device="cuda", dtype=torch.bfloat16)
            for _ in range(3)]
    results = {}
    modes = list(dict.fromkeys(["phase1", *a.modes]))
    for name in modes:
        module = copy.deepcopy(reference)
        set_mode(module, name)
        # Compile and autotune both paths before timing. This also avoids the
        # first-call atomic accumulation issue in the GDN backward autotuner.
        for backward in (False, True):
            results[(name, backward)] = bench(module, base, backward, a.warmup, a.iters)
        del module
        torch.cuda.empty_cache()
    phase1_fwd = results[("phase1", False)]
    phase1_bwd = results[("phase1", True)]
    for name in modes:
        fwd = results[(name, False)]
        total = results[(name, True)]
        print(name, {
            "fwd_ms": fwd,
            "fwd_speedup": phase1_fwd / fwd,
            "fwd_bwd_ms": total,
            "fwd_bwd_speedup": phase1_bwd / total,
        })


if __name__ == "__main__":
    main()
