import argparse

import torch

from benchmark_phase2_modes import bench, make_module, set_mode
from multi_level_two_stage_delta_attention import MultiLevelTwoStageDeltaAttention


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--length", type=int, default=8192)
    parser.add_argument("--heads", type=int, default=32)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=5)
    args = parser.parse_args()
    torch.manual_seed(53)
    base = [
        torch.randn(1, args.heads, args.length, args.dim,
                    device="cuda", dtype=torch.bfloat16)
        for _ in range(3)
    ]

    four64 = make_module(args.heads, args.kv_heads, args.dim, 64)
    set_mode(four64, "direct_noslot")
    one256 = MultiLevelTwoStageDeltaAttention(
        head_dim=args.dim,
        num_heads=args.heads,
        num_kv_heads=args.kv_heads,
        levels=1,
        slot_sizes=(256,),
        mode="gated",
        bridge="softmax",
        execution="unrolled",
        control_grad_scale=1.0,
        state_grad_scale=1.0,
    ).cuda().to(torch.bfloat16)

    for name, module in (("one_level_slot256", one256),
                         ("four_level_slot64", four64)):
        fwd = bench(module, base, False, args.warmup, args.iters)
        total = bench(module, base, True, args.warmup, args.iters)
        state_per_head = module.levels * 2 * args.dim * module.slot_sizes[0]
        print(name, {"state_per_head": state_per_head,
                     "fwd_ms": fwd, "fwd_bwd_ms": total})


if __name__ == "__main__":
    main()
