import argparse

import torch
import triton

from multi_level_two_stage_delta_attention import MultiLevelTwoStageDeltaAttention


def build(levels, execution):
    module = MultiLevelTwoStageDeltaAttention(
        head_dim=32, num_heads=2, num_kv_heads=2,
        levels=levels, slot_sizes=(128,) * levels,
        mode="gated", control_dim=64, execution=execution,
        activation_checkpointing=False,
    ).cuda().to(torch.bfloat16).train()
    module.phase2_direct_residual = True
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--levels", type=int, choices=(8, 16), required=True)
    parser.add_argument("--length", type=int, default=256)
    args = parser.parse_args()
    torch.manual_seed(7)
    eager = build(args.levels, "loop")
    fused = build(args.levels, "fused")
    fused.load_state_dict(eager.state_dict())

    def make_inputs():
        result = [
            torch.randn(
                1, 2, args.length, 32, device="cuda", dtype=torch.bfloat16,
                requires_grad=True)
            for _ in range(3)
        ]
        result.append(torch.randn(
            1, args.length, 64, device="cuda", dtype=torch.bfloat16,
            requires_grad=True))
        return result

    eager_inputs, fused_inputs = make_inputs(), make_inputs()
    for dst, src in zip(fused_inputs, eager_inputs):
        dst.data.copy_(src.data)
    upstream = torch.randn(
        1, 2, args.length, 32, device="cuda", dtype=torch.bfloat16)

    def run(module, values):
        output, _ = module(
            values[0], values[1], values[2], control_input=values[3])
        (output * upstream).sum().backward()

    eager_leaves = [*eager_inputs, *eager.parameters()]
    fused_leaves = [*fused_inputs, *fused.parameters()]
    run(eager, eager_inputs)
    run(fused, fused_inputs)
    for leaf in (*eager_leaves, *fused_leaves):
        leaf.grad = None
    eager_ms = triton.testing.do_bench(
        lambda: run(eager, eager_inputs), warmup=20, rep=30,
        grad_to_none=eager_leaves)
    fused_ms = triton.testing.do_bench(
        lambda: run(fused, fused_inputs), warmup=20, rep=30,
        grad_to_none=fused_leaves)
    print({
        "levels": args.levels,
        "length": args.length,
        "eager_fb_ms": eager_ms,
        "fused_fb_ms": fused_ms,
        "speedup": eager_ms / fused_ms,
    }, flush=True)


if __name__ == "__main__":
    main()
