import argparse
import torch

from multi_level_two_stage_delta_attention import MultiLevelTwoStageDeltaAttention


def make_module(heads, kv_heads, dim, slots):
    module = MultiLevelTwoStageDeltaAttention(
        head_dim=dim, num_heads=heads, num_kv_heads=kv_heads, levels=4,
        slot_sizes=(slots,) * 4, mode="gated", bridge="softmax",
        execution="fused", control_grad_scale=1.0, state_grad_scale=1.0,
    ).cuda().to(torch.bfloat16)
    module.phase2_direct_residual = True
    module.phase2_fused_next_slot = False
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--length", type=int, default=8192)
    parser.add_argument("--heads", type=int, default=32)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--slots", type=int, default=64)
    args = parser.parse_args()
    torch.manual_seed(41)
    module = make_module(args.heads, args.kv_heads, args.dim, args.slots)
    base = [torch.randn(1, args.heads, args.length, args.dim,
                        device="cuda", dtype=torch.bfloat16) for _ in range(3)]

    def step():
        for parameter in module.parameters():
            parameter.grad = None
        values = [x.detach().clone().requires_grad_() for x in base]
        out, _ = module(*values)
        out.float().square().mean().backward()

    step()
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA],
        record_shapes=True,
    ) as profile:
        step()
    torch.cuda.synchronize()
    print(profile.key_averages().table(
        sort_by="cuda_time_total", row_limit=60,
        max_name_column_width=100, max_src_column_width=20))


if __name__ == "__main__":
    main()
