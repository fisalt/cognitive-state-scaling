import argparse

import torch

from multi_level_two_stage_delta_attention import (
    MultiLevelDeltaState,
    MultiLevelTwoStageDeltaAttention,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--levels", type=int, default=8, choices=(4, 8, 16))
    parser.add_argument("--slots", type=int, default=128)
    args = parser.parse_args()
    torch.manual_seed(20260901)

    model = MultiLevelTwoStageDeltaAttention(
        head_dim=32,
        num_heads=2,
        num_kv_heads=2,
        levels=args.levels,
        slot_sizes=(args.slots,) * args.levels,
        mode="gated",
        control_dim=64,
        execution="fused",
        activation_checkpointing=True,
        state_std=0.01,
        state_grad_scale=1.0,
    ).cuda().to(torch.bfloat16).train()
    model.phase2_direct_residual = True

    q, k, v = [
        torch.randn(1, 2, 64, 32, device="cuda", dtype=torch.bfloat16)
        for _ in range(3)
    ]
    control = torch.randn(1, 64, 64, device="cuda", dtype=torch.bfloat16)
    learned = model.state0.materialize(1, dtype=q.dtype, device=q.device)
    automatic, _ = model(q, k, v, control_input=control)
    zero = MultiLevelDeltaState(
        inner=tuple(torch.zeros_like(x) for x in learned.inner),
        outer=tuple(torch.zeros_like(x) for x in learned.outer),
    )
    with torch.no_grad():
        explicit, _ = model(
            q, k, v, control_input=control, initial_state=learned)
        no_prefix, _ = model(
            q, k, v, control_input=control, initial_state=zero)

    auto_explicit_max = (automatic.float() - explicit.float()).abs().max().item()
    prefix_effect_rms = (
        automatic.float() - no_prefix.float()).square().mean().sqrt().item()
    upstream = torch.linspace(
        -0.1, 0.1, automatic.numel(), device="cuda", dtype=torch.float32
    ).view_as(automatic)
    (automatic.float() * upstream).sum().backward()
    state_grads = {
        name: parameter.grad
        for name, parameter in model.named_parameters()
        if ".inner." in name or ".outer." in name
    }
    finite = all(
        grad is not None and torch.isfinite(grad).all()
        for grad in state_grads.values()
    )
    nonzero = sum(
        grad is not None and bool(grad.float().abs().max() > 0)
        for grad in state_grads.values()
    )
    result = {
        "levels": args.levels,
        "slots": args.slots,
        "auto_explicit_max_abs": auto_explicit_max,
        "prefix_effect_rms": prefix_effect_rms,
        "state_grad_tensors": len(state_grads),
        "state_grad_nonzero": nonzero,
        "state_grads_finite": finite,
    }
    print(result, flush=True)
    if (
        auto_explicit_max != 0.0
        or prefix_effect_rms <= 0.0
        or len(state_grads) != 2 * args.levels
        or nonzero != 2 * args.levels
        or not finite
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
