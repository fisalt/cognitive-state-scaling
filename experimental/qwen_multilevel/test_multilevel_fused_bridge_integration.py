import argparse

import torch
import torch.nn.functional as F

from multi_level_two_stage_delta_attention import MultiLevelTwoStageDeltaAttention


def build(levels, execution):
    module = MultiLevelTwoStageDeltaAttention(
        head_dim=32, num_heads=2, num_kv_heads=2,
        levels=levels, slot_sizes=(128,) * levels,
        mode="gated", control_dim=64, execution=execution,
        activation_checkpointing=False,
    ).cuda().to(torch.bfloat16)
    module.phase2_direct_residual = True
    return module


def run(module, inputs):
    values = [x.detach().clone().requires_grad_(True) for x in inputs]
    output, _ = module(
        values[0], values[1], values[2], control_input=values[3])
    upstream = torch.linspace(
        -0.1, 0.1, output.numel(), device="cuda",
        dtype=torch.float32).view_as(output).to(output.dtype)
    (output * upstream).sum().backward()
    input_grads = [x.grad.detach().float() for x in values]
    parameter_grads = {
        name: parameter.grad.detach().float()
        for name, parameter in module.named_parameters()
        if parameter.grad is not None
    }
    return output.detach().float(), input_grads, parameter_grads


def cosine(a, b):
    a, b = a.flatten(), b.flatten()
    if a.norm() == 0 and b.norm() == 0:
        return 1.0
    return F.cosine_similarity(a, b, dim=0).item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--levels", type=int, choices=(8, 16), required=True)
    args = parser.parse_args()
    torch.manual_seed(2026)
    eager = build(args.levels, "loop")
    fused = build(args.levels, "fused")
    fused.load_state_dict(eager.state_dict())
    inputs = [
        torch.randn(1, 2, 64, 32, device="cuda", dtype=torch.bfloat16)
        for _ in range(3)
    ]
    inputs.append(torch.randn(
        1, 64, 64, device="cuda", dtype=torch.bfloat16))
    eager_out, eager_inputs, eager_parameters = run(eager, inputs)
    fused_out, fused_inputs, fused_parameters = run(fused, inputs)
    common = sorted(set(eager_parameters).intersection(fused_parameters))
    result = {
        "levels": args.levels,
        "output_max_abs": (eager_out - fused_out).abs().max().item(),
        "output_cos": cosine(eager_out, fused_out),
        "input_grad_min_cos": min(
            cosine(a, b) for a, b in zip(eager_inputs, fused_inputs)),
        "parameter_grad_min_cos": min(
            cosine(eager_parameters[name], fused_parameters[name])
            for name in common),
        "finite": bool(
            torch.isfinite(fused_out).all()
            and all(torch.isfinite(x).all() for x in fused_inputs)
            and all(torch.isfinite(x).all() for x in fused_parameters.values())
        ),
    }
    print(result, flush=True)
    if (
        not result["finite"]
        or result["output_cos"] < 0.999
        or result["input_grad_min_cos"] < 0.98
        or result["parameter_grad_min_cos"] < 0.98
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
