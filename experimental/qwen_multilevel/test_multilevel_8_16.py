import argparse

import torch
import torch.nn.functional as F

from multi_level_two_stage_delta_attention import MultiLevelTwoStageDeltaAttention


def make_module(levels, checkpointing):
    module = MultiLevelTwoStageDeltaAttention(
        head_dim=32,
        num_heads=2,
        num_kv_heads=2,
        levels=levels,
        slot_sizes=(128,) * levels,
        mode="gated",
        control_dim=64,
        execution="loop",
        activation_checkpointing=checkpointing,
    ).cuda().to(torch.bfloat16)
    module.phase2_direct_residual = True
    return module


def run(module, seed=123):
    torch.manual_seed(seed)
    tensors = [
        torch.randn(1, 2, 64, 32, device="cuda", dtype=torch.bfloat16,
                    requires_grad=True)
        for _ in range(3)
    ]
    control = torch.randn(
        1, 64, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    output, _ = module(*tensors, control_input=control)
    loss = output.float().square().mean()
    loss.backward()
    grads = [x.grad.detach().float().clone() for x in (*tensors, control)]
    parameter_grads = [
        parameter.grad.detach().float().reshape(-1)
        for parameter in module.parameters() if parameter.grad is not None
    ]
    return output.detach().float(), grads, torch.cat(parameter_grads)


def cosine_or_equal_zero(a, b):
    if a.norm() == 0 and b.norm() == 0:
        return 1.0
    return F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--levels", type=int, choices=(8, 16), required=True)
    args = parser.parse_args()
    reference = make_module(args.levels, False)
    checkpointed = make_module(args.levels, True)
    checkpointed.load_state_dict(reference.state_dict())
    ref_out, ref_grads, ref_parameter_grads = run(reference)
    chk_out, chk_grads, chk_parameter_grads = run(checkpointed)
    rows = {
        "levels": args.levels,
        "output_max_abs": (ref_out - chk_out).abs().max().item(),
        "output_cos": F.cosine_similarity(
            ref_out.flatten(), chk_out.flatten(), dim=0).item(),
        "input_grad_max_abs": max(
            (a - b).abs().max().item() for a, b in zip(ref_grads, chk_grads)),
        "input_grad_min_cos": min(
            cosine_or_equal_zero(a, b) for a, b in zip(ref_grads, chk_grads)),
        "parameter_grad_max_abs": (
            ref_parameter_grads - chk_parameter_grads).abs().max().item(),
        "parameter_grad_cos": F.cosine_similarity(
            ref_parameter_grads, chk_parameter_grads, dim=0).item(),
        "finite": bool(
            torch.isfinite(chk_out).all()
            and all(torch.isfinite(grad).all() for grad in chk_grads)
            and torch.isfinite(chk_parameter_grads).all()),
    }
    print(rows, flush=True)
    if not rows["finite"] or rows["output_cos"] < 0.99999 or rows["input_grad_min_cos"] < 0.999:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
