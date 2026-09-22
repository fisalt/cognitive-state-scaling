import copy
import torch
import torch.nn.functional as F

from multi_level_two_stage_delta_attention import MultiLevelTwoStageDeltaAttention


def metric(a, b):
    a, b = a.float(), b.float()
    return {
        "rel": ((a - b).norm() / b.norm().clamp_min(1e-12)).item(),
        "cos": F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item(),
    }


def make_model(fuse_slot):
    model = MultiLevelTwoStageDeltaAttention(
        head_dim=32, num_heads=2, num_kv_heads=2, levels=4,
        slot_sizes=(64,) * 4, mode="gated", bridge="softmax",
        execution="fused", control_grad_scale=1.0, state_grad_scale=1.0,
    ).cuda().to(torch.bfloat16)
    model.phase2_enabled = True
    model.phase2_dual_enabled = True
    model.phase2_residual_enabled = True
    model.phase2_direct_residual = True
    model.phase2_fused_next_slot = fuse_slot
    return model


def main():
    torch.manual_seed(37)
    reference = make_model(False)
    fused = copy.deepcopy(reference)
    fused.phase2_fused_next_slot = True
    base = [torch.randn(1, 2, 32, 32, device="cuda", dtype=torch.bfloat16)
            for _ in range(3)]
    xs = [[x.detach().clone().requires_grad_() for x in base] for _ in range(2)]
    yr, _ = reference(*xs[0])
    yf, _ = fused(*xs[1])
    print("output", metric(yf, yr))
    weight = torch.randn_like(yr)
    (yr.float() * weight.float()).sum().backward()
    (yf.float() * weight.float()).sum().backward()
    print("inputs", *(metric(b.grad, a.grad) for a, b in zip(xs[0], xs[1])))
    worst = []
    fused_params = dict(fused.named_parameters())
    for name, param in reference.named_parameters():
        other = fused_params[name]
        if param.grad is None and other.grad is None:
            continue
        result = metric(other.grad, param.grad)
        worst.append((result["cos"], result["rel"], name))
        assert torch.isfinite(other.grad).all(), name
    print("worst", sorted(worst)[:12])


if __name__ == "__main__":
    main()
