import argparse
import math

import torch
import torch.nn.functional as F

from multi_level_two_stage_delta_attention import (
    MultiLevelTwoStageDeltaAttention,
    _stabilize_transpose_gate,
)
from two_stage_delta_attention import recurrent_delta_reference
from fla.ops.delta_rule import chunk_delta_rule
from chunk_dn import chunk_dn, chunk_dn_transpose


def metrics(actual, expected):
    actual, expected = actual.float(), expected.float()
    return {
        "max_abs": (actual - expected).abs().max().item(),
        "rel_l2": ((actual - expected).norm() / expected.norm().clamp_min(1e-12)).item(),
        "cos": F.cosine_similarity(actual.flatten(), expected.flatten(), dim=0).item(),
    }


def check_asymmetric_state_layout():
    # K != V makes an accidental H/S transpose visible instead of shape-compatible.
    torch.manual_seed(11)
    b, t, h, dk, dv = 1, 37, 2, 32, 24
    q = torch.randn(b, t, h, dk, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn(b, t, h, dv, device="cuda", dtype=torch.bfloat16)
    beta = torch.full((b, t, h), 0.13, device="cuda", dtype=torch.bfloat16)
    h0 = torch.randn(b, h, dk, dv, device="cuda", dtype=torch.bfloat16) * 0.01
    ref, href = recurrent_delta_reference(q, k, v, beta, g=None, initial_state=h0)
    out, ht = chunk_dn_transpose(
        q, k, v, beta, scale=1.0, initial_state=h0,
        output_final_state=True, use_qk_l2norm_in_kernel=True,
    )
    print("pure aliases", chunk_dn is chunk_delta_rule,
          chunk_dn_transpose is chunk_delta_rule)
    print("asymmetric output", metrics(out, ref))
    print("FLA H[K,V]", tuple(ht.shape), metrics(ht, href))
    print("external RSA S[V,K]", tuple(ht.transpose(-1, -2).shape))


def check_multilevel(args):
    torch.manual_seed(17)
    b, hq, hkv, t, d = 1, 4, 2, args.length, 32
    module = MultiLevelTwoStageDeltaAttention(
        head_dim=d,
        num_heads=hq,
        num_kv_heads=hkv,
        levels=args.levels,
        slot_sizes=tuple(args.slots for _ in range(args.levels)),
        mode=args.mode,
        bridge=args.bridge,
        execution=args.execution,
    ).cuda().to(torch.bfloat16)
    q = torch.randn(b, hq, t, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(b, hkv, t, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn_like(k, requires_grad=True)

    # Pure Delta/gated_key have no slot parameters.  Default gated mode uses
    # the exact direct signed center-key projection requested for M != D.
    slot_parameters = [name for name, _ in module.named_parameters()
                       if name.startswith("slots.")]
    if args.mode == "gated":
        kt = k.repeat_interleave(hq // hkv, dim=1).transpose(1, 2).contiguous()
        center = module.slots.center[0].repeat_interleave(hq // hkv, dim=1)
        expected_slot = torch.einsum("bhmd,bthd->bthm", center.to(kt.dtype), kt)
        actual_slot = module.slots(0, kt)
        print("direct-slot", metrics(actual_slot, expected_slot),
              "requested", module.requested_slot_sizes,
              "effective", module.slot_sizes,
              "signed-range", actual_slot.float().min().item(), actual_slot.float().max().item())
        assert module.slot_sizes == (args.slots,) * args.levels
        assert slot_parameters
    else:
        print("key-as-slot", module.slots is None,
              "requested", module.requested_slot_sizes,
              "effective", module.slot_sizes,
              "slot params", slot_parameters)
        assert module.slots is None
        assert module.slot_sizes == (d,) * args.levels
        assert not slot_parameters
    if args.mode == "gated":
        extreme = torch.tensor(
            [float("-inf"), -10.0, -0.01, 0.0, float("inf"), float("nan")],
            device="cuda",
        )
        stable = _stabilize_transpose_gate(extreme)
        print("stabilized extreme gates", stable.tolist())
        assert bool(torch.isfinite(stable).all())
        assert stable.min().item() >= -0.030001 and stable.max().item() <= -0.000009
        control = q.transpose(1, 2).contiguous().reshape(b, t, -1)
        _, _, g_inner, g_outer = module.controls(0, control, gated=True)
        print("initial scalar gates", g_inner.float().min().item(),
              g_inner.float().max().item(), g_outer.float().min().item(),
              g_outer.float().max().item())
        assert torch.allclose(g_inner.float(), torch.full_like(g_inner.float(), -0.01), atol=2e-4)
        assert torch.allclose(g_outer.float(), torch.full_like(g_outer.float(), -0.01), atol=2e-4)

        # The new has-q bridge must preserve an existing two-stage checkpoint
        # exactly at initialization: W_rs=I and W_qs=0.  With W_rs=0 it must
        # reduce to the direct q projection used as the second-stage GDN query.
        test_route = torch.randn(
            b, t, hq, args.slots, device="cuda", dtype=torch.bfloat16)
        qt = q.transpose(1, 2).contiguous()
        bridge = module.outer_query_bridge
        initial_outer_q = bridge(0, test_route, qt)
        print("has-q initial identity", metrics(initial_outer_q, test_route))
        assert torch.equal(initial_outer_q, test_route)
        with torch.no_grad():
            saved_route = bridge.route[0].weight.detach().clone()
            saved_query = bridge.query[0].weight.detach().clone()
            bridge.route[0].weight.zero_()
            torch.nn.init.normal_(bridge.query[0].weight, std=0.01)
            direct_q = bridge(0, test_route, qt)
            direct_q_ref = F.linear(
                qt * bridge.query_scale, bridge.query[0].weight)
            print("has-q direct-only", metrics(direct_q, direct_q_ref))
            assert torch.equal(direct_q, direct_q_ref)
            bridge.route[0].weight.copy_(saved_route)
            bridge.query[0].weight.copy_(saved_query)

    full, full_state = module(q, k, v, output_final_state=True)
    split = t // 2
    first, state = module(q[:, :, :split], k[:, :, :split], v[:, :, :split], output_final_state=True)
    second, split_state = module(
        q[:, :, split:], k[:, :, split:], v[:, :, split:],
        initial_state=state, output_final_state=True,
    )
    print("full-vs-cache output", metrics(torch.cat((first, second), dim=2), full))
    for level in range(args.levels):
        m = args.slots if args.mode == "gated" else d
        assert full_state.inner[level].shape[-2:] == (d, m)
        assert full_state.outer[level].shape[-2:] == (m, d)
        print(
            f"level={level} inner-cache", metrics(split_state.inner[level], full_state.inner[level]),
            "outer-cache", metrics(split_state.outer[level], full_state.outer[level]),
        )

    loss = full.float().square().mean()
    loss.backward()
    named = [(name, p.grad) for name, p in module.named_parameters() if p.grad is not None]
    grads = [q.grad, k.grad, v.grad] + [grad for _, grad in named]
    print("forward finite", bool(torch.isfinite(full).all()), "loss", loss.item())
    print("all grads finite", all(torch.isfinite(grad).all() for grad in grads))
    print("input grad norms", q.grad.float().norm().item(), k.grad.float().norm().item(), v.grad.float().norm().item())
    if args.mode == "gated":
        q_branch_grads = [
            module.outer_query_bridge.query[level].weight.grad.float().norm().item()
            for level in range(args.levels)
        ]
        print("has-q W_qs grad norms", q_branch_grads)
        assert all(norm > 0.0 and math.isfinite(norm) for norm in q_branch_grads)
    top = sorted(((grad.float().norm().item(), name) for name, grad in named), reverse=True)[:8]
    print("top parameter grad norms", top)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--length", type=int, default=128)
    p.add_argument("--levels", type=int, default=4)
    p.add_argument("--mode", default="delta")
    p.add_argument("--bridge", default="softmax")
    p.add_argument("--slots", type=int, default=13)
    p.add_argument("--execution", default="unrolled")
    args = p.parse_args()
    check_asymmetric_state_layout()
    check_multilevel(args)


if __name__ == "__main__":
    main()
