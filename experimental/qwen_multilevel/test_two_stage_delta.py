import argparse

import torch
import torch.nn.functional as F

from fla.ops.delta_rule import chunk_delta_rule
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from two_stage_delta_attention import recurrent_delta_reference, two_stage_delta_attention


def metrics(actual, expected):
    a, e = actual.float(), expected.float()
    return {
        "max_abs": (a - e).abs().max().item(),
        "rel_l2": ((a - e).norm() / e.norm().clamp_min(1e-12)).item(),
        "cos": F.cosine_similarity(a.flatten(), e.flatten(), dim=0).item(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--length", type=int, default=64)
    args = parser.parse_args()
    torch.manual_seed(7)
    device, dtype = "cuda", torch.bfloat16
    b, t, h, d = 1, args.length, 2, 32
    q = torch.randn(b, t, h, d, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn_like(q, requires_grad=True)
    beta = (0.05 + 0.4 * torch.rand(b, t, h, device=device)).to(dtype).requires_grad_()
    g = (-0.001 - 0.03 * torch.rand(b, t, h, device=device)).requires_grad_()
    h0 = (0.01 * torch.randn(b, h, d, d, device=device)).to(dtype).requires_grad_()

    ref, href = recurrent_delta_reference(q, k, v, beta, g=g, initial_state=h0)
    out, ht = chunk_gated_delta_rule(
        q, k, v, g, beta, scale=1.0, initial_state=h0,
        output_final_state=True, use_qk_l2norm_in_kernel=True,
    )
    print("gated output", metrics(out, ref))
    print("gated H[K,V]", metrics(ht, href))
    print("gated external S[V,K]", metrics(ht.transpose(-1, -2), href.transpose(-1, -2)))

    ref_d, href_d = recurrent_delta_reference(q, k, v, beta, initial_state=h0)
    out_d, ht_d = chunk_delta_rule(
        q, k, v, beta, scale=1.0, initial_state=h0,
        output_final_state=True, use_qk_l2norm_in_kernel=True,
    )
    print("delta output", metrics(out_d, ref_d))
    print("delta H[K,V]", metrics(ht_d, href_d))

    two, states = two_stage_delta_attention(
        q, k, v, beta, beta, g_inner=g, g_outer=g,
        initial_inner=h0, initial_outer=h0, output_final_state=True,
    )
    loss = two.float().square().mean()
    loss.backward()
    grads = {"q": q.grad, "k": k.grad, "v": v.grad, "beta": beta.grad, "g": g.grad, "h0": h0.grad}
    print("two-stage finite", bool(torch.isfinite(two).all()), bool(torch.isfinite(loss)))
    print("two-stage grad norms", {name: x.float().norm().item() for name, x in grads.items()})
    print("two-stage states", states.inner.shape, states.outer.shape)


if __name__ == "__main__":
    main()
