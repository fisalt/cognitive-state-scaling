import argparse

import torch
import torch.nn.functional as F

from fused_four_level_controls import fused_four_level_controls


def clone(x):
    return x.detach().clone().requires_grad_()


def metric(a, b):
    a, b = a.float(), b.float()
    return {
        "max": (a-b).abs().max().item(),
        "rel": ((a-b).norm()/b.norm().clamp_min(1e-12)).item(),
        "cos": F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item(),
    }


def reference(x, wb, bb, wg, al, dtb, beta_max=1.0, dynamic_scale=0.1):
    b, t, c = x.shape
    l, s, h, _ = wb.shape
    betas, gates = [], []
    for level in range(l):
        raw = torch.einsum("btc,shc->bths", x, wb[level].to(x.dtype)).float()
        raw = raw + bb[level].transpose(0, 1)[None, None]
        beta = raw.sigmoid() * beta_max
        dyn = torch.einsum("btc,shc->bths", x, wg[level].to(x.dtype)).float()
        dt = dtb[level].transpose(0, 1)[None, None] + dynamic_scale*dyn
        gate = -al[level].exp().transpose(0, 1)[None, None] * F.softplus(dt)
        betas.append(beta.permute(3, 0, 1, 2))
        gates.append(gate.permute(3, 0, 1, 2))
    return torch.stack(betas), torch.stack(gates)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, default=33)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--control-dim", type=int, default=128)
    args = p.parse_args()
    torch.manual_seed(91)
    n, h, c = args.tokens, args.heads, args.control_dim
    x = (torch.randn(1, n, c, device="cuda", dtype=torch.bfloat16)*0.2).requires_grad_()
    wb = (torch.randn(4, 2, h, c, device="cuda", dtype=torch.bfloat16)*0.01).requires_grad_()
    wg = (torch.randn_like(wb)*0.01).requires_grad_()
    bb = (torch.randn(4, 2, h, device="cuda")*0.1-2).requires_grad_()
    al = (torch.randn(4, 2, h, device="cuda")*0.05).requires_grad_()
    dtb = (torch.randn(4, 2, h, device="cuda")*0.1-4).requires_grad_()
    src = [x, wb, bb, wg, al, dtb]
    ref = [clone(v) for v in src]
    beta, gate = fused_four_level_controls(x, wb, bb, wg, al, dtb)
    beta_r, gate_r = reference(*ref)
    print("beta", metric(beta, beta_r), "gate", metric(gate, gate_r))
    db = torch.randn_like(beta)
    dg = torch.randn_like(gate)
    torch.autograd.backward((beta, gate), (db, dg))
    torch.autograd.backward((beta_r, gate_r), (db, dg))
    for name, a, b in zip(("x","wb","bb","wg","alog","dtbias"), src, ref):
        print("grad", name, metric(a.grad, b.grad))
        assert torch.isfinite(a.grad).all()


if __name__ == "__main__":
    main()
