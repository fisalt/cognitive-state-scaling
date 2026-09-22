import argparse

import torch

from linear_state_attention_chunk import fast_static_abc_state_attention
from linear_state_attention_triton_v3_cache import triton_recurrent_suffix_autograd


def metric(x, y):
    x, y = x.detach().float(), y.detach().float()
    d = x - y
    rel = d.square().mean().sqrt() / y.square().mean().sqrt().clamp_min(1e-12)
    cos = torch.nn.functional.cosine_similarity(x.flatten(), y.flatten(), dim=0)
    return rel.item(), cos.item(), d.abs().max().item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--slots", type=int, default=32)
    args = p.parse_args()
    b, h, n, d, m = 1, args.heads, args.seq_len, args.dim, args.slots
    dt = torch.bfloat16
    gen = torch.Generator(device="cuda").manual_seed(91)
    data = [torch.randn(b, h, n, d, device="cuda", dtype=dt, generator=gen) for _ in range(3)]
    states = [torch.randn(b, h, m, d, device="cuda", dtype=torch.float32, generator=gen) for _ in range(2)]
    l0 = torch.ones(b, h, m, device="cuda")
    go = torch.randn_like(data[0])

    xi = [x.detach().requires_grad_(True) for x in (*data, *states)]
    eo, esk, esv, _ = triton_recurrent_suffix_autograd(
        *xi[:3], *xi[3:], l0, chunk_size=32,
        routing_scale=d**-0.5, output_scale=d**-0.5,
    )
    eloss = (eo * go).sum() / eo.numel() + 1e-4 * (esk.square().mean() + esv.square().mean())
    eg = torch.autograd.grad(eloss, xi)

    yi = [x.detach().requires_grad_(True) for x in (*data, *states)]
    ao, ast = fast_static_abc_state_attention(*yi[:3], *yi[3:], output_final_state=True)
    aloss = (ao * go).sum() / ao.numel() + 1e-4 * (ast.sk.square().mean() + ast.sv.square().mean())
    ag = torch.autograd.grad(aloss, yi)

    print(f"B={b} H={h} N={n} D={d} M={m} dtype={dt}")
    for name, x, y in (("out", ao, eo), ("sk", ast.sk, esk), ("sv", ast.sv, esv)):
        rel, cos, mx = metric(x, y)
        print(f"{name:4s}: rel_rmse={rel:.6f} cos={cos:.6f} max_abs={mx:.6f} "
              f"rms={x.float().square().mean().sqrt().item():.6f}/{y.float().square().mean().sqrt().item():.6f}")
    for name, x, y in zip(("dq", "dk", "dv", "dsk0", "dsv0"), ag, eg):
        rel, cos, mx = metric(x, y)
        print(f"{name:4s}: rel_rmse={rel:.6f} cos={cos:.6f} max_abs={mx:.6f}")


if __name__ == "__main__":
    main()
