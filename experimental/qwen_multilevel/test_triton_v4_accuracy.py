import argparse
import torch

from linear_state_attention_chunk import chunkwise_recurrent_state_attention
from linear_state_attention_triton_v3_cache import triton_recurrent_suffix_autograd
from linear_state_attention_triton_v4 import triton_true_chunkwise_rsa


def stats(x, ref):
    x, ref = x.detach().float(), ref.detach().float()
    rel = (x - ref).square().mean().sqrt() / ref.square().mean().sqrt().clamp_min(1e-8)
    cos = torch.nn.functional.cosine_similarity(x.flatten(), ref.flatten(), dim=0)
    return rel.item(), cos.item(), torch.isfinite(x).all().item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seq-len", type=int, default=64)
    p.add_argument("--chunk", type=int, default=16)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--slots", type=int, default=32)
    args = p.parse_args()
    torch.manual_seed(77)
    b, h, t, d, m = 1, 2, args.seq_len, args.dim, args.slots
    data = [torch.randn(b, h, t, d, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    states = [torch.randn(b, h, m, d, device="cuda") * 0.1 for _ in range(2)]
    l0 = torch.ones(b, h, m, device="cuda")
    go = torch.randn_like(data[0])

    refs = [x.detach().requires_grad_(True) for x in (*data, *states, l0)]
    ro, rs = chunkwise_recurrent_state_attention(
        *refs[:3], *refs[3:5], refs[5], chunk_size=args.chunk,
        routing_scale=d**-0.5, output_scale=d**-0.5,
    )
    rloss = (ro * go).sum() / ro.numel() + 1e-3 * (rs.sk.square().mean() + rs.sv.square().mean() + rs.l.square().mean())
    rg = torch.autograd.grad(rloss, refs)

    xs = [x.detach().requires_grad_(True) for x in (*data, *states, l0)]
    o, s = triton_true_chunkwise_rsa(*xs[:3], *xs[3:5], xs[5], chunk_size=args.chunk)
    loss = (o * go).sum() / o.numel() + 1e-3 * (s.sk.square().mean() + s.sv.square().mean() + s.l.square().mean())
    grads = torch.autograd.grad(loss, xs)

    print("output", stats(o, ro), "sk", stats(s.sk, rs.sk), "sv", stats(s.sv, rs.sv), "l", stats(s.l, rs.l))
    for name, x, ref in zip(("dq", "dk", "dv", "dsk0", "dsv0", "dl0"), grads, rg):
        print(name, stats(x, ref))

    exact_x = [x.detach().requires_grad_(True) for x in (*data, *states, l0)]
    eo, esk, esv, el = triton_recurrent_suffix_autograd(
        *exact_x, chunk_size=32, routing_scale=d**-0.5, output_scale=d**-0.5,
    )
    eloss = (eo * go).sum() / eo.numel() + 1e-3 * (esk.square().mean() + esv.square().mean() + el.square().mean())
    eg = torch.autograd.grad(eloss, exact_x)
    print("vs_exact output", stats(o, eo), "sk", stats(s.sk, esk), "sv", stats(s.sv, esv), "l", stats(s.l, el))
    for name, x, ref in zip(("dq", "dk", "dv", "dsk0", "dsv0", "dl0"), grads, eg):
        print("vs_exact_" + name, stats(x, ref))


if __name__ == "__main__":
    main()
