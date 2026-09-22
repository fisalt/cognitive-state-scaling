import argparse

import torch

from linear_state_attention_triton_v3_cache import triton_recurrent_suffix_autograd
from linear_state_attention_chunk import chunkwise_recurrent_state_attention


def stats(x, ref):
    x, ref = x.detach().float(), ref.detach().float()
    diff = x - ref
    rel = diff.square().mean().sqrt() / ref.square().mean().sqrt().clamp_min(1e-12)
    cos = torch.nn.functional.cosine_similarity(x.flatten(), ref.flatten(), dim=0)
    return diff.abs().max().item(), rel.item(), cos.item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--chunks", default="1,2,4,8,16,32,64,128")
    p.add_argument("--dtype", default="bf16")
    args = p.parse_args()
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    b, h, n, d, m = 1, 4, args.seq_len, 64, 32
    gen = torch.Generator(device="cuda").manual_seed(17)
    base = [torch.randn(b, h, n, d, device="cuda", dtype=dtype, generator=gen) for _ in range(3)]
    states = [torch.randn(b, h, m, d, device="cuda", dtype=torch.float32, generator=gen) for _ in range(2)]
    l0 = torch.ones(b, h, m, device="cuda", dtype=torch.float32)
    go = torch.randn_like(base[0])

    exact_inputs = [x.detach().requires_grad_(True) for x in (*base, *states)]
    eo, esk, esv, el = triton_recurrent_suffix_autograd(
        *exact_inputs[:3], *exact_inputs[3:], l0,
        chunk_size=32, routing_scale=d**-0.5, output_scale=d**-0.5,
    )
    exact_loss = (eo * go).sum() / eo.numel() + 1e-4 * (esk.square().mean() + esv.square().mean())
    exact_grads = torch.autograd.grad(exact_loss, exact_inputs)

    print(f"dtype={dtype} B={b} H={h} N={n} D={d} M={m}")
    print("chunk  out_rel out_cos  sk_rel  sv_rel  dq_rel  dk_rel  dv_rel dsk_rel dsv_rel")
    for chunk in [int(x) for x in args.chunks.split(",")]:
        inputs = [x.detach().requires_grad_(True) for x in (*base, *states)]
        o, state = chunkwise_recurrent_state_attention(
            *inputs[:3], *inputs[3:], l0,
            chunk_size=chunk, routing_scale=d**-0.5, output_scale=d**-0.5,
        )
        loss = (o * go).sum() / o.numel() + 1e-4 * (state.sk.square().mean() + state.sv.square().mean())
        grads = torch.autograd.grad(loss, inputs)
        oe = stats(o, eo)
        se = stats(state.sk, esk)
        ve = stats(state.sv, esv)
        ge = [stats(x, y)[1] for x, y in zip(grads, exact_grads)]
        print(f"{chunk:5d} {oe[1]:8.4f} {oe[2]:7.4f} {se[1]:7.4f} {ve[1]:7.4f} "
              f"{ge[0]:7.4f} {ge[1]:7.4f} {ge[2]:7.4f} {ge[3]:7.4f} {ge[4]:7.4f}")


if __name__ == "__main__":
    main()
