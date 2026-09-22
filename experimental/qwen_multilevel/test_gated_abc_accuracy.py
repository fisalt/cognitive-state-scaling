import torch

from linear_state_attention_chunk import fast_gated_abc_state_attention


def recurrent_reference(q, k, v, log_decay, s0, l0):
    d = q.shape[-1]
    s0q = s0.to(k.dtype).float()
    route = torch.softmax(
        (k @ s0.to(k.dtype).transpose(-1, -2)).float() * d**-0.5,
        dim=-1,
    )
    l = l0.float()
    sk = s0q
    sv = s0q
    outputs = []
    for i in range(q.shape[2]):
        alpha = log_decay[:, :, i].float().clamp_max(0).exp()
        f = route[:, :, i]
        nk = alpha[..., None, None] * (l[..., None] * sk) + f[..., None] * k[:, :, i].float()[:, :, None]
        nv = alpha[..., None, None] * (l[..., None] * sv) + f[..., None] * v[:, :, i].float()[:, :, None]
        l = alpha[..., None] * l + f
        sk, sv = nk / l[..., None], nv / l[..., None]
        scores = (q[:, :, i].float()[:, :, None] @ sk.transpose(-1, -2)) * d**-0.5
        outputs.append(torch.softmax(scores, dim=-1) @ sv)
    return torch.cat(outputs, dim=-2), sk, sv, l


def rel(x, y):
    return ((x.float() - y.float()).square().mean().sqrt() / y.float().square().mean().sqrt().clamp_min(1e-8)).item()


def main():
    torch.manual_seed(123)
    device = "cuda"
    b, h, t, d, m = 1, 2, 64, 32, 16
    tensors = [
        torch.randn(b, h, t, d, device=device, dtype=torch.bfloat16),
        torch.randn(b, h, t, d, device=device, dtype=torch.bfloat16),
        torch.randn(b, h, m, d, device=device, dtype=torch.float32) * 0.1,
        -(torch.rand(b, h, t, device=device) * 0.03 + 0.001),
    ]
    q, k, s0, g = [x.requires_grad_() for x in tensors]
    l0 = torch.ones(b, h, m, device=device)
    go = torch.randn(b, h, t, d, device=device)

    o, state = fast_gated_abc_state_attention(q, k, k, g, s0, s0, l0)
    loss = (o.float() * go).mean() + 0.01 * (state.sk.square().mean() + state.sv.square().mean() + state.l.square().mean())
    grads = torch.autograd.grad(loss, (q, k, s0, g))

    qr, kr, sr, gr = [x.detach().clone().requires_grad_() for x in (q, k, s0, g)]
    ro, rsk, rsv, rl = recurrent_reference(qr, kr, kr, gr, sr, l0)
    rloss = (ro * go).mean() + 0.01 * (rsk.square().mean() + rsv.square().mean() + rl.square().mean())
    rgrads = torch.autograd.grad(rloss, (qr, kr, sr, gr))

    print(f"output_rel={rel(o, ro):.6f} sk_rel={rel(state.sk, rsk):.6f} sv_rel={rel(state.sv, rsv):.6f} l_rel={rel(state.l, rl):.6f}")
    for name, grad, ref in zip(("dq", "dk", "ds0", "dlog_decay"), grads, rgrads):
        cosine = torch.nn.functional.cosine_similarity(grad.float().flatten(), ref.float().flatten(), dim=0).item()
        print(f"{name}_rel={rel(grad, ref):.6f} cosine={cosine:.6f} finite={torch.isfinite(grad).all().item()}")


if __name__ == "__main__":
    main()
