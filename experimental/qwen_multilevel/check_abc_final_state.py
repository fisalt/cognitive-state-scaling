import torch

from linear_state_attention_chunk import fast_static_abc_state_attention


torch.manual_seed(0)
device = "cuda"
b, h, t, d, m = 1, 2, 32, 32, 16
q = torch.randn(b, h, t, d, device=device, dtype=torch.bfloat16)
k = torch.randn_like(q)
v = k
s0 = torch.randn(b, h, m, d, device=device, dtype=torch.float32) * 0.1
l0 = torch.ones(b, h, m, device=device)

route = torch.softmax((k.float() @ s0.transpose(-1, -2)) * d**-0.5, dim=-1)
l, sk, sv = l0.clone(), s0.clone(), s0.clone()
outs = []
for i in range(t):
    f = route[:, :, i]
    nk = l[..., None] * sk + f[..., None] * k[:, :, i].float()[:, :, None]
    nv = l[..., None] * sv + f[..., None] * v[:, :, i].float()[:, :, None]
    l = l + f
    sk, sv = nk / l[..., None], nv / l[..., None]
    a = torch.softmax((q[:, :, i].float()[:, :, None] @ sk.transpose(-1, -2)) * d**-0.5, dim=-1)
    outs.append(a @ sv)
oref = torch.cat(outs, dim=-2)
o, state = fast_static_abc_state_attention(q, k, v, s0, s0, l0)

def rel(x, y):
    return ((x.float() - y.float()).square().mean().sqrt() / y.float().square().mean().sqrt()).item()

print("out_rel", rel(o, oref))
print("state_rel", rel(state.sk, sk))
print("state_times_l_rel", rel(state.sk * l[..., None], sk))
print("l_rel", rel(state.l, l))
