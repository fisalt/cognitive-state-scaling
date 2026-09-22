import torch
import torch.nn.functional as F

from chunk_gdn_transpose import (
    chunk_gdn_key, chunk_gdn_key_dplr, chunk_gdn_transpose,
    chunk_gdn_transpose_chunkwise,
)


def reference(q, k, v, g, beta, h0, gate_on_value):
    # Match the kernel's smooth rsqrt normalization exactly.
    qf, kf = q.float(), k.float()
    qn = qf * torch.rsqrt(qf.square().sum(-1, keepdim=True) + 1e-6)
    kn = kf * torch.rsqrt(kf.square().sum(-1, keepdim=True) + 1e-6)
    h = h0.float()
    outputs = []
    for t in range(q.shape[1]):
        alpha = g[:, t].float().exp()
        hbar = h * (alpha[..., None, :] if gate_on_value else alpha[..., :, None])
        pred = torch.einsum("bhk,bhkv->bhv", kn[:, t], hbar)
        residual = v[:, t].float() - pred
        h = hbar + beta[:, t, :, None, None].float() * torch.einsum(
            "bhk,bhv->bhkv", kn[:, t], residual
        )
        outputs.append(torch.einsum("bhk,bhkv->bhv", qn[:, t], h))
    return torch.stack(outputs, dim=1), h


def metric(a, b):
    a, b = a.float(), b.float()
    return (a-b).abs().max().item(), ((a-b).norm()/b.norm().clamp_min(1e-12)).item()


def run_case(gate_on_value):
    torch.manual_seed(123 if gate_on_value else 456)
    b, t, h = 1, 23, 2
    dk, dv = (32, 13) if gate_on_value else (13, 24)
    dtype = torch.bfloat16
    tensors = [
        torch.randn(b, t, h, dk, device="cuda", dtype=dtype, requires_grad=True),
        torch.randn(b, t, h, dk, device="cuda", dtype=dtype, requires_grad=True),
        torch.randn(b, t, h, dv, device="cuda", dtype=dtype, requires_grad=True),
    ]
    q, k, v = tensors
    gd = dv if gate_on_value else dk
    g = (-0.005 - 0.03*torch.rand(b, t, h, gd, device="cuda")).requires_grad_()
    beta = torch.full((b, t, h), 0.17, device="cuda", dtype=dtype, requires_grad=True)
    h0 = (0.01*torch.randn(b, h, dk, dv, device="cuda")).to(dtype).requires_grad_()

    ref_inputs = [x.detach().clone().requires_grad_(True) for x in (q, k, v, g, beta, h0)]
    ref, ref_h = reference(*ref_inputs, gate_on_value)
    if gate_on_value:
        out, ht = chunk_gdn_transpose(q, k, v, g, beta, initial_state=h0, output_final_state=True)
    else:
        out, ht = chunk_gdn_key(q, k, v, g, beta, initial_state=h0, output_final_state=True)
    weight = torch.randn_like(out.float())
    (out.float()*weight).sum().backward()
    (ref*weight).sum().backward()
    print("gate_on_value", gate_on_value, "out", metric(out, ref), "state", metric(ht, ref_h))
    for name, actual, expected in zip(("q","k","v","g","beta","h0"),
                                      (q,k,v,g,beta,h0), ref_inputs):
        print(name, metric(actual.grad, expected.grad))


if __name__ == "__main__":
    run_case(True)
    run_case(False)

    # Exact DPLR mapping for the row-gated outer stage.
    torch.manual_seed(789)
    b,t,h,m,d = 1,32,2,13,24
    q = torch.randn(b,t,h,m,device="cuda",dtype=torch.bfloat16)
    s = torch.randn_like(q)
    v = torch.randn(b,t,h,d,device="cuda",dtype=torch.bfloat16)
    g = -0.01-0.01*torch.rand(b,t,h,m,device="cuda")
    beta = torch.full((b,t,h),0.13,device="cuda",dtype=torch.bfloat16)
    h0 = (0.01*torch.randn(b,h,m,d,device="cuda")).to(torch.bfloat16)
    ref,href = reference(q,s,v,g,beta,h0,False)
    out,ht = chunk_gdn_key_dplr(q,s,v,g,beta,initial_state=h0,output_final_state=True)
    print("DPLR outer",metric(out,ref),metric(ht,href))

    # Grouped inner is exact when gates are constant inside each group.
    q = torch.randn(b,t,h,24,device="cuda",dtype=torch.bfloat16)
    k = torch.randn_like(q); s = torch.randn(b,t,h,13,device="cuda",dtype=torch.bfloat16)
    gg = -0.01-0.01*torch.rand(b,t,h,1,device="cuda"); g = gg.expand(-1,-1,-1,13).contiguous()
    h0 = (0.01*torch.randn(b,h,24,13,device="cuda")).to(torch.bfloat16)
    ref,href = reference(q,k,s,g,beta,h0,True)
    out,ht = chunk_gdn_transpose_chunkwise(q,k,s,g,beta,initial_state=h0,
        output_final_state=True,slot_group_size=16)
    print("chunkwise inner constant-g",metric(out,ref),metric(ht,href))
