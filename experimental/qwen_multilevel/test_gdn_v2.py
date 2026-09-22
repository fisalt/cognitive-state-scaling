import time

import torch

from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from chunk_gdn_transpose import (
    chunk_gdn_key,
    chunk_gdn_transpose,
    chunk_gdn_transpose_g,
    chunk_gdn_vector,
    torch_gdn_transpose,
    torch_gdn_transpose_g,
    torch_gdn_vector,
)


def reference(q, k, v, g, beta, h0, scale):
    qf, kf = q.float(), k.float()
    qn = qf * torch.rsqrt(qf.square().sum(-1, keepdim=True) + 1e-6)
    kn = kf * torch.rsqrt(kf.square().sum(-1, keepdim=True) + 1e-6)
    h = h0.float() if h0 is not None else qf.new_zeros(q.shape[0], q.shape[2], q.shape[3], v.shape[3])
    out = []
    for t in range(q.shape[1]):
        hbar = h * g[:, t].float().exp().unsqueeze(-2)
        pred = torch.einsum("bhk,bhkv->bhv", kn[:, t], hbar)
        res = v[:, t].float() - pred
        h = hbar + beta[:, t, :, None, None].float() * torch.einsum("bhk,bhv->bhkv", kn[:, t], res)
        out.append(scale * torch.einsum("bhk,bhkv->bhv", qn[:, t], h))
    return torch.stack(out, 1), h


def rel(a, b):
    return ((a.float()-b.float()).norm()/b.float().norm().clamp_min(1e-12)).item()


def correctness():
    torch.manual_seed(1)
    B,T,H,K,V = 1, 79, 2, 32, 13
    dt = torch.bfloat16
    xs = [torch.randn(B,T,H,K,device="cuda",dtype=dt,requires_grad=True) for _ in range(2)]
    q,k = xs
    v = torch.randn(B,T,H,V,device="cuda",dtype=dt,requires_grad=True)
    g = (-.002-.01*torch.rand(B,T,H,V,device="cuda")).requires_grad_()
    beta = torch.full((B,T,H),.15,device="cuda",dtype=dt,requires_grad=True)
    h0 = (.01*torch.randn(B,H,K,V,device="cuda")).to(dt).requires_grad_()
    scale = K**-.5
    refs = [x.detach().clone().requires_grad_(True) for x in (q,k,v,g,beta,h0)]
    ro,rh = torch_gdn_transpose(*refs[:5],initial_state=refs[5],
                                scale=scale,output_final_state=True)
    o,ht = chunk_gdn_transpose(q,k,v,g,beta,initial_state=h0,scale=scale,output_final_state=True)
    w = torch.randn_like(o.float())
    wh = torch.randn_like(ht)
    (o.float()*w).sum().add((ht*wh).sum()).backward()
    (ro*w).sum().add((rh*wh).sum()).backward()
    print("vector value gate: o",rel(o,ro),"ht",rel(ht,rh))
    for n,a,b in zip(("q","k","v","g","beta","h0"),(q,k,v,g,beta,h0),refs):
        print(" ",n,rel(a.grad,b.grad))

    # Replicated vector gate must reduce exactly to scalar GDN.
    gs = g.detach()[...,0].contiguous()
    gv = gs[...,None].expand(-1,-1,-1,V).contiguous()
    a,_ = chunk_gdn_transpose(q.detach(),k.detach(),v.detach(),gv,beta.detach(),scale=scale)
    b,_ = chunk_gated_delta_rule(q.detach(),k.detach(),v.detach(),gs,beta.detach(),scale=scale,use_qk_l2norm_in_kernel=True)
    print("scalar-equivalence",rel(a,b))

    # Scalar transpose gate: compare output, state and every gradient against
    # its separate Torch recurrence on the same asymmetric state.
    torch.manual_seed(4)
    q = torch.randn(B,T,H,K,device="cuda",dtype=dt,requires_grad=True)
    k = torch.randn_like(q,requires_grad=True)
    v = torch.randn(B,T,H,V,device="cuda",dtype=dt,requires_grad=True)
    gs = (-.002-.01*torch.rand(B,T,H,device="cuda")).requires_grad_()
    beta = torch.full((B,T,H),.15,device="cuda",dtype=dt,requires_grad=True)
    h0 = (.01*torch.randn(B,H,K,V,device="cuda")).to(dt).requires_grad_()
    refs = [x.detach().clone().requires_grad_(True) for x in (q,k,v,gs,beta,h0)]
    ro,rh = torch_gdn_transpose_g(*refs[:5],initial_state=refs[5],
                                  scale=scale,output_final_state=True)
    o,ht = chunk_gdn_transpose_g(q,k,v,gs,beta,initial_state=h0,
                                 scale=scale,output_final_state=True,
                                 use_qk_l2norm_in_kernel=True)
    w=torch.randn_like(o.float()); wh=torch.randn_like(ht)
    ((o.float()*w).sum()+(ht*wh).sum()).backward()
    ((ro.float()*w).sum()+(rh*wh).sum()).backward()
    print("scalar gate: o",rel(o,ro),"ht",rel(ht,rh))
    for n,a,b in zip(("q","k","v","g","beta","h0"),(q,k,v,gs,beta,h0),refs):
        print(" ",n,rel(a.grad,b.grad))
    print("separate scalar routes",chunk_gdn_key is chunk_gated_delta_rule,
          chunk_gdn_transpose_g is not chunk_gated_delta_rule)

    # Complementary key/state-row vector gate. K != V makes an accidental
    # state transpose or value-axis broadcast impossible to hide.
    torch.manual_seed(5)
    q = torch.randn(B,T,H,K,device="cuda",dtype=dt,requires_grad=True)
    k = torch.randn_like(q,requires_grad=True)
    v = torch.randn(B,T,H,V,device="cuda",dtype=dt,requires_grad=True)
    gk = (-.002-.01*torch.rand(B,T,H,K,device="cuda")).requires_grad_()
    beta = torch.full((B,T,H),.15,device="cuda",dtype=dt,requires_grad=True)
    h0 = (.01*torch.randn(B,H,K,V,device="cuda")).to(dt).requires_grad_()
    refs = [x.detach().clone().requires_grad_(True) for x in (q,k,v,gk,beta,h0)]
    ro,rh = torch_gdn_vector(*refs[:5],initial_state=refs[5],scale=scale,
                             output_final_state=True)
    o,ht = chunk_gdn_vector(q,k,v,gk,beta,initial_state=h0,scale=scale,
                            output_final_state=True,
                            use_qk_l2norm_in_kernel=True)
    w=torch.randn_like(o.float()); wh=torch.randn_like(ht)
    ((o.float()*w).sum()+(ht*wh).sum()).backward()
    ((ro.float()*w).sum()+(rh*wh).sum()).backward()
    print("vector key gate: o",rel(o,ro),"ht",rel(ht,rh))
    for n,a,b in zip(("q","k","v","g","beta","h0"),(q,k,v,gk,beta,h0),refs):
        print(" ",n,rel(a.grad,b.grad))


def bench(fn, args, backward=False, warmup=20, rep=100):
    for _ in range(warmup):
        out,_ = fn(*args)
        if backward:
            out.float().square().mean().backward()
            for x in args:
                if isinstance(x,torch.Tensor) and x.grad is not None: x.grad=None
    torch.cuda.synchronize(); st=time.perf_counter()
    for _ in range(rep):
        out,_=fn(*args)
        if backward:
            out.float().square().mean().backward()
            for x in args:
                if isinstance(x,torch.Tensor) and x.grad is not None: x.grad=None
    torch.cuda.synchronize()
    return (time.perf_counter()-st)*1e3/rep


def performance():
    torch.manual_seed(2)
    B,T,H,K,V=1,8192,8,128,64
    dt=torch.bfloat16
    q=torch.randn(B,T,H,K,device="cuda",dtype=dt,requires_grad=True)
    k=torch.randn_like(q,requires_grad=True)
    v=torch.randn(B,T,H,V,device="cuda",dtype=dt,requires_grad=True)
    gs=(-.005-.005*torch.rand(B,T,H,device="cuda")).requires_grad_()
    gv=gs.detach()[...,None].expand(-1,-1,-1,V).contiguous().requires_grad_()
    gk=gs.detach()[...,None].expand(-1,-1,-1,K).contiguous().requires_grad_()
    beta=torch.full((B,T,H),.1,device="cuda",dtype=dt,requires_grad=True)
    native=lambda q,k,v,g,b: chunk_gated_delta_rule(q,k,v,g,b,use_qk_l2norm_in_kernel=True)
    key=lambda q,k,v,g,b: chunk_gdn_key(q,k,v,g,b,use_qk_l2norm_in_kernel=True)
    trans=lambda q,k,v,g,b: chunk_gdn_transpose(q,k,v,g,b,use_qk_l2norm_in_kernel=True)
    trans_g=lambda q,k,v,g,b: chunk_gdn_transpose_g(q,k,v,g,b,use_qk_l2norm_in_kernel=True)
    vector_key=lambda q,k,v,g,b: chunk_gdn_vector(q,k,v,g,b,use_qk_l2norm_in_kernel=True)
    for backward in (False,True):
        n=bench(native,(q,k,v,gs,beta),backward)
        ky=bench(key,(q,k,v,gs,beta),backward)
        tg=bench(trans_g,(q,k,v,gs,beta),backward)
        tr=bench(trans,(q,k,v,gv,beta),backward)
        vk=bench(vector_key,(q,k,v,gk,beta),backward)
        print("fwd+bwd" if backward else "fwd",f"native={n:.3f} key={ky:.3f} ({ky/n:.3f}x) transpose_g={tg:.3f} ({tg/n:.3f}x) transpose_vector={tr:.3f} ({tr/n:.3f}x) key_vector={vk:.3f} ({vk/n:.3f}x)")


if __name__ == "__main__":
    correctness()
    performance()
