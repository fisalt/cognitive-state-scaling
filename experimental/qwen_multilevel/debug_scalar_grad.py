import torch

from chunk_gdn_transpose import (
    chunk_gdn_transpose,
    chunk_gdn_transpose_g,
    torch_gdn_transpose,
    torch_gdn_transpose_g,
)


def run(T, with_state_loss):
    torch.manual_seed(19 + T + int(with_state_loss))
    B, H, K, V = 1, 2, 32, 13
    dt = torch.bfloat16
    base = [
        torch.randn(B, T, H, K, device="cuda", dtype=dt),
        torch.randn(B, T, H, K, device="cuda", dtype=dt),
        torch.randn(B, T, H, V, device="cuda", dtype=dt),
        (-.002 - .01 * torch.rand(B, T, H, device="cuda")),
        torch.full((B, T, H), .15, device="cuda", dtype=dt),
        (.01 * torch.randn(B, H, K, V, device="cuda")).to(dt),
    ]
    s = [x.clone().requires_grad_(True) for x in base]
    z = [x.clone().requires_grad_(True) for x in base]
    gv = z[3][..., None].expand(B, T, H, V).contiguous()
    gv.retain_grad()
    os, hs = chunk_gdn_transpose_g(
        *s[:5], initial_state=s[5], scale=K**-.5,
        output_final_state=True, use_qk_l2norm_in_kernel=True)
    ov, hv = chunk_gdn_transpose(
        z[0], z[1], z[2], gv, z[4], initial_state=z[5], scale=K**-.5,
        output_final_state=True, use_qk_l2norm_in_kernel=True)
    wo = torch.randn_like(os.float())
    wh = torch.randn_like(hs) if with_state_loss else torch.zeros_like(hs)
    ((os.float()*wo).sum() + (hs*wh).sum()).backward()
    ((ov.float()*wo).sum() + (hv*wh).sum()).backward()
    expected = gv.grad.float().sum(-1)
    actual = s[3].grad.float()
    rel = (actual-expected).norm()/expected.norm().clamp_min(1e-12)
    print("T", T, "state_loss", with_state_loss, "rel", rel.item())
    print(" actual", actual.abs().max().item(), actual.flatten()[:12].tolist())
    print(" expect", expected.abs().max().item(), expected.flatten()[:12].tolist())


for length in (31, 79):
    for state_loss in (False, True):
        run(length, state_loss)


def compare_torch_references():
    torch.manual_seed(71)
    B, T, H, K, V = 1, 11, 2, 7, 5
    base = [
        torch.randn(B,T,H,K,device="cuda",requires_grad=True),
        torch.randn(B,T,H,K,device="cuda",requires_grad=True),
        torch.randn(B,T,H,V,device="cuda",requires_grad=True),
        (-.01*torch.rand(B,T,H,device="cuda")).requires_grad_(),
        torch.full((B,T,H),.15,device="cuda",requires_grad=True),
        torch.randn(B,H,K,V,device="cuda",requires_grad=True)*.01,
    ]
    a = [x.detach().clone().requires_grad_(True) for x in base]
    b = [x.detach().clone().requires_grad_(True) for x in base]
    gv = b[3][...,None].expand(B,T,H,V)
    os,hs = torch_gdn_transpose_g(*a[:5],initial_state=a[5],scale=K**-.5,
                                  output_final_state=True)
    ov,hv = torch_gdn_transpose(b[0],b[1],b[2],gv,b[4],initial_state=b[5],
                               scale=K**-.5,output_final_state=True)
    wo=torch.randn_like(os); wh=torch.randn_like(hs)
    ((os*wo).sum()+(hs*wh).sum()).backward()
    ((ov*wo).sum()+(hv*wh).sum()).backward()
    print("torch ref output",(os-ov).abs().max().item(),"state",(hs-hv).abs().max().item())
    print("torch ref dg",(a[3].grad-b[3].grad).abs().max().item(),a[3].grad.abs().max().item(),b[3].grad.abs().max().item())


compare_torch_references()
