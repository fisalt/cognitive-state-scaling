import copy
import torch
import torch.nn.functional as F
from multi_level_two_stage_delta_attention_phase2_dev import MultiLevelTwoStageDeltaAttention

def metric(a,b):
    a,b=a.float(),b.float();return {'max':(a-b).abs().max().item(),'rel':((a-b).norm()/b.norm().clamp_min(1e-12)).item(),'cos':F.cosine_similarity(a.flatten(),b.flatten(),dim=0).item()}

def model_pair(H=2,D=32,M=64):
    torch.manual_seed(31)
    r=MultiLevelTwoStageDeltaAttention(head_dim=D,num_heads=H,num_kv_heads=H,levels=4,slot_sizes=(M,)*4,mode='gated',bridge='softmax',execution='fused',control_grad_scale=1.,state_grad_scale=1.).cuda().to(torch.bfloat16)
    r.phase2_enabled=False
    f=copy.deepcopy(r);f.phase2_enabled=True;return r,f

def clear(m):
    for p in m.parameters():p.grad=None

def main():
    B,H,T,D=1,2,32,32;r,f=model_pair(H,D)
    # Warm all atomic/autotuned backward kernels before numerical comparison.
    qw=torch.randn(B,H,T,D,device='cuda',dtype=torch.bfloat16)
    for m in (r,f):
        q,k,v=[x.detach().clone().requires_grad_() for x in (qw,qw,qw)]
        y,_=m(q,k,v);y.float().square().mean().backward();clear(m)
    q0=torch.randn(B,H,T,D,device='cuda',dtype=torch.bfloat16);k0=torch.randn_like(q0);v0=torch.randn_like(q0)
    qr,kr,vr=[x.detach().clone().requires_grad_() for x in (q0,k0,v0)]
    qf,kf,vf=[x.detach().clone().requires_grad_() for x in (q0,k0,v0)]
    yr,sr=r(qr,kr,vr,output_final_state=False);yf,sf=f(qf,kf,vf,output_final_state=False)
    print('output',metric(yf,yr))
    w=torch.randn_like(yr);(yr.float()*w.float()).sum().backward();(yf.float()*w.float()).sum().backward()
    print('inputs',metric(qf.grad,qr.grad),metric(kf.grad,kr.grad),metric(vf.grad,vr.grad))
    worst=[]
    for n,p in r.named_parameters():
        g=dict(f.named_parameters())[n]
        if p.grad is None and g.grad is None:continue
        z=metric(g.grad,p.grad);worst.append((z['cos'],z['rel'],n))
        assert torch.isfinite(g.grad).all(),n
    print('worst')
    for z in sorted(worst)[:20]:print(z)
if __name__=='__main__':main()
