import torch

from chunk_gdn_transpose_debug import chunk_gdn_transpose_g, torch_gdn_transpose_g
from fla.modules.l2norm import l2norm_bwd, l2norm_fwd
from fla.ops.common.chunk_o import chunk_bwd_dqkwg, chunk_bwd_dv_local, chunk_fwd_o
from fla.ops.delta_rule.wy_fast import prepare_wy_repr_bwd, prepare_wy_repr_fwd, recompute_w_u_fwd
from fla.ops.utils import chunk_local_cumsum
from chunk_gdn_value_h import (
    chunk_gated_delta_rule_bwd_dhu as bwd_h,
    chunk_gated_delta_rule_fwd_h as fwd_h,
)


torch.manual_seed(3)
B,T,H,D,M=1,128,2,64,32
q=torch.randn(B,T,H,D,device='cuda',dtype=torch.bfloat16,requires_grad=True)
k=torch.randn_like(q,requires_grad=True)
v=torch.randn(B,T,H,M,device='cuda',dtype=torch.bfloat16,requires_grad=True)
g=(torch.full((B,T,H),-.01,device='cuda')+.001*torch.randn(B,T,H,device='cuda')).requires_grad_()
beta=torch.sigmoid(torch.randn(B,T,H,device='cuda')).to(torch.bfloat16).requires_grad_()
h0=(.01*torch.randn(B,H,D,M,device='cuda')).requires_grad_()
do=torch.randn(B,T,H,M,device='cuda',dtype=torch.bfloat16)*.01

qt,kt,vt,gt,bt,ht=[x.detach().clone().requires_grad_() for x in (q,k,v,g,beta,h0)]
ot,_=torch_gdn_transpose_g(qt,kt,vt,gt,bt,initial_state=ht,scale=1.,output_final_state=False,use_qk_l2norm=True)
(ot*do).float().sum().backward()

o,_=chunk_gdn_transpose_g(q,k,v,g,beta,initial_state=h0,scale=1.,output_final_state=False,use_qk_l2norm_in_kernel=True)
(o*do).float().sum().backward()
refs=[x.grad.detach().clone() for x in (q,k,v,g,beta,h0)]

qn,qr=l2norm_fwd(q.detach()); kn,kr=l2norm_fwd(k.detach())
G=chunk_local_cumsum(g.detach(),chunk_size=64); eG=G.exp().unsqueeze(-1)
vs=(v.detach().float()/eG).to(v.dtype)
w,u,A=prepare_wy_repr_fwd(k=kn,v=vs,beta=beta.detach(),cu_seqlens=None)
h,vn,ht=fwd_h(k=kn,w=w,u=u,g=None,gk=None,gv=None,gvs=G,initial_state=h0.detach(),output_final_state=True,cu_seqlens=None)
os=chunk_fwd_o(q=qn,k=kn,v=vn,h=h,g=None,scale=1.,cu_seqlens=None)
om=(os.float()*eG).to(q.dtype)
dos=(do.float()*eG).to(do.dtype)
dvl=chunk_bwd_dv_local(q=qn,k=kn,do=dos,g=None,scale=1.,cu_seqlens=None)
dh,dh0,du,_,dGb=bwd_h(q=qn,k=kn,w=w,g=None,gv=None,gvs=G,h=h,ht=ht,h0=h0.detach(),dht=None,do=dos,dv=dvl,scale=1.,cu_seqlens=None)
dq,dk,dw,_=chunk_bwd_dqkwg(q=qn,k=kn,v=vn,h=h,w=w,dv=du,do=dos,dh=dh,g=None,scale=1.,cu_seqlens=None)
dk2,dvs,db=prepare_wy_repr_bwd(k=kn,v=vs,beta=beta.detach(),A=A,dw=dw,du=du,cu_seqlens=None)
dk.add_(dk2)
dG=dGb+(do.float()*om.float()).sum(-1)-(dvs.float()*vs.float()).sum(-1)
dg=chunk_local_cumsum(dG,chunk_size=64,reverse=True).to(G.dtype)
manual=[l2norm_bwd(qn,qr,dq),l2norm_bwd(kn,kr,dk),(dvs.float()/eG).to(v.dtype),dg,db,dh0]
for name,a,b in zip(('q','k','v','g','beta','h0'),manual,refs):
    af,bf=a.float(),b.float()
    print(name,'manual',af.norm().item(),'ref',bf.norm().item(),'max',(af-bf).abs().max().item(),'cos',torch.nn.functional.cosine_similarity(af.flatten(),bf.flatten(),dim=0).item())
print('gate terms',dGb.norm().item(),(do.float()*om.float()).sum(-1).norm().item(),(dvs.float()*vs.float()).sum(-1).norm().item(),dg.norm().item(),refs[3].norm().item())
print('torch gate',gt.grad.norm().item(),'manual-vs-torch max',(dg-gt.grad).abs().max().item(),'cos',torch.nn.functional.cosine_similarity(dg.flatten(),gt.grad.flatten(),dim=0).item())
