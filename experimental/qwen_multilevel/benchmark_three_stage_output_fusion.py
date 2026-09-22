import argparse,statistics,time
import torch
import torch.nn.functional as F
import triton

from fla.modules.l2norm import l2norm_fwd
from fla.ops.common.chunk_o import chunk_fwd_o
from fused_hasq_bridge import fused_hasq_bridge
from fused_two_stage_gdn import fused_two_stage_output_only, _recompute_outer_query


def metric(a,b):
    a,b=a.float(),b.float();return {'rel':((a-b).norm()/b.norm().clamp_min(1e-12)).item(),'cos':F.cosine_similarity(a.flatten(),b.flatten(),dim=0).item()}


def bench(fn,warm,iters):
    xs=[]
    for i in range(warm+iters):
        torch.cuda.synchronize();s=time.perf_counter();fn();torch.cuda.synchronize()
        if i>=warm:xs.append((time.perf_counter()-s)*1000)
    return statistics.median(xs)


def main():
    p=argparse.ArgumentParser();p.add_argument('--length',type=int,default=8192);p.add_argument('--heads',type=int,default=32);p.add_argument('--warmup',type=int,default=3);p.add_argument('--iters',type=int,default=10);p.add_argument('--nprev',type=int,default=3);p.add_argument('--store-inner',action='store_true');p.add_argument('--store-outer',action='store_true');a=p.parse_args()
    torch.manual_seed(13);B,T,H,D,M=1,a.length,a.heads,128,64;nt=triton.cdiv(T,64);dev='cuda';dt=torch.bfloat16
    q=torch.randn(B,T,H,D,device=dev,dtype=dt);key=torch.randn_like(q);slot=torch.randn(B,T,H,M,device=dev,dtype=dt)
    qn,_=l2norm_fwd(q);kn,_=l2norm_fwd(key);sn,_=l2norm_fwd(slot)
    vi=torch.randn(B,T,H,M,device=dev,dtype=dt);vo=torch.randn_like(q)
    hi=torch.randn(B*nt,H,D,M,device=dev,dtype=dt)*.01;ho=torch.randn(B*nt,H,M,D,device=dev,dtype=dt)*.01
    Gi=(-torch.rand(B,T//64,64,H,device=dev)*.02).cumsum(2).view(B,T,H)
    Go=(-torch.rand(B,T//64,64,H,device=dev)*.02).cumsum(2).view(B,T,H)
    up=torch.randn(2*M,M,device=dev,dtype=dt)*.02;down=torch.randn(M,2*M,device=dev,dtype=dt)*.02
    wrs=torch.randn(M,M,device=dev,dtype=dt)*.02;wqs=torch.randn(M,D,device=dev,dtype=dt)*.02
    prev=[torch.randn_like(slot) for _ in range(a.nprev)];cross=[torch.randn(M,M,device=dev,dtype=dt)*.02 for _ in range(a.nprev)]
    x=chunk_fwd_o(qn,kn,vi,hi,scale=1.);x=(x.float()*Gi.exp().unsqueeze(-1)).to(dt)
    r,oq=fused_hasq_bridge(x,q,up,down,wrs,wqs,prev,cross,temperature=1.,residual_scale=.01,query_scale=1/16,cross_grad_scale=.1,route_parameter_grad_scale=.1)
    oqn,_=l2norm_fwd(oq)
    def inner_stage():
        z=chunk_fwd_o(qn,kn,vi,hi,scale=1.);return (z.float()*Gi.exp().unsqueeze(-1)).to(dt)
    def bridge_stage():
        return fused_hasq_bridge(x,q,up,down,wrs,wqs,prev,cross,temperature=1.,residual_scale=.01,query_scale=1/16,cross_grad_scale=.1,route_parameter_grad_scale=.1)
    def outer_stage():return chunk_fwd_o(oqn,sn,vo,ho,g=Go,scale=1.)
    def ref():
        x=inner_stage()
        r,oq=fused_hasq_bridge(x,q,up,down,wrs,wqs,prev,cross,temperature=1.,residual_scale=.01,query_scale=1/16,cross_grad_scale=.1,route_parameter_grad_scale=.1)
        oqn,_=l2norm_fwd(oq);o=chunk_fwd_o(oqn,sn,vo,ho,g=Go,scale=1.);return o,r
    def fused(br=8,nw=4):return fused_two_stage_output_only(q,qn,kn,sn,vi,hi,Gi,vo,ho,Go,up,down,wrs,wqs,prev,cross,block_rows=br,num_warps=nw,store_inner=a.store_inner,store_outer_aux=a.store_outer)
    rr=ref();ff=fused();print('correctness',metric(ff[0],rr[0]),metric(ff[1],rr[1]))
    tr=bench(ref,a.warmup,a.iters);results={}
    for br,nw in ((8,4),(16,4),(16,8),(32,8)):
        try:
            tf=bench(lambda br=br,nw=nw:fused(br,nw),a.warmup,a.iters)
            results[f'br{br}_w{nw}']={'ms':tf,'speedup':tr/tf}
        except Exception as exc:
            results[f'br{br}_w{nw}']={'error':repr(exc)}
    parts={'inner_ms':bench(inner_stage,a.warmup,a.iters),'bridge_ms':bench(bridge_stage,a.warmup,a.iters),'outer_ms':bench(outer_stage,a.warmup,a.iters),'outer_q_recompute_ms':bench(lambda:_recompute_outer_query(rr[1],q,wrs,wqs,1/16),a.warmup,a.iters)}
    print('performance',{'reference_ms':tr,'parts':parts,'fused':results})

if __name__=='__main__':main()
