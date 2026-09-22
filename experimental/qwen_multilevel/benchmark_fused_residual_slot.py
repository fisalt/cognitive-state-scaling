import argparse,statistics,time
import torch
from test_fused_residual_slot import ref,fused

def bench(fn,bwd,xs,warm,iters):
    vals=[]
    for i in range(warm+iters):
        for x in xs:x.grad=None
        torch.cuda.synchronize();t=time.perf_counter()
        if bwd:
            y=fn(xs);sum(z.float().square().mean() for z in y).backward()
        else:
            with torch.no_grad():fn(xs)
        torch.cuda.synchronize()
        if i>=warm:vals.append((time.perf_counter()-t)*1000)
    return statistics.median(vals)

def main():
    p=argparse.ArgumentParser();p.add_argument('--length',type=int,default=8192);p.add_argument('--heads',type=int,default=32);p.add_argument('--dim',type=int,default=128);p.add_argument('--slots',type=int,default=64);p.add_argument('--warmup',type=int,default=2);p.add_argument('--iters',type=int,default=5);a=p.parse_args()
    torch.manual_seed(4);B,T,H,D,M,O=1,a.length,a.heads,a.dim,a.slots,2*a.dim
    def leaf(s,sc=1.):return (torch.randn(s,device='cuda',dtype=torch.bfloat16)*sc).requires_grad_()
    xs=[leaf((B,T,H,D)),leaf((B,T,H,D)),leaf((B,T,H,D)),leaf((H,M,D),.1),leaf((O,D),.05),leaf((O,),.01),leaf((D,O),.02),leaf((D,),.01),leaf((O,D),.05),leaf((O,),.01),leaf((D,O),.02),leaf((D,),.01)]
    for fn in (ref,fused):
        y=fn(xs);sum(z.float().mean() for z in y).backward()
        for x in xs:x.grad=None
    for b in (False,True):
        tr=bench(ref,b,xs,a.warmup,a.iters);tf=bench(fused,b,xs,a.warmup,a.iters)
        print('fwd+bwd' if b else 'fwd',{'torch_ms':tr,'fused_ms':tf,'speedup':tr/tf})
if __name__=='__main__':main()
