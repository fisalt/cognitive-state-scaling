import argparse
import torch
import torch.nn.functional as F

from test_fused_residual_slot import ref, fused, metric


def main():
    p=argparse.ArgumentParser();p.add_argument('--length',type=int,default=512);p.add_argument('--heads',type=int,default=32);a=p.parse_args()
    torch.manual_seed(23);B,T,H,D,M,O=1,a.length,a.heads,128,64,256
    def leaf(shape,scale=1.):
        return (torch.randn(shape,device='cuda',dtype=torch.bfloat16)*scale).requires_grad_()
    base=[leaf((B,T,H,D)),leaf((B,T,H,D)),leaf((B,T,H,D)),leaf((H,M,D),.1),
          leaf((O,D),.05),leaf((O,),.01),leaf((D,O),.02),leaf((D,),.01),
          leaf((O,D),.05),leaf((O,),.01),leaf((D,O),.02),leaf((D,),.01)]
    fx=[x.detach().clone().requires_grad_() for x in base]
    yr=ref(base);yf=fused(fx)
    print('outputs',[metric(a,b) for a,b in zip(yf,yr)])
    weights=[torch.randn_like(x)*.01 for x in yr]
    sum((x.float()*w.float()).sum() for x,w in zip(yr,weights)).backward()
    sum((x.float()*w.float()).sum() for x,w in zip(yf,weights)).backward()
    names=('key','value','removed','center','kup','kub','kdown','kdb','vup','vub','vdown','vdb')
    for n,a,b in zip(names,fx,base):print(n,metric(a.grad,b.grad))


if __name__=='__main__':main()
