import torch
import torch.nn.functional as F

from fused_residual_slot import fused_residual_slot, fused_slot_projection


class ScaleGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,s):ctx.s=s;return x
    @staticmethod
    def backward(ctx,g):return g*ctx.s,None


def metric(a,b):
    a,b=a.float(),b.float()
    return {'max':(a-b).abs().max().item(),'rel':((a-b).norm()/b.norm().clamp_min(1e-12)).item(),
            'cos':F.cosine_similarity(a.flatten(),b.flatten(),dim=0).item()}


def ref(xs,scale=.1,cross=.1):
    k,v,o,c,ku,kub,kd,kdb,vu,vub,vd,vdb=xs
    x=ScaleGrad.apply(o,cross);kr=k-x;vr=v-x;D=k.shape[-1]
    kn=F.rms_norm(kr.float(),(D,)).to(k.dtype);vn=F.rms_norm(vr.float(),(D,)).to(v.dtype)
    ko=kr+scale*F.linear(F.gelu(F.linear(kn,ku,kub)),kd,kdb)
    vo=vr+scale*F.linear(F.gelu(F.linear(vn,vu,vub)),vd,vdb)
    s=torch.einsum('hmd,bthd->bthm',c,ko)
    return ko,vo,s


def fused(xs,scale=.1,cross=.1):
    return fused_residual_slot(*xs,scale=scale,cross_grad_scale=cross)


def main():
    torch.manual_seed(5);B,T,H,D,M=1,128,2,64,32;O=2*D;dev='cuda'
    def leaf(shape,sc=1.,dtype=torch.bfloat16):return (torch.randn(shape,device=dev,dtype=dtype)*sc).requires_grad_()
    base=[leaf((B,T,H,D)),leaf((B,T,H,D)),leaf((B,T,H,D)),leaf((H,M,D),.1),
          leaf((O,D),.05),leaf((O,),.01),leaf((D,O),.02),leaf((D,),.01),
          leaf((O,D),.05),leaf((O,),.01),leaf((D,O),.02),leaf((D,),.01)]
    fx=[x.detach().clone().requires_grad_() for x in base]
    yr=ref(base);yf=fused(fx)
    for n,a,b in zip(('key','value','slot'),yf,yr):print(n,metric(a,b))
    ws=[torch.randn_like(y)*.01 for y in yr]
    sum((y.float()*w.float()).sum() for y,w in zip(yr,ws)).backward()
    sum((y.float()*w.float()).sum() for y,w in zip(yf,ws)).backward()
    names=('key','value','removed','center','kup','kub','kdown','kdb','vup','vub','vdown','vdb')
    for n,a,b in zip(names,fx,base):print('grad',n,metric(a.grad,b.grad))
    # Standalone level-0 slot path.
    x=leaf((B,T,H,D));c=leaf((H,M,D),.1);x2=x.detach().clone().requires_grad_();c2=c.detach().clone().requires_grad_()
    sr=torch.einsum('hmd,bthd->bthm',c,x);sf=fused_slot_projection(x2,c2);print('slot0',metric(sf,sr))
    w=torch.randn_like(sr);(sr*w).float().sum().backward();(sf*w).float().sum().backward()
    print('slot0 dx',metric(x2.grad,x.grad),'dc',metric(c2.grad,c.grad))


if __name__=='__main__':main()
