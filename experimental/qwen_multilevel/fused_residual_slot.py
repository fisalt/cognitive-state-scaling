"""Fused inter-level residual adapter and next-level slot projection."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from fused_hasq_bridge import (
    _gelu_bwd_pointwise_kernel,
    _linear_input_grad_tiled,
    _triton_weight_grad,
)


@triton.jit
def _gelu_exact(x):
    return 0.5 * x * (1.0 + tl.erf(x * 0.7071067811865476))


@triton.jit
def _residual_up_dual_kernel(
    key, value, removed, kup, kbu, vup, vbu,
    khidden, vhidden, knorm, vnorm, kpre, vpre,
    N: tl.constexpr, D: tl.constexpr, O: tl.constexpr,
    BR: tl.constexpr, BO: tl.constexpr, STORE_AUX: tl.constexpr,
    PRE_SUBTRACTED: tl.constexpr,
):
    ir, io = tl.program_id(0), tl.program_id(1)
    rn = ir * BR + tl.arange(0, BR)
    od = tl.arange(0, D)
    oo = io * BO + tl.arange(0, BO)
    mr = rn < N
    k = tl.load(key + rn[:, None] * D + od[None, :], mask=mr[:, None], other=0.).to(tl.float32)
    v = tl.load(value + rn[:, None] * D + od[None, :], mask=mr[:, None], other=0.).to(tl.float32)
    if PRE_SUBTRACTED:
        kr, vr = k, v
    else:
        x = tl.load(removed + rn[:, None] * D + od[None, :], mask=mr[:, None], other=0.).to(tl.float32)
        kr, vr = k - x, v - x
    eps: tl.constexpr = 1.1920928955078125e-7
    knr = kr * tl.rsqrt(tl.sum(kr * kr, axis=1) / D + eps)[:, None]
    vnr = vr * tl.rsqrt(tl.sum(vr * vr, axis=1) / D + eps)[:, None]
    kw = tl.load(kup + oo[:, None] * D + od[None, :], mask=oo[:, None] < O, other=0.)
    vw = tl.load(vup + oo[:, None] * D + od[None, :], mask=oo[:, None] < O, other=0.)
    kb = tl.load(kbu + oo, mask=oo < O, other=0.).to(tl.float32)
    vb = tl.load(vbu + oo, mask=oo < O, other=0.).to(tl.float32)
    kp = tl.dot(knr.to(kw.dtype), tl.trans(kw), allow_tf32=False) + kb[None, :]
    vp = tl.dot(vnr.to(vw.dtype), tl.trans(vw), allow_tf32=False) + vb[None, :]
    tl.store(khidden + rn[:, None] * O + oo[None, :], _gelu_exact(kp), mask=mr[:, None] & (oo[None, :] < O))
    tl.store(vhidden + rn[:, None] * O + oo[None, :], _gelu_exact(vp), mask=mr[:, None] & (oo[None, :] < O))
    if STORE_AUX:
        tl.store(kpre + rn[:, None] * O + oo[None, :], kp, mask=mr[:, None] & (oo[None, :] < O))
        tl.store(vpre + rn[:, None] * O + oo[None, :], vp, mask=mr[:, None] & (oo[None, :] < O))
        if io == 0:
            tl.store(knorm + rn[:, None] * D + od[None, :], knr, mask=mr[:, None])
            tl.store(vnorm + rn[:, None] * D + od[None, :], vnr, mask=mr[:, None])


@triton.jit
def _residual_down_dual_kernel(
    key, value, removed, khidden, vhidden, kdown, kbd, vdown, vbd,
    key_out, value_out, N: tl.constexpr, D: tl.constexpr, O: tl.constexpr,
    BR: tl.constexpr, BD: tl.constexpr, BK: tl.constexpr, SCALE: tl.constexpr,
    PRE_SUBTRACTED: tl.constexpr,
):
    ir, idd = tl.program_id(0), tl.program_id(1)
    rn = ir * BR + tl.arange(0, BR)
    od = idd * BD + tl.arange(0, BD)
    mr = rn < N
    ka = tl.zeros((BR, BD), tl.float32)
    va = tl.zeros((BR, BD), tl.float32)
    for k0 in range(0, O, BK):
        ok = k0 + tl.arange(0, BK)
        kh = tl.load(khidden + rn[:, None] * O + ok[None, :], mask=mr[:, None] & (ok[None, :] < O), other=0.)
        vh = tl.load(vhidden + rn[:, None] * O + ok[None, :], mask=mr[:, None] & (ok[None, :] < O), other=0.)
        kw = tl.load(kdown + od[:, None] * O + ok[None, :], mask=(od[:, None] < D) & (ok[None, :] < O), other=0.)
        vw = tl.load(vdown + od[:, None] * O + ok[None, :], mask=(od[:, None] < D) & (ok[None, :] < O), other=0.)
        ka += tl.dot(kh, tl.trans(kw), allow_tf32=False)
        va += tl.dot(vh, tl.trans(vw), allow_tf32=False)
    kb = tl.load(kbd + od, mask=od < D, other=0.).to(tl.float32)
    vb = tl.load(vbd + od, mask=od < D, other=0.).to(tl.float32)
    k = tl.load(key + rn[:, None] * D + od[None, :], mask=mr[:, None] & (od[None, :] < D), other=0.).to(tl.float32)
    v = tl.load(value + rn[:, None] * D + od[None, :], mask=mr[:, None] & (od[None, :] < D), other=0.).to(tl.float32)
    if PRE_SUBTRACTED:
        ko = k + SCALE * (ka + kb[None, :])
        vo = v + SCALE * (va + vb[None, :])
    else:
        x = tl.load(removed + rn[:, None] * D + od[None, :], mask=mr[:, None] & (od[None, :] < D), other=0.).to(tl.float32)
        ko = (k - x) + SCALE * (ka + kb[None, :])
        vo = (v - x) + SCALE * (va + vb[None, :])
    tl.store(key_out + rn[:, None] * D + od[None, :], ko, mask=mr[:, None] & (od[None, :] < D))
    tl.store(value_out + rn[:, None] * D + od[None, :], vo, mask=mr[:, None] & (od[None, :] < D))


@triton.jit
def _slot_fwd_kernel(x, center, slot, T: tl.constexpr, H: tl.constexpr,
                     D: tl.constexpr, M: tl.constexpr, BR: tl.constexpr):
    ir, i_bh = tl.program_id(0), tl.program_id(1)
    ib, ih = i_bh // H, i_bh % H
    rt = ir * BR + tl.arange(0, BR)
    od, om = tl.arange(0, D), tl.arange(0, M)
    xx = tl.load(x + ((ib * T + rt[:, None]) * H + ih) * D + od[None, :], mask=rt[:, None] < T, other=0.)
    c = tl.load(center + (ih * M + om[:, None]) * D + od[None, :])
    s = tl.dot(xx, tl.trans(c), allow_tf32=False)
    tl.store(slot + ((ib * T + rt[:, None]) * H + ih) * M + om[None, :], s, mask=rt[:, None] < T)


@triton.jit
def _slot_input_bwd_kernel(dslot, center, dkey_add, dkey, T: tl.constexpr,
                           H: tl.constexpr, D: tl.constexpr, M: tl.constexpr,
                           BR: tl.constexpr, BD: tl.constexpr):
    ix, i_bh = tl.program_id(0), tl.program_id(1)
    nr: tl.constexpr = tl.cdiv(T, BR)
    idd, ir = ix // nr, ix % nr
    ib, ih = i_bh // H, i_bh % H
    rt, od, om = ir * BR + tl.arange(0, BR), idd * BD + tl.arange(0, BD), tl.arange(0, M)
    ds = tl.load(dslot + ((ib * T + rt[:, None]) * H + ih) * M + om[None, :], mask=rt[:, None] < T, other=0.)
    c = tl.load(center + (ih * M + om[:, None]) * D + od[None, :], mask=od[None, :] < D, other=0.)
    dx = tl.dot(ds, c, allow_tf32=False)
    add = tl.load(dkey_add + ((ib * T + rt[:, None]) * H + ih) * D + od[None, :], mask=(rt[:, None] < T) & (od[None, :] < D), other=0.)
    tl.store(dkey + ((ib * T + rt[:, None]) * H + ih) * D + od[None, :], dx + add, mask=(rt[:, None] < T) & (od[None, :] < D))


@triton.jit
def _center_grad_partial_kernel(dslot, key, partial, B: tl.constexpr, T: tl.constexpr,
                                H: tl.constexpr, D: tl.constexpr, M: tl.constexpr,
                                BM: tl.constexpr, BD: tl.constexpr, BN: tl.constexpr,
                                NS: tl.constexpr):
    im,id_,ihs=tl.program_id(0),tl.program_id(1),tl.program_id(2)
    ih,is_=ihs//NS,ihs%NS
    om,od=im*BM+tl.arange(0,BM),id_*BD+tl.arange(0,BD)
    rows: tl.constexpr=tl.cdiv(B*T,NS); start=is_*rows
    acc=tl.zeros((BM,BD),tl.float32)
    for n0 in range(0,rows,BN):
        n=start+n0+tl.arange(0,BN); ib=n//T; it=n%T; mask=n<(B*T)
        ds=tl.load(dslot+((ib[:,None]*T+it[:,None])*H+ih)*M+om[None,:],mask=mask[:,None]& (om[None,:]<M),other=0.)
        x=tl.load(key+((ib[:,None]*T+it[:,None])*H+ih)*D+od[None,:],mask=mask[:,None]& (od[None,:]<D),other=0.)
        acc+=tl.dot(tl.trans(ds),x,allow_tf32=False)
    off=(((is_*H+ih)*tl.cdiv(M,BM)+im)*tl.cdiv(D,BD)+id_)*BM*BD
    tl.store(partial+off+tl.arange(0,BM)[:,None]*BD+tl.arange(0,BD)[None,:],acc)


@triton.jit
def _center_grad_reduce_kernel(partial, dc, H: tl.constexpr, D: tl.constexpr,
                               M: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr,
                               NS: tl.constexpr):
    im,id_,ih=tl.program_id(0),tl.program_id(1),tl.program_id(2)
    om,od=im*BM+tl.arange(0,BM),id_*BD+tl.arange(0,BD)
    acc=tl.zeros((BM,BD),tl.float32)
    for s in range(NS):
        off=(((s*H+ih)*tl.cdiv(M,BM)+im)*tl.cdiv(D,BD)+id_)*BM*BD
        acc+=tl.load(partial+off+tl.arange(0,BM)[:,None]*BD+tl.arange(0,BD)[None,:])
    tl.store(dc+(ih*M+om[:,None])*D+od[None,:],acc,mask=(om[:,None]<M)&(od[None,:]<D))


@triton.jit
def _rms_residual_bwd_kernel(key,value,removed,dkn,dvn,dkout,dvout,dk,dv,do,
                             N:tl.constexpr,D:tl.constexpr,BR:tl.constexpr,
                             CROSS_SCALE:tl.constexpr,PRE_SUBTRACTED:tl.constexpr):
    ir=tl.program_id(0); rn=ir*BR+tl.arange(0,BR); od=tl.arange(0,D); m=rn[:,None]<N
    k=tl.load(key+rn[:,None]*D+od[None,:],mask=m,other=0.).to(tl.float32)
    v=tl.load(value+rn[:,None]*D+od[None,:],mask=m,other=0.).to(tl.float32)
    gk=tl.load(dkn+rn[:,None]*D+od[None,:],mask=m,other=0.).to(tl.float32)
    gv=tl.load(dvn+rn[:,None]*D+od[None,:],mask=m,other=0.).to(tl.float32)
    yk=tl.load(dkout+rn[:,None]*D+od[None,:],mask=m,other=0.).to(tl.float32)
    yv=tl.load(dvout+rn[:,None]*D+od[None,:],mask=m,other=0.).to(tl.float32)
    eps:tl.constexpr=1.1920928955078125e-7
    if PRE_SUBTRACTED:
        kr,vr=k,v
    else:
        x=tl.load(removed+rn[:,None]*D+od[None,:],mask=m,other=0.).to(tl.float32)
        kr,vr=k-x,v-x
    rsk=tl.rsqrt(tl.sum(kr*kr,axis=1)/D+eps); rsv=tl.rsqrt(tl.sum(vr*vr,axis=1)/D+eps)
    nk,nv=kr*rsk[:,None],vr*rsv[:,None]
    drk=yk+rsk[:,None]*(gk-nk*tl.sum(gk*nk,axis=1)[:,None]/D)
    drv=yv+rsv[:,None]*(gv-nv*tl.sum(gv*nv,axis=1)[:,None]/D)
    tl.store(dk+rn[:,None]*D+od[None,:],drk,mask=m)
    tl.store(dv+rn[:,None]*D+od[None,:],drv,mask=m)
    if not PRE_SUBTRACTED:
        tl.store(do+rn[:,None]*D+od[None,:],-CROSS_SCALE*(drk+drv),mask=m)


@triton.jit
def _bias_partial_kernel(dy,partial,N:tl.constexpr,O:tl.constexpr,BO:tl.constexpr,
                         BN:tl.constexpr,NS:tl.constexpr,SCALE:tl.constexpr):
    io,is_=tl.program_id(0),tl.program_id(1); oo=io*BO+tl.arange(0,BO)
    rows:tl.constexpr=tl.cdiv(N,NS); start=is_*rows; acc=tl.zeros((BO,),tl.float32)
    for n0 in range(0,rows,BN):
        n=start+n0+tl.arange(0,BN)
        y=tl.load(dy+n[:,None]*O+oo[None,:],mask=(n[:,None]<N)&(oo[None,:]<O),other=0.)
        acc+=tl.sum(y.to(tl.float32),axis=0)
    tl.store(partial+(is_*tl.cdiv(O,BO)+io)*BO+tl.arange(0,BO),acc*SCALE)


@triton.jit
def _bias_reduce_kernel(partial,out,O:tl.constexpr,BO:tl.constexpr,NS:tl.constexpr):
    io=tl.program_id(0); oo=io*BO+tl.arange(0,BO); acc=tl.zeros((BO,),tl.float32)
    for s in range(NS): acc+=tl.load(partial+(s*tl.cdiv(O,BO)+io)*BO+tl.arange(0,BO))
    tl.store(out+oo,acc,mask=oo<O)


def _bias_grad(dy, like, scale=1.):
    n,o=dy.shape; bo=32; ns=min(64,max(1,triton.cdiv(n,512)))
    p=torch.empty((ns*triton.cdiv(o,bo)*bo,),device=dy.device,dtype=torch.float32)
    _bias_partial_kernel[(triton.cdiv(o,bo),ns)](dy,p,N=n,O=o,BO=bo,BN=32,NS=ns,SCALE=float(scale),num_warps=4)
    out=torch.empty_like(like); _bias_reduce_kernel[(triton.cdiv(o,bo),)](p,out,O=o,BO=bo,NS=ns,num_warps=4)
    return out


def _slot_forward(x,center):
    B,T,H,D=x.shape; M=center.shape[-2]; out=x.new_empty(B,T,H,M)
    _slot_fwd_kernel[(triton.cdiv(T,16),B*H)](x,center,out,T=T,H=H,D=D,M=M,BR=16,num_warps=4)
    return out


class FusedResidualSlotFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx,key,value,removed,center,kup,kbu,kdown,kbd,vup,vbu,vdown,vbd,scale,cross_scale):
        B,T,H,D=key.shape; N=B*T*H; O=kup.shape[0]; M=center.shape[-2]
        kh=key.new_empty(N,O); vh=value.new_empty(N,O); empty=key.new_empty(0)
        large=N>=16384
        if large:
            kn=key.new_empty(N,D);vn=value.new_empty(N,D)
            kp=key.new_empty(N,O);vp=value.new_empty(N,O)
        else:
            kn=vn=kp=vp=empty
        grid=(triton.cdiv(N,8),triton.cdiv(O,64))
        _residual_up_dual_kernel[grid](key,value,removed,kup,kbu,vup,vbu,kh,vh,kn,vn,kp,vp,N=N,D=D,O=O,BR=8,BO=64,STORE_AUX=large,PRE_SUBTRACTED=False,num_warps=4)
        ko=torch.empty_like(key); vo=torch.empty_like(value)
        _residual_down_dual_kernel[(triton.cdiv(N,8),triton.cdiv(D,64))](key,value,removed,kh,vh,kdown,kbd,vdown,vbd,ko,vo,N=N,D=D,O=O,BR=8,BD=64,BK=64,SCALE=float(scale),PRE_SUBTRACTED=False,num_warps=4)
        slot=_slot_forward(ko,center)
        ctx.save_for_backward(key,value,removed,center,kup,kbu,kdown,kbd,vup,vbu,vdown,vbd,ko,kh,vh,kn,vn,kp,vp)
        ctx.scale=float(scale);ctx.cross_scale=float(cross_scale);ctx.shape=(B,T,H,D,M,O);ctx.large=large
        return ko,vo,slot

    @staticmethod
    def backward(ctx,dko,dvo,dslot):
        key,value,removed,center,kup,kbu,kdown,kbd,vup,vbu,vdown,vbd,ko,kh,vh,kn,vn,kp,vp=ctx.saved_tensors
        B,T,H,D,M,O=ctx.shape;N=B*T*H
        if dko is None:dko=torch.zeros_like(key)
        if dvo is None:dvo=torch.zeros_like(value)
        if dslot is None:dslot=key.new_zeros(B,T,H,M)
        dko=dko.contiguous();dvo=dvo.contiguous();dslot=dslot.contiguous()
        # Large training tensors use cuBLAS GEMMs for input/weight gradients,
        # while Triton handles the fused RMSNorm/residual pointwise derivative.
        if ctx.large:
            dkt=dko+torch.einsum('bthm,hmd->bthd',dslot,center)
            dc=torch.einsum('bthm,bthd->hmd',dslot,ko)
            dkt2=dkt.view(N,D);dvo2=dvo.view(N,D)
            dkh=ctx.scale*torch.matmul(dkt2,kdown)
            dvh=ctx.scale*torch.matmul(dvo2,vdown)
            dkpre=torch.ops.aten.gelu_backward(dkh,kp,approximate='none')
            dvpre=torch.ops.aten.gelu_backward(dvh,vp,approximate='none')
            dkn=torch.matmul(dkpre,kup).view(B,T,H,D)
            dvn=torch.matmul(dvpre,vup).view(B,T,H,D)
            dk=torch.empty_like(key);dv=torch.empty_like(value);drem=torch.empty_like(removed)
            _rms_residual_bwd_kernel[(triton.cdiv(N,8),)](
                key,value,removed,dkn,dvn,dkt,dvo,dk,dv,drem,
                N=N,D=D,BR=8,CROSS_SCALE=ctx.cross_scale,PRE_SUBTRACTED=False,num_warps=4)
            dkup=torch.matmul(dkpre.transpose(0,1),kn)
            dkbu=dkpre.float().sum(0).to(kbu.dtype)
            dkdown=ctx.scale*torch.matmul(dkt2.transpose(0,1),kh)
            dkbd=(ctx.scale*dkt2.float().sum(0)).to(kbd.dtype)
            dvup=torch.matmul(dvpre.transpose(0,1),vn)
            dvbu=dvpre.float().sum(0).to(vbu.dtype)
            dvdown=ctx.scale*torch.matmul(dvo2.transpose(0,1),vh)
            dvbd=(ctx.scale*dvo2.float().sum(0)).to(vbd.dtype)
            return dk,dv,drem,dc,dkup,dkbu,dkdown,dkbd,dvup,dvbu,dvdown,dvbd,None,None
        dkt=torch.empty_like(key);nr=triton.cdiv(T,8)
        _slot_input_bwd_kernel[(triton.cdiv(D,64)*nr,B*H)](dslot,center,dko,dkt,T=T,H=H,D=D,M=M,BR=8,BD=64,num_warps=4)
        ns=min(32,max(1,triton.cdiv(B*T,256)));bm=32;bd=32
        partial=torch.empty(ns*H*triton.cdiv(M,bm)*triton.cdiv(D,bd)*bm*bd,device=key.device,dtype=torch.float32)
        _center_grad_partial_kernel[(triton.cdiv(M,bm),triton.cdiv(D,bd),H*ns)](dslot,ko,partial,B=B,T=T,H=H,D=D,M=M,BM=bm,BD=bd,BN=32,NS=ns,num_warps=4)
        dc=torch.empty_like(center);_center_grad_reduce_kernel[(triton.cdiv(M,bm),triton.cdiv(D,bd),H)](partial,dc,H=H,D=D,M=M,BM=bm,BD=bd,NS=ns,num_warps=4)
        kh=key.new_empty(N,O);vh=value.new_empty(N,O);kn=key.new_empty(N,D);vn=value.new_empty(N,D);kp=key.new_empty(N,O);vp=value.new_empty(N,O)
        _residual_up_dual_kernel[(triton.cdiv(N,8),triton.cdiv(O,64))](key,value,removed,kup,kbu,vup,vbu,kh,vh,kn,vn,kp,vp,N=N,D=D,O=O,BR=8,BO=64,STORE_AUX=True,PRE_SUBTRACTED=False,num_warps=4)
        dkh=_linear_input_grad_tiled(dkt.view(N,D),kdown,scale=ctx.scale)
        dvh=_linear_input_grad_tiled(dvo.view(N,D),vdown,scale=ctx.scale)
        dkpre=torch.empty_like(dkh);dvpre=torch.empty_like(dvh);ne=N*O
        _gelu_bwd_pointwise_kernel[(triton.cdiv(ne,256),)](kp,dkh,dkpre,n_elements=ne,BLOCK=256,num_warps=4)
        _gelu_bwd_pointwise_kernel[(triton.cdiv(ne,256),)](vp,dvh,dvpre,n_elements=ne,BLOCK=256,num_warps=4)
        dkn=_linear_input_grad_tiled(dkpre,kup);dvn=_linear_input_grad_tiled(dvpre,vup)
        dk=torch.empty_like(key);dv=torch.empty_like(value);drem=torch.empty_like(removed)
        _rms_residual_bwd_kernel[(triton.cdiv(N,8),)](key,value,removed,dkn,dvn,dkt,dvo,dk,dv,drem,N=N,D=D,BR=8,CROSS_SCALE=ctx.cross_scale,PRE_SUBTRACTED=False,num_warps=4)
        dkup=_triton_weight_grad(dkpre,kn,kup);dkbu=_bias_grad(dkpre,kbu)
        dkdown=_triton_weight_grad(dkt.view(N,D),kh,kdown,grad_scale=ctx.scale);dkbd=_bias_grad(dkt.view(N,D),kbd,ctx.scale)
        dvup=_triton_weight_grad(dvpre,vn,vup);dvbu=_bias_grad(dvpre,vbu)
        dvdown=_triton_weight_grad(dvo.view(N,D),vh,vdown,grad_scale=ctx.scale);dvbd=_bias_grad(dvo.view(N,D),vbd,ctx.scale)
        return dk,dv,drem,dc,dkup,dkbu,dkdown,dkbd,dvup,dvbu,dvdown,dvbd,None,None


def fused_residual_slot(key,value,removed,center,kup,kbu,kdown,kbd,vup,vbu,vdown,vbd,*,scale=.1,cross_grad_scale=.1):
    return FusedResidualSlotFunction.apply(key,value,removed,center,kup,kbu,kdown,kbd,vup,vbu,vdown,vbd,float(scale),float(cross_grad_scale))


class FusedResidualSlotPreSubtractedFunction(torch.autograd.Function):
    """Residual adapter for inputs already formed inside outer chunk output."""

    @staticmethod
    def forward(ctx,key_residual,value_residual,center,kup,kbu,kdown,kbd,vup,vbu,vdown,vbd,scale):
        B,T,H,D=key_residual.shape;N=B*T*H;O=kup.shape[0];M=center.shape[-2]
        empty=key_residual.new_empty(0)
        kh=key_residual.new_empty(N,O);vh=value_residual.new_empty(N,O)
        kn=key_residual.new_empty(N,D);vn=value_residual.new_empty(N,D)
        kp=key_residual.new_empty(N,O);vp=value_residual.new_empty(N,O)
        _residual_up_dual_kernel[(triton.cdiv(N,8),triton.cdiv(O,64))](
            key_residual,value_residual,empty,kup,kbu,vup,vbu,
            kh,vh,kn,vn,kp,vp,N=N,D=D,O=O,BR=8,BO=64,
            STORE_AUX=True,PRE_SUBTRACTED=True,num_warps=4)
        ko=torch.empty_like(key_residual);vo=torch.empty_like(value_residual)
        _residual_down_dual_kernel[(triton.cdiv(N,8),triton.cdiv(D,64))](
            key_residual,value_residual,empty,kh,vh,kdown,kbd,vdown,vbd,ko,vo,
            N=N,D=D,O=O,BR=8,BD=64,BK=64,SCALE=float(scale),
            PRE_SUBTRACTED=True,num_warps=4)
        slot=_slot_forward(ko,center)
        ctx.save_for_backward(
            key_residual,value_residual,center,kup,kbu,kdown,kbd,
            vup,vbu,vdown,vbd,ko,kh,vh,kn,vn,kp,vp)
        ctx.scale=float(scale);ctx.shape=(B,T,H,D,M,O)
        return ko,vo,slot

    @staticmethod
    def backward(ctx,dko,dvo,dslot):
        (key_residual,value_residual,center,kup,kbu,kdown,kbd,
         vup,vbu,vdown,vbd,ko,kh,vh,kn,vn,kp,vp)=ctx.saved_tensors
        B,T,H,D,M,O=ctx.shape;N=B*T*H
        if dko is None:dko=torch.zeros_like(key_residual)
        if dvo is None:dvo=torch.zeros_like(value_residual)
        if dslot is None:dslot=key_residual.new_zeros(B,T,H,M)
        dko=dko.contiguous();dvo=dvo.contiguous();dslot=dslot.contiguous()
        dkr=dko+torch.einsum('bthm,hmd->bthd',dslot,center)
        dc=torch.einsum('bthm,bthd->hmd',dslot,ko)
        dkr2=dkr.view(N,D);dvo2=dvo.view(N,D)
        dkh=ctx.scale*torch.matmul(dkr2,kdown)
        dvh=ctx.scale*torch.matmul(dvo2,vdown)
        dkpre=torch.ops.aten.gelu_backward(dkh,kp,approximate='none')
        dvpre=torch.ops.aten.gelu_backward(dvh,vp,approximate='none')
        dkn=torch.matmul(dkpre,kup).view(B,T,H,D)
        dvn=torch.matmul(dvpre,vup).view(B,T,H,D)
        dk=torch.empty_like(key_residual);dv=torch.empty_like(value_residual)
        empty=key_residual.new_empty(0)
        _rms_residual_bwd_kernel[(triton.cdiv(N,8),)](
            key_residual,value_residual,empty,dkn,dvn,dkr,dvo,
            dk,dv,empty,N=N,D=D,BR=8,CROSS_SCALE=1.0,
            PRE_SUBTRACTED=True,num_warps=4)
        dkup=torch.matmul(dkpre.transpose(0,1),kn)
        dkbu=dkpre.float().sum(0).to(kbu.dtype)
        dkdown=ctx.scale*torch.matmul(dkr2.transpose(0,1),kh)
        dkbd=(ctx.scale*dkr2.float().sum(0)).to(kbd.dtype)
        dvup=torch.matmul(dvpre.transpose(0,1),vn)
        dvbu=dvpre.float().sum(0).to(vbu.dtype)
        dvdown=ctx.scale*torch.matmul(dvo2.transpose(0,1),vh)
        dvbd=(ctx.scale*dvo2.float().sum(0)).to(vbd.dtype)
        return dk,dv,dc,dkup,dkbu,dkdown,dkbd,dvup,dvbu,dvdown,dvbd,None


def fused_residual_slot_pre_subtracted(
    key_residual,value_residual,center,kup,kbu,kdown,kbd,vup,vbu,vdown,vbd,*,scale=.1):
    return FusedResidualSlotPreSubtractedFunction.apply(
        key_residual,value_residual,center,kup,kbu,kdown,kbd,
        vup,vbu,vdown,vbd,float(scale))


class SlotProjectionFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,center):ctx.save_for_backward(x,center);return _slot_forward(x,center)
    @staticmethod
    def backward(ctx,ds):
        x,c=ctx.saved_tensors;B,T,H,D=x.shape;M=c.shape[-2];dx=torch.zeros_like(x);nr=triton.cdiv(T,8)
        _slot_input_bwd_kernel[(triton.cdiv(D,64)*nr,B*H)](ds,c,dx,dx,T=T,H=H,D=D,M=M,BR=8,BD=64,num_warps=4)
        ns=min(32,max(1,triton.cdiv(B*T,256)));bm=32;bd=32;p=torch.empty(ns*H*triton.cdiv(M,bm)*triton.cdiv(D,bd)*bm*bd,device=x.device,dtype=torch.float32)
        _center_grad_partial_kernel[(triton.cdiv(M,bm),triton.cdiv(D,bd),H*ns)](ds,x,p,B=B,T=T,H=H,D=D,M=M,BM=bm,BD=bd,BN=32,NS=ns,num_warps=4)
        dc=torch.empty_like(c);_center_grad_reduce_kernel[(triton.cdiv(M,bm),triton.cdiv(D,bd),H)](p,dc,H=H,D=D,M=M,BM=bm,BD=bd,NS=ns,num_warps=4)
        return dx,dc


def fused_slot_projection(x,center):return SlotProjectionFunction.apply(x,center)

__all__=['fused_residual_slot','fused_residual_slot_pre_subtracted','fused_slot_projection']
