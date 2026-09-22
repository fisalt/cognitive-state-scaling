"""Fused Triton projection for all four levels of GDN beta/decay controls."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from fused_hasq_bridge import _triton_weight_grad


@triton.jit
def _controls_fwd_kernel(
    x, wb, wg, bb, alog, dtb, beta, gate, sigdt,
    N: tl.constexpr, C: tl.constexpr, O: tl.constexpr, H: tl.constexpr,
    BM: tl.constexpr, BO: tl.constexpr, BK: tl.constexpr,
    beta_max: tl.constexpr, dynamic_scale: tl.constexpr,
):
    im, io = tl.program_id(0), tl.program_id(1)
    on = im * BM + tl.arange(0, BM)
    oo = io * BO + tl.arange(0, BO)
    ok = tl.arange(0, BK)
    ab = tl.zeros((BM, BO), tl.float32)
    ag = tl.zeros((BM, BO), tl.float32)
    for k0 in range(0, C, BK):
        bx = tl.load(x + on[:, None] * C + (k0 + ok[None, :]),
                     mask=(on[:, None] < N) & (k0 + ok[None, :] < C), other=0.0)
        bwb = tl.load(wb + oo[None, :] * C + (k0 + ok[:, None]),
                      mask=(oo[None, :] < O) & (k0 + ok[:, None] < C), other=0.0)
        bwg = tl.load(wg + oo[None, :] * C + (k0 + ok[:, None]),
                      mask=(oo[None, :] < O) & (k0 + ok[:, None] < C), other=0.0)
        ab += tl.dot(bx, bwb, allow_tf32=False)
        ag += tl.dot(bx, bwg, allow_tf32=False)
    bias = tl.load(bb + oo, mask=oo < O, other=0.0).to(tl.float32)
    aa = tl.load(alog + oo, mask=oo < O, other=0.0).to(tl.float32)
    db = tl.load(dtb + oo, mask=oo < O, other=0.0).to(tl.float32)
    b = tl.sigmoid(ab + bias[None, :]) * beta_max
    dt = db[None, :] + dynamic_scale * ag
    sdt = tl.sigmoid(dt)
    softplus = tl.log(1.0 + tl.exp(-tl.abs(dt))) + tl.maximum(dt, 0.0)
    g = -tl.exp(aa[None, :]) * softplus

    # o=(level,stage,head), while public output is [L,S,B,T,H].
    head = oo % H
    ls = oo // H
    out_off = ls[None, :] * N * H + on[:, None] * H + head[None, :]
    mask = (on[:, None] < N) & (oo[None, :] < O)
    tl.store(beta + out_off, b, mask=mask)
    tl.store(gate + out_off, g, mask=mask)
    tl.store(sigdt + out_off, sdt, mask=mask)


@triton.jit
def _controls_chain_bwd_kernel(
    dbeta, dgate, beta, gate, sigdt,
    drb, drg, ddt_elem, da_elem,
    N: tl.constexpr, O: tl.constexpr, H: tl.constexpr,
    BLOCK_O: tl.constexpr, beta_max: tl.constexpr,
    dynamic_scale: tl.constexpr,
):
    n = tl.program_id(0)
    oo = tl.arange(0, BLOCK_O)
    head = oo % H
    ls = oo // H
    public_off = ls * N * H + n * H + head
    mask = oo < O
    db = tl.load(dbeta + public_off, mask=mask, other=0.0).to(tl.float32)
    dg = tl.load(dgate + public_off, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(beta + public_off, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(gate + public_off, mask=mask, other=0.0).to(tl.float32)
    sd = tl.load(sigdt + public_off, mask=mask, other=0.0).to(tl.float32)
    rb = db * b * (1.0 - b / beta_max)
    # dg/ddt = -exp(A)*sigmoid(dt).  Recover exp(A) from g is ill-conditioned
    # near dt=0, so A is supplied through gate/softplus relation below in a
    # separate argument-free identity: dg/dA = g, while ddt uses sigmoid and
    # exp(A) reconstructed from -g/softplus.  Store dg*sigmoid here; the
    # caller's kernel scale supplies exp(A) through an explicit vector kernel.
    tl.store(drb + n * O + oo, rb, mask=mask)
    tl.store(ddt_elem + n * O + oo, dg * sd, mask=mask)
    tl.store(da_elem + n * O + oo, dg * g, mask=mask)
    # drg is finalized by _controls_decay_chain_kernel.


@triton.jit
def _controls_decay_chain_kernel(
    ddt_elem, alog, drg,
    N: tl.constexpr, O: tl.constexpr, BLOCK: tl.constexpr,
    dynamic_scale: tl.constexpr,
):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < N * O
    oo = off % O
    val = tl.load(ddt_elem + off, mask=mask, other=0.0).to(tl.float32)
    a = tl.load(alog + oo, mask=mask, other=0.0).to(tl.float32)
    # ddt_elem currently stores dgate*sigmoid(dt).
    ddt = -tl.exp(a) * val
    tl.store(ddt_elem + off, ddt, mask=mask)
    tl.store(drg + off, ddt * dynamic_scale, mask=mask)


@triton.jit
def _dual_linear_input_bwd_kernel(
    drb, drg, wb, wg, dx,
    N: tl.constexpr, O: tl.constexpr, C: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    im, ic = tl.program_id(0), tl.program_id(1)
    on = im * BM + tl.arange(0, BM)
    oc = ic * BN + tl.arange(0, BN)
    oo = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for o0 in range(0, O, BK):
        brb = tl.load(drb + on[:, None] * O + (o0 + oo[None, :]),
                      mask=(on[:, None] < N) & (o0 + oo[None, :] < O), other=0.0)
        brg = tl.load(drg + on[:, None] * O + (o0 + oo[None, :]),
                      mask=(on[:, None] < N) & (o0 + oo[None, :] < O), other=0.0)
        bwb = tl.load(wb + (o0 + oo[:, None]) * C + oc[None, :],
                      mask=(o0 + oo[:, None] < O) & (oc[None, :] < C), other=0.0)
        bwg = tl.load(wg + (o0 + oo[:, None]) * C + oc[None, :],
                      mask=(o0 + oo[:, None] < O) & (oc[None, :] < C), other=0.0)
        acc += tl.dot(brb, bwb, allow_tf32=False)
        acc += tl.dot(brg, bwg, allow_tf32=False)
    tl.store(dx + on[:, None] * C + oc[None, :], acc,
             mask=(on[:, None] < N) & (oc[None, :] < C))


@triton.jit
def _reduce_rows_kernel(x, out, N: tl.constexpr, O: tl.constexpr,
                        BN: tl.constexpr):
    oo = tl.program_id(0)
    on = tl.arange(0, BN)
    acc = tl.zeros((BN,), tl.float32)
    for n0 in range(0, N, BN):
        acc += tl.load(x + (n0 + on) * O + oo,
                       mask=n0 + on < N, other=0.0).to(tl.float32)
    tl.store(out + oo, tl.sum(acc, axis=0))


class FusedFourLevelControlsFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, control, beta_weight, beta_bias, decay_weight,
                a_log, dt_bias, beta_max: float, dynamic_scale: float):
        b, t, c = control.shape
        l, s, h, cw = beta_weight.shape
        assert c == cw and l == 4 and s == 2
        n, o = b*t, l*s*h
        x = control.contiguous().view(n, c)
        wb = beta_weight.contiguous().view(o, c)
        wg = decay_weight.contiguous().view(o, c)
        bb = beta_bias.contiguous().view(o)
        al = a_log.contiguous().view(o)
        dtb = dt_bias.contiguous().view(o)
        beta = torch.empty((l, s, b, t, h), device=control.device,
                           dtype=torch.float32)
        gate = torch.empty_like(beta, dtype=torch.float32)
        sigdt = torch.empty_like(beta, dtype=torch.float32)
        _controls_fwd_kernel[(triton.cdiv(n, 32), triton.cdiv(o, 32))](
            x, wb, wg, bb, al, dtb, beta, gate, sigdt,
            N=n, C=c, O=o, H=h, BM=32, BO=32, BK=32,
            beta_max=float(beta_max), dynamic_scale=float(dynamic_scale),
            num_warps=4)
        ctx.save_for_backward(x, wb, wg, al, beta, gate, sigdt)
        ctx.shape = (b, t, c, l, s, h)
        ctx.beta_max = float(beta_max)
        ctx.dynamic_scale = float(dynamic_scale)
        return beta, gate

    @staticmethod
    def backward(ctx, dbeta, dgate):
        x, wb, wg, al, beta, gate, sigdt = ctx.saved_tensors
        b, t, c, l, s, h = ctx.shape
        n, o = b*t, l*s*h
        drb = torch.empty((n, o), device=x.device, dtype=x.dtype)
        drg = torch.empty_like(drb)
        ddt = torch.empty_like(drb, dtype=torch.float32)
        da_elem = torch.empty_like(ddt)
        _controls_chain_bwd_kernel[(n,)](
            dbeta.contiguous(), dgate.contiguous(), beta, gate, sigdt,
            drb, drg, ddt, da_elem, N=n, O=o, H=h,
            BLOCK_O=triton.next_power_of_2(o), beta_max=ctx.beta_max,
            dynamic_scale=ctx.dynamic_scale, num_warps=4)
        _controls_decay_chain_kernel[(triton.cdiv(n*o, 256),)](
            ddt, al, drg, N=n, O=o, BLOCK=256,
            dynamic_scale=ctx.dynamic_scale, num_warps=4)
        dx = torch.empty_like(x)
        _dual_linear_input_bwd_kernel[(triton.cdiv(n, 32), triton.cdiv(c, 32))](
            drb, drg, wb, wg, dx, N=n, O=o, C=c,
            BM=32, BN=32, BK=32, num_warps=4)
        dwb = _triton_weight_grad(drb, x, wb).view(l, s, h, c)
        dwg = _triton_weight_grad(drg, x, wg).view(l, s, h, c)
        dbb = torch.empty((o,), device=x.device, dtype=torch.float32)
        ddtb = torch.empty_like(dbb)
        dal = torch.empty_like(dbb)
        _reduce_rows_kernel[(o,)](drb, dbb, N=n, O=o, BN=256, num_warps=4)
        _reduce_rows_kernel[(o,)](ddt, ddtb, N=n, O=o, BN=256, num_warps=4)
        _reduce_rows_kernel[(o,)](da_elem, dal, N=n, O=o, BN=256, num_warps=4)
        return (dx.view(b, t, c), dwb, dbb.view(l, s, h), dwg,
                dal.view(l, s, h), ddtb.view(l, s, h), None, None)


def fused_four_level_controls(control, beta_weight, beta_bias, decay_weight,
                              a_log, dt_bias, *, beta_max=1.0,
                              dynamic_scale=0.1):
    return FusedFourLevelControlsFunction.apply(
        control, beta_weight, beta_bias, decay_weight, a_log, dt_bias,
        beta_max, dynamic_scale)


__all__ = ["fused_four_level_controls", "FusedFourLevelControlsFunction"]
