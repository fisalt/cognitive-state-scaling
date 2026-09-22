"""Triton fused softmax/route-mixer/Has-Q bridge for four-level GDN.

For one level this operator computes, in one forward launch,

    p       = softmax(inner / temperature)
    base    = p + residual_scale * down(gelu(up(p)))
    route   = base * prod_j(2 * sigmoid(cross_j(previous_j)))
    q_outer = route @ W_rs.T + query_scale * q @ W_qs.T

The backward row kernel differentiates the whole expression.  Dedicated
Triton reduction kernels compute all weight gradients without falling back to
Torch/cuBLAS between the two GDN stages.

The production configuration uses M=64 and D=128.  Other power-of-two sizes
up to those limits are supported for correctness tests.
"""

from __future__ import annotations

from typing import Sequence

import torch
import triton
import triton.language as tl


@triton.jit
def _gelu_exact(x):
    return 0.5 * x * (1.0 + tl.erf(x * 0.7071067811865476))


@triton.jit
def _gelu_exact_grad(x):
    cdf = 0.5 * (1.0 + tl.erf(x * 0.7071067811865476))
    pdf_term = x * 0.3989422804014327 * tl.exp(-0.5 * x * x)
    return cdf + pdf_term


@triton.jit
def _softmax_rows_fwd_kernel(x, y, N: tl.constexpr, M: tl.constexpr,
                             BR: tl.constexpr, temperature: tl.constexpr):
    pid = tl.program_id(0)
    on = pid * BR + tl.arange(0, BR)
    om = tl.arange(0, M)
    mask = on[:, None] < N
    z = tl.load(x + on[:, None] * M + om[None, :], mask=mask, other=-float("inf")).to(tl.float32)
    z = z / temperature
    z -= tl.max(z, axis=1)[:, None]
    ez = tl.exp(z)
    p = ez / tl.sum(ez, axis=1)[:, None]
    tl.store(y + on[:, None] * M + om[None, :], p, mask=mask)


@triton.jit
def _linear_gelu_tiled_fwd_kernel(
    x, w, pre_y, y, N: tl.constexpr, K: tl.constexpr, O: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    im, io = tl.program_id(0), tl.program_id(1)
    om = im * BM + tl.arange(0, BM)
    oo = io * BN + tl.arange(0, BN)
    ok = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, K, BK):
        bx = tl.load(x + om[:, None] * K + (k0 + ok[None, :]),
                     mask=(om[:, None] < N) & (k0 + ok[None, :] < K), other=0.0)
        bw = tl.load(w + oo[None, :] * K + (k0 + ok[:, None]),
                     mask=(oo[None, :] < O) & (k0 + ok[:, None] < K), other=0.0)
        acc += tl.dot(bx, bw, allow_tf32=False)
    out = _gelu_exact(acc)
    tl.store(pre_y + om[:, None] * O + oo[None, :], acc,
             mask=(om[:, None] < N) & (oo[None, :] < O))
    tl.store(y + om[:, None] * O + oo[None, :], out,
             mask=(om[:, None] < N) & (oo[None, :] < O))


@triton.jit
def _linear_down_residual_tiled_fwd_kernel(
    hidden, down_w, p, base, N: tl.constexpr, M: tl.constexpr, MH: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    residual_scale: tl.constexpr,
):
    im, io = tl.program_id(0), tl.program_id(1)
    on = im * BM + tl.arange(0, BM)
    om = io * BN + tl.arange(0, BN)
    ok = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, MH, BK):
        bh = tl.load(hidden + on[:, None] * MH + (k0 + ok[None, :]),
                     mask=(on[:, None] < N) & (k0 + ok[None, :] < MH), other=0.0)
        bw = tl.load(down_w + om[None, :] * MH + (k0 + ok[:, None]),
                     mask=(om[None, :] < M) & (k0 + ok[:, None] < MH), other=0.0)
        acc += tl.dot(bh, bw, allow_tf32=False)
    bp = tl.load(p + on[:, None] * M + om[None, :],
                 mask=(on[:, None] < N) & (om[None, :] < M), other=0.0).to(tl.float32)
    out = bp + residual_scale * acc
    tl.store(base + on[:, None] * M + om[None, :], out,
             mask=(on[:, None] < N) & (om[None, :] < M))


@triton.jit
def _cross_routes_tiled_fwd_kernel(
    base, prev0, prev1, prev2, cross0, cross1, cross2, route,
    factor0, factor1, factor2,
    N: tl.constexpr, M: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
    NPREV: tl.constexpr, STORE_FACTORS: tl.constexpr,
):
    pid = tl.program_id(0)
    on = pid * BM + tl.arange(0, BM)
    om = tl.arange(0, M)
    ok = tl.arange(0, BK)
    mask = on[:, None] < N
    out = tl.load(base + on[:, None] * M + om[None, :], mask=mask, other=0.0).to(tl.float32)
    if NPREV >= 1:
        z0 = tl.zeros((BM, M), tl.float32)
        for k0 in range(0, M, BK):
            pv = tl.load(prev0 + on[:, None] * M + (k0 + ok[None, :]),
                         mask=mask & (k0 + ok[None, :] < M), other=0.0)
            cw = tl.load(cross0 + om[None, :] * M + (k0 + ok[:, None]),
                         mask=k0 + ok[:, None] < M, other=0.0)
            z0 += tl.dot(pv, cw, allow_tf32=False)
        f0 = 2.0 * tl.sigmoid(z0)
        out *= f0
        if STORE_FACTORS:
            tl.store(factor0 + on[:, None] * M + om[None, :], f0, mask=mask)
    if NPREV >= 2:
        z1 = tl.zeros((BM, M), tl.float32)
        for k0 in range(0, M, BK):
            pv = tl.load(prev1 + on[:, None] * M + (k0 + ok[None, :]),
                         mask=mask & (k0 + ok[None, :] < M), other=0.0)
            cw = tl.load(cross1 + om[None, :] * M + (k0 + ok[:, None]),
                         mask=k0 + ok[:, None] < M, other=0.0)
            z1 += tl.dot(pv, cw, allow_tf32=False)
        f1 = 2.0 * tl.sigmoid(z1)
        out *= f1
        if STORE_FACTORS:
            tl.store(factor1 + on[:, None] * M + om[None, :], f1, mask=mask)
    if NPREV >= 3:
        z2 = tl.zeros((BM, M), tl.float32)
        for k0 in range(0, M, BK):
            pv = tl.load(prev2 + on[:, None] * M + (k0 + ok[None, :]),
                         mask=mask & (k0 + ok[None, :] < M), other=0.0)
            cw = tl.load(cross2 + om[None, :] * M + (k0 + ok[:, None]),
                         mask=k0 + ok[:, None] < M, other=0.0)
            z2 += tl.dot(pv, cw, allow_tf32=False)
        f2 = 2.0 * tl.sigmoid(z2)
        out *= f2
        if STORE_FACTORS:
            tl.store(factor2 + on[:, None] * M + om[None, :], f2, mask=mask)
    tl.store(route + on[:, None] * M + om[None, :], out, mask=mask)


@triton.jit
def _outer_hasq_tiled_fwd_kernel(
    route, q, wrs, wqs, outer,
    N: tl.constexpr, M: tl.constexpr, D: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    query_scale: tl.constexpr,
):
    im, io = tl.program_id(0), tl.program_id(1)
    on = im * BM + tl.arange(0, BM)
    om = io * BN + tl.arange(0, BN)
    ok = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, M, BK):
        br = tl.load(route + on[:, None] * M + (k0 + ok[None, :]),
                     mask=(on[:, None] < N) & (k0 + ok[None, :] < M), other=0.0)
        bw = tl.load(wrs + om[None, :] * M + (k0 + ok[:, None]),
                     mask=(om[None, :] < M) & (k0 + ok[:, None] < M), other=0.0)
        acc += tl.dot(br, bw, allow_tf32=False)
    for k0 in range(0, D, BK):
        bq = tl.load(q + on[:, None] * D + (k0 + ok[None, :]),
                     mask=(on[:, None] < N) & (k0 + ok[None, :] < D), other=0.0)
        bwq = tl.load(wqs + om[None, :] * D + (k0 + ok[:, None]),
                      mask=(om[None, :] < M) & (k0 + ok[:, None] < D), other=0.0)
        acc += query_scale * tl.dot(bq, bwq, allow_tf32=False)
    tl.store(outer + on[:, None] * M + om[None, :], acc,
             mask=(on[:, None] < N) & (om[None, :] < M))


@triton.jit
def _linear_input_grad_tiled_kernel(
    dy, w, add, dx,
    N: tl.constexpr, O: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    SCALE: tl.constexpr, ADD: tl.constexpr,
):
    im, ik = tl.program_id(0), tl.program_id(1)
    on = im * BM + tl.arange(0, BM)
    ok = ik * BN + tl.arange(0, BN)
    oo = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for o0 in range(0, O, BK):
        by = tl.load(dy + on[:, None] * O + (o0 + oo[None, :]),
                     mask=(on[:, None] < N) & (o0 + oo[None, :] < O), other=0.0)
        bw = tl.load(w + (o0 + oo[:, None]) * K + ok[None, :],
                     mask=(o0 + oo[:, None] < O) & (ok[None, :] < K), other=0.0)
        acc += tl.dot(by, bw, allow_tf32=False)
    acc *= SCALE
    if ADD:
        acc += tl.load(add + on[:, None] * K + ok[None, :],
                       mask=(on[:, None] < N) & (ok[None, :] < K), other=0.0)
    tl.store(dx + on[:, None] * K + ok[None, :], acc,
             mask=(on[:, None] < N) & (ok[None, :] < K))


@triton.jit
def _cross_routes_bwd_pointwise_kernel(
    base, f0, f1, f2, dmixed, dbase, ddown_y, dz0, dz1, dz2,
    n_elements: tl.constexpr, NPREV: tl.constexpr,
    residual_scale: tl.constexpr,
    BLOCK: tl.constexpr,
):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n_elements
    b = tl.load(base + off, mask=mask, other=0.0).to(tl.float32)
    dm = tl.load(dmixed + off, mask=mask, other=0.0).to(tl.float32)
    a0 = tl.full((BLOCK,), 1.0, tl.float32)
    a1 = tl.full((BLOCK,), 1.0, tl.float32)
    a2 = tl.full((BLOCK,), 1.0, tl.float32)
    if NPREV >= 1:
        a0 = tl.load(f0 + off, mask=mask, other=1.0).to(tl.float32)
    if NPREV >= 2:
        a1 = tl.load(f1 + off, mask=mask, other=1.0).to(tl.float32)
    if NPREV >= 3:
        a2 = tl.load(f2 + off, mask=mask, other=1.0).to(tl.float32)
    db = dm * a0 * a1 * a2
    tl.store(dbase + off, db, mask=mask)
    tl.store(ddown_y + off, db * residual_scale, mask=mask)
    if NPREV >= 1:
        s = 0.5 * a0
        val = dm * b * a1 * a2 * (2.0 * s * (1.0 - s))
        tl.store(dz0 + off, val, mask=mask)
    if NPREV >= 2:
        s = 0.5 * a1
        val = dm * b * a0 * a2 * (2.0 * s * (1.0 - s))
        tl.store(dz1 + off, val, mask=mask)
    if NPREV >= 3:
        s = 0.5 * a2
        val = dm * b * a0 * a1 * (2.0 * s * (1.0 - s))
        tl.store(dz2 + off, val, mask=mask)


@triton.jit
def _gelu_bwd_pointwise_kernel(pre, dh, dpre, n_elements: tl.constexpr,
                               BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n_elements
    x = tl.load(pre + off, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(dh + off, mask=mask, other=0.0).to(tl.float32)
    tl.store(dpre + off, g * _gelu_exact_grad(x), mask=mask)


@triton.jit
def _softmax_rows_bwd_kernel(p, dp, dx, N: tl.constexpr, M: tl.constexpr,
                             BR: tl.constexpr, temperature: tl.constexpr):
    pid = tl.program_id(0)
    on = pid * BR + tl.arange(0, BR)
    om = tl.arange(0, M)
    mask = on[:, None] < N
    bp = tl.load(p + on[:, None] * M + om[None, :], mask=mask, other=0.0).to(tl.float32)
    bd = tl.load(dp + on[:, None] * M + om[None, :], mask=mask, other=0.0).to(tl.float32)
    out = bp * (bd - tl.sum(bp * bd, axis=1)[:, None]) / temperature
    tl.store(dx + on[:, None] * M + om[None, :], out, mask=mask)


def _fused_hasq_bridge_tiled_forward(inner, q, up_w, down_w, crosses, wrs_w, wqs_w,
                                     prevs, nprev, temperature, residual_scale,
                                     query_scale):
    n, m = inner.shape
    d, mh = q.shape[1], 2 * m
    p = torch.empty_like(inner)
    pre = inner.new_empty((n, mh))
    hidden = inner.new_empty((n, mh))
    base = torch.empty_like(inner)
    route = torch.empty_like(inner)
    outer = torch.empty_like(inner)
    _softmax_rows_fwd_kernel[(triton.cdiv(n, 8),)](
        inner, p, N=n, M=m, BR=8, temperature=temperature, num_warps=4)
    _linear_gelu_tiled_fwd_kernel[(triton.cdiv(n, 64), triton.cdiv(mh, 64))](
        p, up_w, pre, hidden, N=n, K=m, O=mh, BM=64, BN=64, BK=32, num_warps=4)
    _linear_down_residual_tiled_fwd_kernel[(triton.cdiv(n, 64), triton.cdiv(m, 64))](
        hidden, down_w, p, base, N=n, M=m, MH=mh, BM=64, BN=64, BK=32,
        residual_scale=residual_scale, num_warps=4)
    _cross_routes_tiled_fwd_kernel[(triton.cdiv(n, 16),)](
        base, *prevs, *crosses, route, inner, inner, inner,
        N=n, M=m, BM=16, BK=32, NPREV=nprev, STORE_FACTORS=False, num_warps=4)
    _outer_hasq_tiled_fwd_kernel[(triton.cdiv(n, 64), triton.cdiv(m, 64))](
        route, q, wrs_w, wqs_w, outer, N=n, M=m, D=d,
        BM=64, BN=64, BK=32, query_scale=query_scale, num_warps=4)
    return route, outer


def _linear_input_grad_tiled(dy, weight, *, add=None, scale=1.0):
    n, o = dy.shape
    ow, k = weight.shape
    assert o == ow
    out = dy.new_empty((n, k))
    dummy = dy if add is None else add
    _linear_input_grad_tiled_kernel[(triton.cdiv(n, 64), triton.cdiv(k, 64))](
        dy, weight, dummy, out, N=n, O=o, K=k, BM=64, BN=64, BK=32,
        SCALE=float(scale), ADD=add is not None, num_warps=4)
    return out


@triton.jit
def _fused_hasq_bridge_fwd_kernel(
    inner, q, prev0, prev1, prev2,
    up_w, down_w, cross0_w, cross1_w, cross2_w, wrs_w, wqs_w,
    route_out, outer_q_out,
    N: tl.constexpr, M: tl.constexpr, D: tl.constexpr,
    MH: tl.constexpr, BN: tl.constexpr, NPREV: tl.constexpr,
    temperature: tl.constexpr, residual_scale: tl.constexpr,
    query_scale: tl.constexpr,
):
    pid = tl.program_id(0)
    on = pid * BN + tl.arange(0, BN)
    om = tl.arange(0, M)
    oh = tl.arange(0, MH)
    od = tl.arange(0, D)
    mn = on < N

    x = tl.load(inner + on[:, None] * M + om[None, :], mask=mn[:, None], other=0.0).to(tl.float32)
    x = x / temperature
    x = x - tl.max(x, axis=1)[:, None]
    ex = tl.exp(x)
    p = ex / tl.sum(ex, axis=1)[:, None]

    up = tl.load(up_w + oh[:, None] * M + om[None, :]).to(tl.float32)
    pre = tl.dot(p, tl.trans(up), allow_tf32=False)
    hidden = _gelu_exact(pre)
    down = tl.load(down_w + om[:, None] * MH + oh[None, :]).to(tl.float32)
    base = p + residual_scale * tl.dot(hidden, tl.trans(down), allow_tf32=False)

    product = tl.full((BN, M), 1.0, tl.float32)
    if NPREV >= 1:
        pv0 = tl.load(prev0 + on[:, None] * M + om[None, :], mask=mn[:, None], other=0.0).to(tl.float32)
        cw0 = tl.load(cross0_w + om[:, None] * M + om[None, :]).to(tl.float32)
        z0 = tl.dot(pv0, tl.trans(cw0), allow_tf32=False)
        product *= 2.0 * tl.sigmoid(z0)
    if NPREV >= 2:
        pv1 = tl.load(prev1 + on[:, None] * M + om[None, :], mask=mn[:, None], other=0.0).to(tl.float32)
        cw1 = tl.load(cross1_w + om[:, None] * M + om[None, :]).to(tl.float32)
        z1 = tl.dot(pv1, tl.trans(cw1), allow_tf32=False)
        product *= 2.0 * tl.sigmoid(z1)
    if NPREV >= 3:
        pv2 = tl.load(prev2 + on[:, None] * M + om[None, :], mask=mn[:, None], other=0.0).to(tl.float32)
        cw2 = tl.load(cross2_w + om[:, None] * M + om[None, :]).to(tl.float32)
        z2 = tl.dot(pv2, tl.trans(cw2), allow_tf32=False)
        product *= 2.0 * tl.sigmoid(z2)

    route = base * product
    wrs = tl.load(wrs_w + om[:, None] * M + om[None, :]).to(tl.float32)
    qv = tl.load(q + on[:, None] * D + od[None, :], mask=mn[:, None], other=0.0).to(tl.float32)
    wqs = tl.load(wqs_w + om[:, None] * D + od[None, :]).to(tl.float32)
    outer = tl.dot(route, tl.trans(wrs), allow_tf32=False)
    outer += query_scale * tl.dot(qv, tl.trans(wqs), allow_tf32=False)

    tl.store(route_out + on[:, None] * M + om[None, :], route, mask=mn[:, None])
    tl.store(outer_q_out + on[:, None] * M + om[None, :], outer, mask=mn[:, None])


@triton.jit
def _fused_hasq_bridge_bwd_rows_kernel(
    inner, q, prev0, prev1, prev2,
    up_w, down_w, cross0_w, cross1_w, cross2_w, wrs_w, wqs_w,
    route, droute, douter,
    dinner, dq, dprev0, dprev1, dprev2,
    p_out, hidden_out, ddown_y_out, dup_y_out, dz0_out, dz1_out, dz2_out,
    N: tl.constexpr, M: tl.constexpr, D: tl.constexpr,
    MH: tl.constexpr, BN: tl.constexpr, NPREV: tl.constexpr,
    temperature: tl.constexpr, residual_scale: tl.constexpr,
    query_scale: tl.constexpr, cross_grad_scale: tl.constexpr,
):
    pid = tl.program_id(0)
    on = pid * BN + tl.arange(0, BN)
    om = tl.arange(0, M)
    oh = tl.arange(0, MH)
    od = tl.arange(0, D)
    mn = on < N

    x = tl.load(inner + on[:, None] * M + om[None, :], mask=mn[:, None], other=0.0).to(tl.float32)
    xs = x / temperature
    xs = xs - tl.max(xs, axis=1)[:, None]
    ex = tl.exp(xs)
    p = ex / tl.sum(ex, axis=1)[:, None]
    up = tl.load(up_w + oh[:, None] * M + om[None, :]).to(tl.float32)
    pre = tl.dot(p, tl.trans(up), allow_tf32=False)
    hidden = _gelu_exact(pre)
    down = tl.load(down_w + om[:, None] * MH + oh[None, :]).to(tl.float32)
    base = p + residual_scale * tl.dot(hidden, tl.trans(down), allow_tf32=False)

    f0 = tl.full((BN, M), 1.0, tl.float32)
    f1 = tl.full((BN, M), 1.0, tl.float32)
    f2 = tl.full((BN, M), 1.0, tl.float32)
    if NPREV >= 1:
        pv0 = tl.load(prev0 + on[:, None] * M + om[None, :], mask=mn[:, None], other=0.0).to(tl.float32)
        cw0 = tl.load(cross0_w + om[:, None] * M + om[None, :]).to(tl.float32)
        z0 = tl.dot(pv0, tl.trans(cw0), allow_tf32=False)
        f0 = 2.0 * tl.sigmoid(z0)
    if NPREV >= 2:
        pv1 = tl.load(prev1 + on[:, None] * M + om[None, :], mask=mn[:, None], other=0.0).to(tl.float32)
        cw1 = tl.load(cross1_w + om[:, None] * M + om[None, :]).to(tl.float32)
        z1 = tl.dot(pv1, tl.trans(cw1), allow_tf32=False)
        f1 = 2.0 * tl.sigmoid(z1)
    if NPREV >= 3:
        pv2 = tl.load(prev2 + on[:, None] * M + om[None, :], mask=mn[:, None], other=0.0).to(tl.float32)
        cw2 = tl.load(cross2_w + om[:, None] * M + om[None, :]).to(tl.float32)
        z2 = tl.dot(pv2, tl.trans(cw2), allow_tf32=False)
        f2 = 2.0 * tl.sigmoid(z2)

    dout = tl.load(douter + on[:, None] * M + om[None, :], mask=mn[:, None], other=0.0).to(tl.float32)
    dr = tl.load(droute + on[:, None] * M + om[None, :], mask=mn[:, None], other=0.0).to(tl.float32)
    wrs = tl.load(wrs_w + om[:, None] * M + om[None, :]).to(tl.float32)
    dmixed = dr + tl.dot(dout, wrs, allow_tf32=False)
    product = f0 * f1 * f2
    dbase = dmixed * product

    if NPREV >= 1:
        df0 = dmixed * base * f1 * f2
        s0 = 0.5 * f0
        dz0 = df0 * (2.0 * s0 * (1.0 - s0))
        dpv0 = cross_grad_scale * tl.dot(dz0, cw0, allow_tf32=False)
        tl.store(dprev0 + on[:, None] * M + om[None, :], dpv0, mask=mn[:, None])
        tl.store(dz0_out + on[:, None] * M + om[None, :], dz0, mask=mn[:, None])
    if NPREV >= 2:
        df1 = dmixed * base * f0 * f2
        s1 = 0.5 * f1
        dz1 = df1 * (2.0 * s1 * (1.0 - s1))
        dpv1 = cross_grad_scale * tl.dot(dz1, cw1, allow_tf32=False)
        tl.store(dprev1 + on[:, None] * M + om[None, :], dpv1, mask=mn[:, None])
        tl.store(dz1_out + on[:, None] * M + om[None, :], dz1, mask=mn[:, None])
    if NPREV >= 3:
        df2 = dmixed * base * f0 * f1
        s2 = 0.5 * f2
        dz2 = df2 * (2.0 * s2 * (1.0 - s2))
        dpv2 = cross_grad_scale * tl.dot(dz2, cw2, allow_tf32=False)
        tl.store(dprev2 + on[:, None] * M + om[None, :], dpv2, mask=mn[:, None])
        tl.store(dz2_out + on[:, None] * M + om[None, :], dz2, mask=mn[:, None])

    ddown_y = residual_scale * dbase
    dhidden = tl.dot(ddown_y, down, allow_tf32=False)
    dup_y = dhidden * _gelu_exact_grad(pre)
    dp = dbase + tl.dot(dup_y, up, allow_tf32=False)
    dx = p * (dp - tl.sum(p * dp, axis=1)[:, None]) / temperature

    wqs = tl.load(wqs_w + om[:, None] * D + od[None, :]).to(tl.float32)
    dqv = query_scale * tl.dot(dout, wqs, allow_tf32=False)
    tl.store(dinner + on[:, None] * M + om[None, :], dx, mask=mn[:, None])
    tl.store(dq + on[:, None] * D + od[None, :], dqv, mask=mn[:, None])
    tl.store(p_out + on[:, None] * M + om[None, :], p, mask=mn[:, None])
    tl.store(hidden_out + on[:, None] * MH + oh[None, :], hidden, mask=mn[:, None])
    tl.store(ddown_y_out + on[:, None] * M + om[None, :], ddown_y, mask=mn[:, None])
    tl.store(dup_y_out + on[:, None] * MH + oh[None, :], dup_y, mask=mn[:, None])


@triton.jit
def _linear_weight_grad_partial_kernel(
    dy, x, partial,
    N: tl.constexpr, O: tl.constexpr, K: tl.constexpr,
    BO: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr,
    NSPLIT: tl.constexpr, X_SCALE: tl.constexpr,
):
    io, ik, isplit = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    oo = io * BO + tl.arange(0, BO)
    ok = ik * BK + tl.arange(0, BK)
    rows_per_split: tl.constexpr = tl.cdiv(N, NSPLIT)
    start = rows_per_split * isplit
    end = tl.minimum(start + rows_per_split, N)
    acc = tl.zeros((BO, BK), tl.float32)
    for n0 in range(0, rows_per_split, BN):
        on = start + n0 + tl.arange(0, BN)
        my = (on[:, None] < end) & (on[:, None] < N) & (oo[None, :] < O)
        mx = (on[:, None] < end) & (on[:, None] < N) & (ok[None, :] < K)
        by = tl.load(dy + on[:, None] * O + oo[None, :], mask=my, other=0.0).to(tl.float32)
        bx = tl.load(x + on[:, None] * K + ok[None, :], mask=mx, other=0.0).to(tl.float32)
        acc += tl.dot(tl.trans(by), bx * X_SCALE, allow_tf32=False)
    offset = ((isplit * tl.cdiv(O, BO) + io) * tl.cdiv(K, BK) + ik) * BO * BK
    tl.store(partial + offset + tl.arange(0, BO)[:, None] * BK + tl.arange(0, BK)[None, :], acc)


@triton.jit
def _linear_weight_grad_reduce_kernel(
    partial, dw,
    O: tl.constexpr, K: tl.constexpr, BO: tl.constexpr, BK: tl.constexpr,
    NSPLIT: tl.constexpr, GRAD_SCALE: tl.constexpr,
):
    io, ik = tl.program_id(0), tl.program_id(1)
    oo = io * BO + tl.arange(0, BO)
    ok = ik * BK + tl.arange(0, BK)
    acc = tl.zeros((BO, BK), tl.float32)
    tiles_o = tl.cdiv(O, BO)
    tiles_k = tl.cdiv(K, BK)
    for s in range(NSPLIT):
        offset = ((s * tiles_o + io) * tiles_k + ik) * BO * BK
        acc += tl.load(partial + offset + tl.arange(0, BO)[:, None] * BK + tl.arange(0, BK)[None, :])
    mask = (oo[:, None] < O) & (ok[None, :] < K)
    tl.store(dw + oo[:, None] * K + ok[None, :], acc * GRAD_SCALE, mask=mask)


def _triton_weight_grad(dy: torch.Tensor, x: torch.Tensor, weight: torch.Tensor,
                        *, x_scale: float = 1.0, grad_scale: float = 1.0):
    n, out_features = dy.shape
    nx, in_features = x.shape
    assert n == nx
    bo = 32 if out_features >= 32 else triton.next_power_of_2(out_features)
    bk = 32 if in_features >= 32 else triton.next_power_of_2(in_features)
    bn = 32
    ns = min(64, max(1, triton.cdiv(n, 512)))
    to, tk = triton.cdiv(out_features, bo), triton.cdiv(in_features, bk)
    partial = torch.empty((ns * to * tk * bo * bk,), device=dy.device, dtype=torch.float32)
    _linear_weight_grad_partial_kernel[(to, tk, ns)](
        dy, x, partial, N=n, O=out_features, K=in_features,
        BO=bo, BK=bk, BN=bn, NSPLIT=ns, X_SCALE=float(x_scale),
        num_warps=4,
    )
    dw = torch.empty_like(weight)
    _linear_weight_grad_reduce_kernel[(to, tk)](
        partial, dw, O=out_features, K=in_features, BO=bo, BK=bk,
        NSPLIT=ns, GRAD_SCALE=float(grad_scale), num_warps=4,
    )
    return dw


def _fused_hasq_bridge_tiled_backward(
    inner, q, up_w, down_w, wrs_w, wqs_w,
    prevs, crosses, route, droute, douter, *, nprev,
    temperature, residual_scale, query_scale, cross_grad_scale,
    route_parameter_grad_scale,
):
    n, m = inner.shape
    d, mh = q.shape[1], 2 * m
    empty = inner.new_empty(0)

    # Recompute the bridge activations with matrix-tiled kernels.  This avoids
    # retaining ~200 MB/level at 8K while keeping every backward operation on
    # Triton kernels.
    p = torch.empty_like(inner)
    pre = inner.new_empty((n, mh))
    hidden = inner.new_empty((n, mh))
    base = torch.empty_like(inner)
    route_recomputed = torch.empty_like(inner)
    factors = [torch.empty_like(inner) if i < nprev else empty for i in range(3)]
    _softmax_rows_fwd_kernel[(triton.cdiv(n, 8),)](
        inner, p, N=n, M=m, BR=8, temperature=temperature, num_warps=4)
    _linear_gelu_tiled_fwd_kernel[(triton.cdiv(n, 64), triton.cdiv(mh, 64))](
        p, up_w, pre, hidden, N=n, K=m, O=mh,
        BM=64, BN=64, BK=32, num_warps=4)
    _linear_down_residual_tiled_fwd_kernel[(triton.cdiv(n, 64), triton.cdiv(m, 64))](
        hidden, down_w, p, base, N=n, M=m, MH=mh,
        BM=64, BN=64, BK=32, residual_scale=residual_scale, num_warps=4)
    _cross_routes_tiled_fwd_kernel[(triton.cdiv(n, 16),)](
        base, *prevs, *crosses, route_recomputed, *factors,
        N=n, M=m, BM=16, BK=32, NPREV=nprev,
        STORE_FACTORS=True, num_warps=4)

    dmixed = _linear_input_grad_tiled(douter, wrs_w, add=droute)
    dq = _linear_input_grad_tiled(douter, wqs_w, scale=query_scale)
    dbase = torch.empty_like(inner)
    ddown_y = torch.empty_like(inner)
    dzs = [torch.empty_like(inner) if i < nprev else empty for i in range(3)]
    ne = n * m
    _cross_routes_bwd_pointwise_kernel[(triton.cdiv(ne, 256),)](
        base, *factors, dmixed, dbase, ddown_y, *dzs,
        n_elements=ne, NPREV=nprev, residual_scale=residual_scale,
        BLOCK=256, num_warps=4)

    dprevs = [None, None, None]
    dcross = [None, None, None]
    for i in range(nprev):
        dprevs[i] = _linear_input_grad_tiled(
            dzs[i], crosses[i], scale=cross_grad_scale)
        dcross[i] = _triton_weight_grad(dzs[i], prevs[i], crosses[i])

    dhidden = _linear_input_grad_tiled(ddown_y, down_w)
    dup_y = torch.empty_like(hidden)
    neh = n * mh
    _gelu_bwd_pointwise_kernel[(triton.cdiv(neh, 256),)](
        pre, dhidden, dup_y, n_elements=neh, BLOCK=256, num_warps=4)
    dp = _linear_input_grad_tiled(dup_y, up_w, add=dbase)
    dinner = torch.empty_like(inner)
    _softmax_rows_bwd_kernel[(triton.cdiv(n, 8),)](
        p, dp, dinner, N=n, M=m, BR=8, temperature=temperature, num_warps=4)

    dup = _triton_weight_grad(dup_y, p, up_w)
    ddown = _triton_weight_grad(ddown_y, hidden, down_w)
    dwrs = _triton_weight_grad(
        douter, route, wrs_w, grad_scale=route_parameter_grad_scale)
    dwqs = _triton_weight_grad(douter, q, wqs_w, x_scale=query_scale)
    return dinner, dq, dup, ddown, dwrs, dwqs, dprevs, dcross


class FusedHasQBridgeFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inner, q, up_w, down_w, wrs_w, wqs_w,
                prev0, cross0_w, prev1, cross1_w, prev2, cross2_w,
                nprev: int, temperature: float, residual_scale: float,
                query_scale: float, cross_grad_scale: float,
                route_parameter_grad_scale: float):
        shape = inner.shape
        if inner.shape[:-1] != q.shape[:-1]:
            raise ValueError("inner and q must share [B,T,H]")
        m, d = inner.shape[-1], q.shape[-1]
        if m > 64 or d > 128 or (m & (m - 1)) or (d & (d - 1)):
            raise ValueError("fused bridge requires power-of-two M<=64 and D<=128")
        inner2 = inner.contiguous().view(-1, m)
        q2 = q.contiguous().view(-1, d)
        n = inner2.shape[0]
        empty = inner.new_empty(0)
        prevs = [prev0, prev1, prev2]
        crosses = [cross0_w, cross1_w, cross2_w]
        for i in range(3):
            if i < nprev:
                prevs[i] = prevs[i].contiguous().view(n, m)
            else:
                prevs[i] = empty
                crosses[i] = empty
        if n >= 4096:
            route2, outer2 = _fused_hasq_bridge_tiled_forward(
                inner2, q2, up_w, down_w, crosses, wrs_w, wqs_w, prevs,
                nprev, float(temperature), float(residual_scale), float(query_scale))
        else:
            route2 = torch.empty_like(inner2)
            outer2 = torch.empty_like(inner2)
            bn = 8
            _fused_hasq_bridge_fwd_kernel[(triton.cdiv(n, bn),)](
                inner2, q2, *prevs, up_w, down_w, *crosses, wrs_w, wqs_w,
                route2, outer2, N=n, M=m, D=d, MH=2 * m, BN=bn, NPREV=nprev,
                temperature=float(temperature), residual_scale=float(residual_scale),
                query_scale=float(query_scale), num_warps=4,
            )
        ctx.save_for_backward(inner2, q2, up_w, down_w, wrs_w, wqs_w,
                              *prevs, *crosses, route2)
        ctx.shape = shape
        ctx.nprev = int(nprev)
        ctx.temperature = float(temperature)
        ctx.residual_scale = float(residual_scale)
        ctx.query_scale = float(query_scale)
        ctx.cross_grad_scale = float(cross_grad_scale)
        ctx.route_parameter_grad_scale = float(route_parameter_grad_scale)
        return route2.view(shape), outer2.view(shape)

    @staticmethod
    def backward(ctx, droute, douter):
        (inner, q, up_w, down_w, wrs_w, wqs_w,
         prev0, prev1, prev2, cross0, cross1, cross2, route) = ctx.saved_tensors
        n, m = inner.shape
        d = q.shape[1]
        if droute is None:
            droute2 = torch.zeros_like(inner)
        else:
            droute2 = droute.contiguous().view(n, m)
        douter2 = douter.contiguous().view(n, m)
        prevs = [prev0, prev1, prev2]
        crosses = [cross0, cross1, cross2]
        if n >= 4096:
            dinner, dq, dup, ddown, dwrs, dwqs, dprevs, dcross = (
                _fused_hasq_bridge_tiled_backward(
                    inner, q, up_w, down_w, wrs_w, wqs_w,
                    prevs, crosses, route, droute2, douter2,
                    nprev=ctx.nprev, temperature=ctx.temperature,
                    residual_scale=ctx.residual_scale,
                    query_scale=ctx.query_scale,
                    cross_grad_scale=ctx.cross_grad_scale,
                    route_parameter_grad_scale=ctx.route_parameter_grad_scale,
                )
            )
            shape = ctx.shape
            dprev_shaped = [
                dprevs[i].view(shape) if i < ctx.nprev else None
                for i in range(3)
            ]
            return (dinner.view(shape), dq.view(*shape[:-1], d), dup, ddown, dwrs, dwqs,
                    dprev_shaped[0], dcross[0], dprev_shaped[1], dcross[1],
                    dprev_shaped[2], dcross[2], None, None, None, None, None, None)

        dinner = torch.empty_like(inner)
        dq = torch.empty_like(q)
        empty = inner.new_empty(0)
        dprevs = [torch.empty_like(prev0) if ctx.nprev >= 1 else empty,
                  torch.empty_like(prev1) if ctx.nprev >= 2 else empty,
                  torch.empty_like(prev2) if ctx.nprev >= 3 else empty]
        p = torch.empty_like(inner)
        hidden = inner.new_empty((n, 2 * m))
        ddown_y = torch.empty_like(inner)
        dup_y = torch.empty_like(hidden)
        dzs = [torch.empty_like(inner) if i < ctx.nprev else empty for i in range(3)]
        bn = 8
        _fused_hasq_bridge_bwd_rows_kernel[(triton.cdiv(n, bn),)](
            inner, q, prev0, prev1, prev2, up_w, down_w,
            cross0, cross1, cross2, wrs_w, wqs_w, route, droute2, douter2,
            dinner, dq, *dprevs, p, hidden, ddown_y, dup_y, *dzs,
            N=n, M=m, D=d, MH=2 * m, BN=bn, NPREV=ctx.nprev,
            temperature=ctx.temperature, residual_scale=ctx.residual_scale,
            query_scale=ctx.query_scale, cross_grad_scale=ctx.cross_grad_scale,
            num_warps=4,
        )
        dup = _triton_weight_grad(dup_y, p, up_w)
        ddown = _triton_weight_grad(ddown_y, hidden, down_w)
        dwrs = _triton_weight_grad(
            douter2, route, wrs_w, grad_scale=ctx.route_parameter_grad_scale)
        dwqs = _triton_weight_grad(
            douter2, q, wqs_w, x_scale=ctx.query_scale)
        dcross = [None, None, None]
        for i in range(ctx.nprev):
            dcross[i] = _triton_weight_grad(dzs[i], prevs[i], crosses[i])
        shape = ctx.shape
        dprev_shaped = [dprevs[i].view(shape) if i < ctx.nprev else None for i in range(3)]
        return (dinner.view(shape), dq.view(*shape[:-1], d), dup, ddown, dwrs, dwqs,
                dprev_shaped[0], dcross[0], dprev_shaped[1], dcross[1],
                dprev_shaped[2], dcross[2], None, None, None, None, None, None)


def fused_hasq_bridge(
    inner: torch.Tensor,
    q: torch.Tensor,
    up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    wrs_weight: torch.Tensor,
    wqs_weight: torch.Tensor,
    previous: Sequence[torch.Tensor],
    cross_weights: Sequence[torch.Tensor],
    *,
    temperature: float = 1.0,
    residual_scale: float = 0.01,
    query_scale: float = 1.0 / 16.0,
    cross_grad_scale: float = 0.1,
    route_parameter_grad_scale: float = 0.1,
):
    if len(previous) != len(cross_weights) or len(previous) > 3:
        raise ValueError("fused four-level bridge accepts 0..3 previous routes")
    empty = inner.new_empty(0)
    prev = list(previous) + [empty] * (3 - len(previous))
    cross = list(cross_weights) + [empty] * (3 - len(cross_weights))
    return FusedHasQBridgeFunction.apply(
        inner, q, up_weight, down_weight, wrs_weight, wqs_weight,
        prev[0], cross[0], prev[1], cross[1], prev[2], cross[2],
        len(previous), temperature, residual_scale, query_scale,
        cross_grad_scale, route_parameter_grad_scale,
    )


__all__ = ["fused_hasq_bridge", "FusedHasQBridgeFunction"]
