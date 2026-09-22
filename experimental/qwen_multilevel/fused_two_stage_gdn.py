"""Chunk-local fusion for the two-stage Has-Q gated Delta rule.

The two recurrent state scans remain the exact FLA WY/chunk scans.  Their
output phase is fused as

    inner GDN output -> softmax/route mixer -> Has-Q -> outer GDN output

so neither ``inner`` nor ``outer_query`` is written to HBM in forward.  The
route is retained because it is a true cross-level dependency.  Backward
recomputes the two omitted activations and reuses FLA's exact recurrence
backward kernels.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from fla.modules.l2norm import l2norm_bwd, l2norm_fwd
from fla.ops.common.chunk_delta_h import (
    chunk_gated_delta_rule_fwd_h,
)
from fla.ops.common.chunk_o import (
    chunk_bwd_dqkwg,
    chunk_bwd_dv_local,
)
from fla.ops.common.chunk_scaled_dot_kkt import chunk_scaled_dot_kkt_fwd
from fla.ops.delta_rule.wy_fast import (
    prepare_wy_repr_bwd,
    prepare_wy_repr_fwd,
    recompute_w_u_fwd as recompute_delta_w_u_fwd,
)
from fla.ops.gated_delta_rule.chunk import chunk_gated_delta_rule_bwd
from fla.ops.gated_delta_rule.wy_fast import recompute_w_u_fwd
from fla.ops.utils import chunk_local_cumsum, solve_tril

from chunk_gdn_value_h import (
    chunk_gated_delta_rule_bwd_dhu as chunk_value_gdn_bwd_dhu,
    chunk_gated_delta_rule_fwd_h as chunk_value_gdn_fwd_h,
)
from fused_residual_slot import (
    _center_grad_partial_kernel,
    _center_grad_reduce_kernel,
    _slot_input_bwd_kernel,
)
from fused_hasq_bridge import (
    _fused_hasq_bridge_tiled_backward,
)


_STAGE_STREAMS = {}


@triton.jit
def _merge_direct_dout_kernel(
    dout,
    dkey_residual,
    dvalue_residual,
    merged,
    N: tl.constexpr,
    RESIDUAL_GRAD_SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Materialize the outer-stage gradient with direct residuals in one pass."""
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < N
    do = tl.load(dout + offsets, mask=mask, other=0.0).to(tl.float32)
    dk = tl.load(dkey_residual + offsets, mask=mask, other=0.0).to(tl.float32)
    dv = tl.load(dvalue_residual + offsets, mask=mask, other=0.0).to(tl.float32)
    tl.store(merged + offsets, do - RESIDUAL_GRAD_SCALE * (dk + dv), mask=mask)


@triton.autotune(
    configs=[
        triton.Config({'BT': 32}, num_warps=4),
        triton.Config({'BT': 64}, num_warps=8),
        triton.Config({'BT': 128}, num_warps=8),
    ],
    key=['D', 'HAS_PRE_ADD', 'HAS_POST_ADD'],
)
@triton.jit
def _l2norm_bwd_add_kernel(
    y,
    rstd,
    dy,
    pre_add,
    post_add,
    dx,
    T: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    HAS_PRE_ADD: tl.constexpr,
    HAS_POST_ADD: tl.constexpr,
    BT: tl.constexpr,
):
    """Fuse gradient merges immediately before/after L2-normalization backward."""
    rows = tl.program_id(0) * BT + tl.arange(0, BT)
    cols = tl.arange(0, BD)
    mask = (rows[:, None] < T) & (cols[None, :] < D)
    offsets = rows[:, None] * D + cols[None, :]
    by = tl.load(y + offsets, mask=mask, other=0.0).to(tl.float32)
    bdy = tl.load(dy + offsets, mask=mask, other=0.0).to(tl.float32)
    if HAS_PRE_ADD:
        bdy += tl.load(pre_add + offsets, mask=mask, other=0.0).to(tl.float32)
    brstd = tl.load(rstd + rows, mask=rows < T, other=0.0).to(tl.float32)
    bdx = bdy * brstd[:, None]
    bdx -= tl.sum(bdy * by, axis=1)[:, None] * by * brstd[:, None]
    if HAS_POST_ADD:
        bdx += tl.load(post_add + offsets, mask=mask, other=0.0).to(tl.float32)
    tl.store(dx + offsets, bdx, mask=mask)


@triton.autotune(
    configs=[
        triton.Config({'BT': 4}, num_warps=4),
        triton.Config({'BT': 8}, num_warps=4),
        triton.Config({'BT': 16}, num_warps=8),
        triton.Config({'BT': 32}, num_warps=8),
    ],
    key=['M', 'INVERSE'],
)
@triton.jit
def _gate_scale_kernel(
    x,
    G,
    out,
    N: tl.constexpr,
    M: tl.constexpr,
    BM: tl.constexpr,
    INVERSE: tl.constexpr,
    BT: tl.constexpr,
):
    rows = tl.program_id(0) * BT + tl.arange(0, BT)
    cols = tl.arange(0, BM)
    mask = (rows[:, None] < N) & (cols[None, :] < M)
    bx = tl.load(x + rows[:, None] * M + cols[None, :],
                 mask=mask, other=0.0).to(tl.float32)
    bg = tl.load(G + rows, mask=rows < N, other=0.0).to(tl.float32)
    factor = tl.exp(bg)
    if INVERSE:
        bx /= factor[:, None]
    else:
        bx *= factor[:, None]
    tl.store(out + rows[:, None] * M + cols[None, :], bx, mask=mask)


@triton.autotune(
    configs=[
        triton.Config({'BT': 4}, num_warps=4),
        triton.Config({'BT': 8}, num_warps=4),
        triton.Config({'BT': 16}, num_warps=8),
    ],
    key=['M'],
)
@triton.jit
def _finish_inner_gate_bwd_kernel(
    dGi_boundary,
    dinner,
    inner,
    dslot_scaled,
    slot_scaled,
    G,
    dGi,
    dslot,
    N: tl.constexpr,
    M: tl.constexpr,
    BM: tl.constexpr,
    BT: tl.constexpr,
):
    rows = tl.program_id(0) * BT + tl.arange(0, BT)
    cols = tl.arange(0, BM)
    mask = (rows[:, None] < N) & (cols[None, :] < M)
    offsets = rows[:, None] * M + cols[None, :]
    bdo = tl.load(dinner + offsets, mask=mask, other=0.0).to(tl.float32)
    bo = tl.load(inner + offsets, mask=mask, other=0.0).to(tl.float32)
    bds = tl.load(dslot_scaled + offsets, mask=mask, other=0.0).to(tl.float32)
    bs = tl.load(slot_scaled + offsets, mask=mask, other=0.0).to(tl.float32)
    boundary = tl.load(dGi_boundary + rows, mask=rows < N, other=0.0).to(tl.float32)
    gate_grad = boundary + tl.sum(bdo * bo, axis=1) - tl.sum(bds * bs, axis=1)
    bg = tl.load(G + rows, mask=rows < N, other=0.0).to(tl.float32)
    tl.store(dGi + rows, gate_grad, mask=rows < N)
    tl.store(dslot + offsets, bds / tl.exp(bg)[:, None], mask=mask)


def _merge_direct_dout(dout, dkey_residual, dvalue_residual, scale):
    dout = dout.contiguous()
    dkey_residual = dkey_residual.contiguous()
    dvalue_residual = dvalue_residual.contiguous()
    merged = torch.empty_like(dout)
    n = dout.numel()
    _merge_direct_dout_kernel[(triton.cdiv(n, 1024),)](
        dout, dkey_residual, dvalue_residual, merged,
        N=n, RESIDUAL_GRAD_SCALE=float(scale), BLOCK=1024, num_warps=8)
    return merged, dkey_residual, dvalue_residual


def _l2norm_bwd_add(y, rstd, dy, *, pre_add=None, post_add=None):
    shape = y.shape
    d = shape[-1]
    y2 = y.view(-1, d)
    dy2 = dy.view(-1, d)
    pre2 = dy2 if pre_add is None else pre_add.view(-1, d)
    post2 = dy2 if post_add is None else post_add.view(-1, d)
    out = torch.empty_like(y2)
    t = y2.shape[0]
    bd = triton.next_power_of_2(d)
    _l2norm_bwd_add_kernel[(lambda meta: (triton.cdiv(t, meta['BT']),))](
        y2, rstd.view(-1), dy2, pre2, post2, out,
        T=t, D=d, BD=bd,
        HAS_PRE_ADD=pre_add is not None,
        HAS_POST_ADD=post_add is not None)
    return out.view(shape)


def _gate_scale(x, G, *, inverse):
    m = x.shape[-1]
    n = x.numel() // m
    out = torch.empty_like(x)
    bm = triton.next_power_of_2(m)
    _gate_scale_kernel[(lambda meta: (triton.cdiv(n, meta['BT']),))](
        x, G, out, N=n, M=m, BM=bm, INVERSE=bool(inverse))
    return out


def _finish_inner_gate_bwd(dGi_boundary, dinner, inner, dslot_scaled,
                           slot_scaled, G):
    m = dinner.shape[-1]
    n = dinner.numel() // m
    dGi = torch.empty_like(dGi_boundary)
    dslot = torch.empty_like(dslot_scaled)
    bm = triton.next_power_of_2(m)
    _finish_inner_gate_bwd_kernel[(lambda meta: (triton.cdiv(n, meta['BT']),))](
        dGi_boundary, dinner, inner, dslot_scaled, slot_scaled, G, dGi, dslot,
        N=n, M=m, BM=bm)
    return dGi, dslot


def _get_stage_streams(device: torch.device):
    """Return persistent per-device streams for the independent state scans."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    streams = _STAGE_STREAMS.get(index)
    if streams is None:
        streams = (torch.cuda.Stream(device=index), torch.cuda.Stream(device=index))
        _STAGE_STREAMS[index] = streams
    return streams


@triton.jit
def _gelu_exact(x):
    return 0.5 * x * (1.0 + tl.erf(x * 0.7071067811865476))


@triton.jit
def _fused_inner_bridge_kernel(
    q, qn, kn, vi, hi, gi,
    prev0, prev1, prev2,
    up_w, down_w, cross0_w, cross1_w, cross2_w, wrs_w, wqs_w,
    route_out, outer_q_out,
    T: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
    K: tl.constexpr, M: tl.constexpr, BT: tl.constexpr,
    BR: tl.constexpr, BK: tl.constexpr,
    NPREV: tl.constexpr, TEMPERATURE: tl.constexpr,
    RESIDUAL_SCALE: tl.constexpr, QUERY_SCALE: tl.constexpr,
):
    i_r, i_c, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_b, i_h = i_bh // H, i_bh % H
    nt: tl.constexpr = tl.cdiv(T, BT)

    rt = i_c * BT + i_r * BR + tl.arange(0, BR)
    ct = i_c * BT + tl.arange(0, BT)
    md_r = rt < T
    md_c = ct < T
    om = tl.arange(0, M)
    ok = tl.arange(0, BK)

    qfull = tl.load(
        q + ((i_b * T + rt[:, None]) * H + i_h) * D + tl.arange(0, D)[None, :],
        mask=md_r[:, None], other=0.0,
    )
    inner = tl.zeros((BR, M), tl.float32)
    a_inner = tl.zeros((BR, BT), tl.float32)
    hio = ((i_b * nt + i_c) * H + i_h) * K * M
    for k0 in range(0, K, BK):
        kk = k0 + ok
        qk = tl.load(
            qn + ((i_b * T + rt[:, None]) * H + i_h) * D + kk[None, :],
            mask=md_r[:, None] & (kk[None, :] < K), other=0.0,
        )
        hik = tl.load(
            hi + hio + kk[:, None] * M + om[None, :],
            mask=kk[:, None] < K, other=0.0,
        )
        kc = tl.load(
            kn + ((i_b * T + ct[:, None]) * H + i_h) * K + kk[None, :],
            mask=md_c[:, None] & (kk[None, :] < K), other=0.0,
        )
        inner += tl.dot(qk, hik, allow_tf32=False)
        a_inner += tl.dot(qk, tl.trans(kc), allow_tf32=False)

    causal = (rt[:, None] >= ct[None, :]) & md_r[:, None] & md_c[None, :]
    a_inner = tl.where(causal, a_inner, 0.0)
    vic = tl.load(
        vi + ((i_b * T + ct[:, None]) * H + i_h) * M + om[None, :],
        mask=md_c[:, None], other=0.0,
    )
    inner += tl.dot(a_inner.to(vic.dtype), vic, allow_tf32=False)
    gir = tl.load(gi + (i_b * T + rt) * H + i_h, mask=md_r, other=0.0)
    inner *= tl.exp(gir)[:, None]
    # Preserve the original inner-output BF16 boundary in registers.
    inner = inner.to(tl.bfloat16).to(tl.float32)

    xs = inner / TEMPERATURE
    xs -= tl.max(xs, axis=1)[:, None]
    ex = tl.exp(xs)
    p = ex / tl.sum(ex, axis=1)[:, None]

    oh = tl.arange(0, 2 * M)
    up = tl.load(up_w + oh[:, None] * M + om[None, :])
    hidden = _gelu_exact(tl.dot(p.to(up.dtype), tl.trans(up), allow_tf32=False))
    down = tl.load(down_w + om[:, None] * (2 * M) + oh[None, :])
    base = p + RESIDUAL_SCALE * tl.dot(hidden.to(down.dtype), tl.trans(down), allow_tf32=False)

    product = tl.full((BR, M), 1.0, tl.float32)
    flat_r = ((i_b * T + rt[:, None]) * H + i_h) * M + om[None, :]
    if NPREV >= 1:
        pv0 = tl.load(prev0 + flat_r, mask=md_r[:, None], other=0.0)
        cw0 = tl.load(cross0_w + om[:, None] * M + om[None, :])
        product *= 2.0 * tl.sigmoid(tl.dot(pv0, tl.trans(cw0), allow_tf32=False))
    if NPREV >= 2:
        pv1 = tl.load(prev1 + flat_r, mask=md_r[:, None], other=0.0)
        cw1 = tl.load(cross1_w + om[:, None] * M + om[None, :])
        product *= 2.0 * tl.sigmoid(tl.dot(pv1, tl.trans(cw1), allow_tf32=False))
    if NPREV >= 3:
        pv2 = tl.load(prev2 + flat_r, mask=md_r[:, None], other=0.0)
        cw2 = tl.load(cross2_w + om[:, None] * M + om[None, :])
        product *= 2.0 * tl.sigmoid(tl.dot(pv2, tl.trans(cw2), allow_tf32=False))
    route = base * product

    wrs = tl.load(wrs_w + om[:, None] * M + om[None, :]).to(tl.float32)
    wqs = tl.load(wqs_w + om[:, None] * D + tl.arange(0, D)[None, :]).to(tl.float32)
    outer_q = tl.dot(route, tl.trans(wrs), allow_tf32=False)
    outer_q += QUERY_SCALE * tl.dot(qfull, tl.trans(wqs), allow_tf32=False)
    tl.store(route_out + flat_r, route, mask=md_r[:, None])
    tl.store(outer_q_out + flat_r, outer_q, mask=md_r[:, None])


@triton.jit
def _fused_two_stage_output_kernel(
    q, qn, kn, slotn, vi, hi, gi, vo, ho, go,
    residual_key, residual_value, next_center,
    prev0, prev1, prev2,
    up_w, down_w, cross0_w, cross1_w, cross2_w, wrs_w, wqs_w,
    route_out, inner_out, outer_qn_out, outer_q_rstd_out,
    out, key_residual_out, value_residual_out, next_slot_out,
    T: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
    K: tl.constexpr, M: tl.constexpr, BT: tl.constexpr,
    BR: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
    NPREV: tl.constexpr, TEMPERATURE: tl.constexpr,
    RESIDUAL_SCALE: tl.constexpr, QUERY_SCALE: tl.constexpr,
    WRITE_RESIDUAL: tl.constexpr, STORE_INNER: tl.constexpr,
    STORE_OUTER_AUX: tl.constexpr, WRITE_NEXT_SLOT: tl.constexpr,
):
    pid_x, i_c, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    nrb: tl.constexpr = tl.cdiv(BT, BR)
    i_v, i_r = pid_x // nrb, pid_x % nrb
    i_b, i_h = i_bh // H, i_bh % H
    nt: tl.constexpr = tl.cdiv(T, BT)

    rt = i_c * BT + i_r * BR + tl.arange(0, BR)
    ct = i_c * BT + tl.arange(0, BT)
    md_r = rt < T
    md_c = ct < T
    om = tl.arange(0, M)
    od = i_v * BV + tl.arange(0, BV)
    ok = tl.arange(0, BK)

    # q is used by both the inner recurrence and the direct Has-Q branch.
    qfull = tl.load(
        q + ((i_b * T + rt[:, None]) * H + i_h) * D + tl.arange(0, D)[None, :],
        mask=md_r[:, None], other=0.0,
    )
    inner = tl.zeros((BR, M), tl.float32)
    a_inner = tl.zeros((BR, BT), tl.float32)
    hio = ((i_b * nt + i_c) * H + i_h) * K * M
    for k0 in range(0, K, BK):
        kk = k0 + ok
        qk = tl.load(
            qn + ((i_b * T + rt[:, None]) * H + i_h) * D + kk[None, :],
            mask=md_r[:, None] & (kk[None, :] < K), other=0.0,
        )
        hik = tl.load(
            hi + hio + kk[:, None] * M + om[None, :],
            mask=(kk[:, None] < K), other=0.0,
        )
        kc = tl.load(
            kn + ((i_b * T + ct[:, None]) * H + i_h) * K + kk[None, :],
            mask=md_c[:, None] & (kk[None, :] < K), other=0.0,
        )
        inner += tl.dot(qk, hik, allow_tf32=False)
        a_inner += tl.dot(qk, tl.trans(kc), allow_tf32=False)

    causal = (rt[:, None] >= ct[None, :]) & md_r[:, None] & md_c[None, :]
    a_inner = tl.where(causal, a_inner, 0.0)
    vic = tl.load(
        vi + ((i_b * T + ct[:, None]) * H + i_h) * M + om[None, :],
        mask=md_c[:, None], other=0.0,
    )
    inner += tl.dot(a_inner.to(vic.dtype), vic, allow_tf32=False)
    gir = tl.load(gi + (i_b * T + rt) * H + i_h, mask=md_r, other=0.0)
    inner *= tl.exp(gir)[:, None]
    # Match the former chunk_fwd_o HBM boundary before bridge math.
    inner = inner.to(tl.bfloat16).to(tl.float32)
    flat_r = ((i_b * T + rt[:, None]) * H + i_h) * M + om[None, :]
    if STORE_INNER:
        tl.store(inner_out + flat_r, inner, mask=md_r[:, None])

    xs = inner / TEMPERATURE
    xs -= tl.max(xs, axis=1)[:, None]
    ex = tl.exp(xs)
    p = ex / tl.sum(ex, axis=1)[:, None]

    oh = tl.arange(0, 2 * M)
    up = tl.load(up_w + oh[:, None] * M + om[None, :])
    hidden = _gelu_exact(tl.dot(p.to(up.dtype), tl.trans(up), allow_tf32=False))
    down = tl.load(down_w + om[:, None] * (2 * M) + oh[None, :])
    base = p + RESIDUAL_SCALE * tl.dot(hidden.to(down.dtype), tl.trans(down), allow_tf32=False)

    product = tl.full((BR, M), 1.0, tl.float32)
    if NPREV >= 1:
        pv0 = tl.load(prev0 + flat_r, mask=md_r[:, None], other=0.0)
        cw0 = tl.load(cross0_w + om[:, None] * M + om[None, :])
        product *= 2.0 * tl.sigmoid(tl.dot(pv0, tl.trans(cw0), allow_tf32=False))
    if NPREV >= 2:
        pv1 = tl.load(prev1 + flat_r, mask=md_r[:, None], other=0.0)
        cw1 = tl.load(cross1_w + om[:, None] * M + om[None, :])
        product *= 2.0 * tl.sigmoid(tl.dot(pv1, tl.trans(cw1), allow_tf32=False))
    if NPREV >= 3:
        pv2 = tl.load(prev2 + flat_r, mask=md_r[:, None], other=0.0)
        cw2 = tl.load(cross2_w + om[:, None] * M + om[None, :])
        product *= 2.0 * tl.sigmoid(tl.dot(pv2, tl.trans(cw2), allow_tf32=False))
    route = base * product

    if i_v == 0:
        tl.store(route_out + flat_r, route, mask=md_r[:, None])

    wrs = tl.load(wrs_w + om[:, None] * M + om[None, :])
    wqs = tl.load(wqs_w + om[:, None] * D + tl.arange(0, D)[None, :])
    oq = tl.dot(route.to(wrs.dtype), tl.trans(wrs), allow_tf32=False)
    oq += QUERY_SCALE * tl.dot(qfull, tl.trans(wqs), allow_tf32=False)
    # Match the former bridge output boundary before outer-query L2 norm.
    oq = oq.to(tl.bfloat16).to(tl.float32)
    oq_rstd = tl.rsqrt(tl.sum(oq * oq, axis=1) + 1e-6)
    oq *= oq_rstd[:, None]
    oq = oq.to(tl.bfloat16)
    if STORE_OUTER_AUX:
        tl.store(outer_qn_out + flat_r, oq, mask=md_r[:, None])
        tl.store(outer_q_rstd_out + (i_b * T + rt) * H + i_h,
                 oq_rstd, mask=md_r)

    outer = tl.zeros((BR, BV), tl.float32)
    a_outer = tl.zeros((BR, BT), tl.float32)
    hoo = ((i_b * nt + i_c) * H + i_h) * M * D
    hom = tl.load(
        ho + hoo + om[:, None] * D + od[None, :],
        mask=od[None, :] < D, other=0.0,
    )
    sc = tl.load(
        slotn + ((i_b * T + ct[:, None]) * H + i_h) * M + om[None, :],
        mask=md_c[:, None], other=0.0,
    )
    outer += tl.dot(oq, hom, allow_tf32=False)
    a_outer += tl.dot(oq, tl.trans(sc), allow_tf32=False)

    gor = tl.load(go + (i_b * T + rt) * H + i_h, mask=md_r, other=0.0)
    goc = tl.load(go + (i_b * T + ct) * H + i_h, mask=md_c, other=0.0)
    outer *= tl.exp(gor)[:, None]
    a_outer *= tl.exp(gor[:, None] - goc[None, :])
    a_outer = tl.where(causal, a_outer, 0.0)
    voc = tl.load(
        vo + ((i_b * T + ct[:, None]) * H + i_h) * D + od[None, :],
        mask=md_c[:, None] & (od[None, :] < D), other=0.0,
    )
    outer += tl.dot(a_outer.to(voc.dtype), voc, allow_tf32=False)
    outer_round = outer.to(tl.bfloat16)
    out_ptrs = out + ((i_b * T + rt[:, None]) * H + i_h) * D + od[None, :]
    out_mask = md_r[:, None] & (od[None, :] < D)
    tl.store(
        out_ptrs, outer_round, mask=out_mask,
    )
    if WRITE_RESIDUAL:
        rk = tl.load(residual_key + ((i_b * T + rt[:, None]) * H + i_h) * D + od[None, :],
                     mask=out_mask, other=0.0)
        rv = tl.load(residual_value + ((i_b * T + rt[:, None]) * H + i_h) * D + od[None, :],
                     mask=out_mask, other=0.0)
        key_base = (rk - outer_round).to(tl.bfloat16)
        value_base = (rv - outer_round).to(tl.bfloat16)
        tl.store(key_residual_out + ((i_b * T + rt[:, None]) * H + i_h) * D + od[None, :],
                 key_base, mask=out_mask)
        tl.store(value_residual_out + ((i_b * T + rt[:, None]) * H + i_h) * D + od[None, :],
                 value_base, mask=out_mask)
        if WRITE_NEXT_SLOT:
            center = tl.load(next_center + (i_h * M + om[:, None]) * D + od[None, :])
            next_slot = tl.dot(key_base, tl.trans(center), allow_tf32=False)
            tl.store(next_slot_out + ((i_b * T + rt[:, None]) * H + i_h) * M + om[None, :],
                     next_slot, mask=md_r[:, None])


@triton.jit
def _hasq_from_route_kernel(
    route, q, wrs_w, wqs_w, outer_q,
    N: tl.constexpr, M: tl.constexpr, D: tl.constexpr,
    BR: tl.constexpr, QUERY_SCALE: tl.constexpr,
):
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    om = tl.arange(0, M)
    od = tl.arange(0, D)
    mask = rows < N
    r = tl.load(route + rows[:, None] * M + om[None, :],
                mask=mask[:, None], other=0.0)
    qv = tl.load(q + rows[:, None] * D + od[None, :],
                 mask=mask[:, None], other=0.0)
    wrs = tl.load(wrs_w + om[:, None] * M + om[None, :])
    wqs = tl.load(wqs_w + om[:, None] * D + od[None, :])
    out = tl.dot(r, tl.trans(wrs), allow_tf32=False)
    out += QUERY_SCALE * tl.dot(qv, tl.trans(wqs), allow_tf32=False)
    tl.store(outer_q + rows[:, None] * M + om[None, :], out,
             mask=mask[:, None])


def _recompute_outer_query(route, q, wrs_w, wqs_w, query_scale):
    outer_q = torch.empty_like(route)
    n, m, d = route.numel() // route.shape[-1], route.shape[-1], q.shape[-1]
    _hasq_from_route_kernel[(triton.cdiv(n, 32),)](
        route, q, wrs_w, wqs_w, outer_q,
        N=n, M=m, D=d, BR=32, QUERY_SCALE=float(query_scale),
        num_warps=8, num_stages=2)
    return l2norm_fwd(outer_q)


def _launch_fused_two_stage_output(
    q, qn, keyn, slotn, vi, hi, Gi, vo, ho, Go,
    key, value, up_w, down_w, wrs_w, wqs_w, prevs, crosses,
    *, temperature, residual_scale, query_scale, write_residual,
    next_center=None,
):
    B, T, H, D = q.shape
    K, M = keyn.shape[-1], slotn.shape[-1]
    nprev = len(prevs)
    empty = q.new_empty(0)
    prev_pad = list(prevs) + [empty] * (3 - nprev)
    cross_pad = list(crosses) + [empty] * (3 - nprev)
    route = torch.empty_like(slotn)
    inner = torch.empty_like(slotn)
    out = torch.empty_like(q)
    key_residual = torch.empty_like(key) if write_residual else empty
    value_residual = torch.empty_like(value) if write_residual else empty
    next_slot = torch.empty_like(slotn) if next_center is not None else empty
    center_arg = next_center if next_center is not None else empty
    br = 32 if nprev in (0, 2) else 16
    nw = 8 if br == 32 else 4
    bt, bk, bv = 64, min(64, K), 128
    nt = triton.cdiv(T, bt)
    grid = (triton.cdiv(D, bv) * triton.cdiv(bt, br), nt, B * H)
    _fused_two_stage_output_kernel[grid](
        q, qn, keyn, slotn, vi, hi, Gi, vo, ho, Go, key, value, center_arg,
        *prev_pad, up_w, down_w, *cross_pad, wrs_w, wqs_w,
        route, inner, empty, empty, out, key_residual, value_residual, next_slot,
        T=T, H=H, D=D, K=K, M=M, BT=bt, BR=br, BK=bk, BV=bv,
        NPREV=nprev, TEMPERATURE=float(temperature),
        RESIDUAL_SCALE=float(residual_scale), QUERY_SCALE=float(query_scale),
        WRITE_RESIDUAL=bool(write_residual), STORE_INNER=True,
        STORE_OUTER_AUX=False, WRITE_NEXT_SLOT=next_center is not None,
        num_warps=nw, num_stages=2)
    return out, route, inner, key_residual, value_residual, next_slot


def _prepare_inner(keyn, slot, g, beta, h0, output_final_state):
    G = chunk_local_cumsum(g, chunk_size=64)
    slot_scaled = _gate_scale(slot, G, inverse=True)
    w, u, A = prepare_wy_repr_fwd(k=keyn, v=slot_scaled, beta=beta, cu_seqlens=None)
    h, vnew, ht = chunk_value_gdn_fwd_h(
        k=keyn, w=w, u=u, g=None, gk=None, gv=None, gvs=G,
        initial_state=h0, output_final_state=output_final_state, cu_seqlens=None,
    )
    return G, A, h, vnew, ht


def _prepare_outer(slotn, value, g, beta, h0, output_final_state):
    G = chunk_local_cumsum(g, chunk_size=64)
    A = chunk_scaled_dot_kkt_fwd(
        k=slotn, g=G, beta=beta, cu_seqlens=None, output_dtype=torch.float32)
    A = solve_tril(A=A, cu_seqlens=None, output_dtype=slotn.dtype)
    w, u = recompute_w_u_fwd(
        k=slotn, v=value, beta=beta, A=A, g=G, cu_seqlens=None)
    h, vnew, ht = chunk_gated_delta_rule_fwd_h(
        k=slotn, w=w, u=u, g=G, initial_state=h0,
        output_final_state=output_final_state, cu_seqlens=None)
    return G, A, h, vnew, ht


def fused_two_stage_output_only(
    q, qn, keyn, slotn, vi, hi, Gi, vo, ho, Go,
    up_w, down_w, wrs_w, wqs_w, previous_routes, cross_weights,
    *, temperature=1.0, residual_scale=.01, query_scale=1/16,
    block_rows=8, num_warps=4, store_inner=False, store_outer_aux=False,
):
    """Forward-only benchmark entry for the three-stage output fusion."""
    B,T,H,D=q.shape;K=keyn.shape[-1];M=slotn.shape[-1]
    route=torch.empty_like(slotn);inner=torch.empty_like(slotn)
    outer_qn=torch.empty_like(slotn);outer_q_rstd=torch.empty(q.shape[:-1],device=q.device,dtype=torch.float32)
    out=torch.empty_like(q);empty=q.new_empty(0)
    prevs=list(previous_routes)+[empty]*(3-len(previous_routes))
    crosses=list(cross_weights)+[empty]*(3-len(cross_weights))
    bt,br,bk,bv=64,int(block_rows),min(64,K),128
    nt=triton.cdiv(T,bt)
    grid=(triton.cdiv(D,bv)*triton.cdiv(bt,br),nt,B*H)
    _fused_two_stage_output_kernel[grid](
        q,qn,keyn,slotn,vi,hi,Gi,vo,ho,Go,q,q,empty,
        *prevs,up_w,down_w,*crosses,wrs_w,wqs_w,
        route,inner,outer_qn,outer_q_rstd,out,empty,empty,empty,
        T=T,H=H,D=D,K=K,M=M,BT=bt,BR=br,BK=bk,BV=bv,
        NPREV=len(previous_routes),TEMPERATURE=float(temperature),
        RESIDUAL_SCALE=float(residual_scale),QUERY_SCALE=float(query_scale),
        WRITE_RESIDUAL=False,STORE_INNER=bool(store_inner),
        STORE_OUTER_AUX=bool(store_outer_aux),WRITE_NEXT_SLOT=False,
        num_warps=int(num_warps),num_stages=2)
    return out,route


class FusedTwoStageGDNFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, key, slot, value, g_i, beta_i, g_o, beta_o,
                h0_i, h0_o, up_w, down_w, wrs_w, wqs_w,
                prev0, cross0, prev1, cross1, prev2, cross2, next_center,
                nprev, temperature, residual_scale, query_scale,
                cross_grad_scale, route_parameter_grad_scale,
                output_final_state, residual_grad_scale, write_residual,
                write_next_slot):
        B, T, H, D = q.shape
        K, M = key.shape[-1], slot.shape[-1]
        if K != D or M > 64 or D > 128 or T < 16:
            raise ValueError("fused two-stage GDN requires K=D<=128, M<=64 and T>=16")
        qn, q_rstd = l2norm_fwd(q)
        keyn, key_rstd = l2norm_fwd(key)
        slotn, slot_rstd = l2norm_fwd(slot)
        # The outer WY/state scan does not depend on the inner route/query.
        # Run it concurrently with inner scan -> inner output -> Has-Q bridge,
        # then join only for the final outer output kernel.
        current = torch.cuda.current_stream(q.device)
        inner_stream, outer_stream = _get_stage_streams(q.device)
        inner_stream.wait_stream(current)
        outer_stream.wait_stream(current)
        empty = q.new_empty(0)
        prevs = [prev0, prev1, prev2]
        crosses = [cross0, cross1, cross2]
        for i in range(3):
            if i >= int(nprev):
                prevs[i] = empty
                crosses[i] = empty
        with torch.cuda.stream(outer_stream):
            Go, Ao, ho, vo, hto = _prepare_outer(
                slotn, value, g_o, beta_o, h0_o, output_final_state)
        with torch.cuda.stream(inner_stream):
            Gi, Ai, hi, vi, hti = _prepare_inner(
                keyn, slot, g_i, beta_i, h0_i, output_final_state)
        current.wait_stream(inner_stream)
        current.wait_stream(outer_stream)
        center_arg = next_center if bool(write_next_slot) else None
        out, route, inner, key_residual, value_residual, next_slot = (
            _launch_fused_two_stage_output(
                q, qn, keyn, slotn, vi, hi, Gi, vo, ho, Go, key, value,
                up_w, down_w, wrs_w, wqs_w,
                prevs[:int(nprev)], crosses[:int(nprev)],
                temperature=float(temperature),
                residual_scale=float(residual_scale),
                query_scale=float(query_scale),
                write_residual=bool(write_residual), next_center=center_arg))

        h0i_saved = h0_i if h0_i is not None else q.new_empty(0)
        h0o_saved = h0_o if h0_o is not None else q.new_empty(0)
        ctx.save_for_backward(
            q, qn, q_rstd, keyn, key_rstd, slot, slotn, slot_rstd, value,
            inner,
            Gi, Ai, Go, Ao, beta_i, beta_o, h0i_saved, h0o_saved,
            up_w, down_w, wrs_w, wqs_w, *prevs, *crosses, route,
            next_center, key_residual)
        ctx.has_h0i = h0_i is not None
        ctx.has_h0o = h0_o is not None
        ctx.nprev = int(nprev)
        ctx.temperature = float(temperature)
        ctx.residual_scale = float(residual_scale)
        ctx.query_scale = float(query_scale)
        ctx.cross_grad_scale = float(cross_grad_scale)
        ctx.route_parameter_grad_scale = float(route_parameter_grad_scale)
        ctx.residual_grad_scale = float(residual_grad_scale)
        ctx.write_residual = bool(write_residual)
        ctx.write_next_slot = bool(write_next_slot)
        return (out, route, hti if output_final_state else None,
                hto if output_final_state else None, key_residual,
                value_residual, next_slot)

    @staticmethod
    def backward(ctx, dout, droute, dhti, dhto, dkey_residual, dvalue_residual,
                 dnext_slot):
        (q, qn, q_rstd, keyn, key_rstd, slot, slotn, slot_rstd, value,
         inner,
         Gi, Ai, Go, Ao, beta_i, beta_o, h0i_saved, h0o_saved,
         up_w, down_w, wrs_w, wqs_w,
         prev0, prev1, prev2, cross0, cross1, cross2, route,
         next_center, key_residual) = ctx.saved_tensors
        h0i = h0i_saved if ctx.has_h0i else None
        h0o = h0o_saved if ctx.has_h0o else None
        prevs, crosses = [prev0, prev1, prev2], [cross0, cross1, cross2]
        outer_qn, outer_q_rstd = _recompute_outer_query(
            route, q, wrs_w, wqs_w, ctx.query_scale)
        # Gradients arriving from the fused inter-level residual kernel are not
        # guaranteed to preserve the [B,T,H,D] contiguous layout.  The raw FLA
        # backward entry points below consume pointer-linear tensors.
        dout = dout.contiguous()
        direct_key = direct_value = None
        dnext_center = None
        if ctx.write_next_slot:
            if dnext_slot is None:
                dnext_slot = torch.zeros_like(route)
            if dkey_residual is None:
                dkey_residual = torch.zeros_like(key_residual)
            Bc, Tc, Hc, Dc = key_residual.shape
            Mc = next_center.shape[-2]
            merged = torch.empty_like(key_residual)
            nr = triton.cdiv(Tc, 8)
            _slot_input_bwd_kernel[(triton.cdiv(Dc, 64) * nr, Bc * Hc)](
                dnext_slot.contiguous(), next_center, dkey_residual.contiguous(), merged,
                T=Tc, H=Hc, D=Dc, M=Mc, BR=8, BD=64, num_warps=4)
            dkey_residual = merged
            ns = min(32, max(1, triton.cdiv(Bc * Tc, 256)))
            bm, bd = 32, 32
            partial = torch.empty(
                ns * Hc * triton.cdiv(Mc, bm) * triton.cdiv(Dc, bd) * bm * bd,
                device=key_residual.device, dtype=torch.float32)
            _center_grad_partial_kernel[(triton.cdiv(Mc, bm), triton.cdiv(Dc, bd), Hc * ns)](
                dnext_slot.contiguous(), key_residual, partial,
                B=Bc, T=Tc, H=Hc, D=Dc, M=Mc, BM=bm, BD=bd, BN=32, NS=ns,
                num_warps=4)
            dnext_center = torch.empty_like(next_center)
            _center_grad_reduce_kernel[(triton.cdiv(Mc, bm), triton.cdiv(Dc, bd), Hc)](
                partial, dnext_center, H=Hc, D=Dc, M=Mc, BM=bm, BD=bd, NS=ns,
                num_warps=4)
        if ctx.write_residual:
            if dkey_residual is None:
                dkey_residual = torch.zeros_like(keyn)
            if dvalue_residual is None:
                dvalue_residual = torch.zeros_like(value)
            dout, dkey_residual, dvalue_residual = _merge_direct_dout(
                dout, dkey_residual, dvalue_residual, ctx.residual_grad_scale)
            direct_key = dkey_residual
            direct_value = dvalue_residual
        if droute is not None:
            droute = droute.contiguous()
        if dhti is not None:
            dhti = dhti.contiguous()
        if dhto is not None:
            dhto = dhto.contiguous()

        slot_scaled = _gate_scale(slot, Gi, inverse=True)
        wi, ui = recompute_delta_w_u_fwd(
            k=keyn, v=slot_scaled, beta=beta_i, A=Ai, cu_seqlens=None)
        hi, vinew, hti = chunk_value_gdn_fwd_h(
            k=keyn, w=wi, u=ui, g=None, gk=None, gv=None, gvs=Gi,
            initial_state=h0i, output_final_state=True, cu_seqlens=None)
        B, T, H, M = slot.shape
        D = q.shape[-1]
        n = B * T * H
        douter_qn, dslot_outer_n, dvalue, dbeta_o, dg_o, dh0o = (
            chunk_gated_delta_rule_bwd(
                q=outer_qn, k=slotn, v=value, g=Go, beta=beta_o, A=Ao,
                scale=1.0, initial_state=h0o, do=dout, dht=dhto,
                cu_seqlens=None))
        douter_q = l2norm_bwd(outer_qn, outer_q_rstd, douter_qn)
        if droute is None:
            droute = torch.zeros_like(route)
        dinner, dq_direct, dup, ddown, dwrs, dwqs, dprevs, dcrosses = (
            _fused_hasq_bridge_tiled_backward(
                inner.view(n, M), q.view(n, D), up_w, down_w, wrs_w, wqs_w,
                [x.view(n, M) if i < ctx.nprev else x for i, x in enumerate(prevs)],
                crosses, route.view(n, M), droute.contiguous().view(n, M),
                douter_q.contiguous().view(n, M), nprev=ctx.nprev,
                temperature=ctx.temperature, residual_scale=ctx.residual_scale,
                query_scale=ctx.query_scale, cross_grad_scale=ctx.cross_grad_scale,
                route_parameter_grad_scale=ctx.route_parameter_grad_scale))
        dinner = dinner.view(B, T, H, M)

        dinner_scaled = _gate_scale(dinner, Gi, inverse=False)
        du_local = chunk_bwd_dv_local(
            q=qn, k=keyn, do=dinner_scaled, g=None, scale=1.0, cu_seqlens=None)
        dhi, dh0i, dui, _, dGi_boundary = chunk_value_gdn_bwd_dhu(
            q=qn, k=keyn, w=wi, g=None, gv=None, gvs=Gi, h=hi, ht=hti,
            h0=h0i, dht=dhti, do=dinner_scaled, dv=du_local,
            scale=1.0, cu_seqlens=None)
        dqn, dkeyn, dwi, _ = chunk_bwd_dqkwg(
            q=qn, k=keyn, v=vinew, h=hi, w=wi, dv=dui,
            do=dinner_scaled, dh=dhi, g=None, scale=1.0, cu_seqlens=None)
        dkey2, dslot_scaled, dbeta_i = prepare_wy_repr_bwd(
            k=keyn, v=slot_scaled, beta=beta_i, A=Ai,
            dw=dwi, du=dui, cu_seqlens=None)
        dGi, dslot_inner = _finish_inner_gate_bwd(
            dGi_boundary, dinner, inner, dslot_scaled, slot_scaled, Gi)
        dg_i = chunk_local_cumsum(dGi, chunk_size=64, reverse=True).to(Gi.dtype)
        dq = _l2norm_bwd_add(
            qn, q_rstd, dqn, post_add=dq_direct.view_as(q))
        dkey = _l2norm_bwd_add(
            keyn, key_rstd, dkeyn, pre_add=dkey2, post_add=direct_key)
        dslot = _l2norm_bwd_add(
            slotn, slot_rstd, dslot_outer_n, post_add=dslot_inner)
        if direct_value is not None:
            dvalue = dvalue + direct_value
        dprev_shaped = [
            dprevs[i].view_as(route) if i < ctx.nprev else None for i in range(3)]
        return (
            dq, dkey, dslot, dvalue, dg_i, dbeta_i.to(beta_i.dtype),
            dg_o, dbeta_o.to(beta_o.dtype), dh0i, dh0o,
            dup, ddown, dwrs, dwqs,
            dprev_shaped[0], dcrosses[0], dprev_shaped[1], dcrosses[1],
             dprev_shaped[2], dcrosses[2], dnext_center,
             None, None, None, None, None, None, None, None, None, None)


def fused_two_stage_gdn(q, key, slot, value, g_i, beta_i, g_o, beta_o,
                        h0_i, h0_o, up_w, down_w, wrs_w, wqs_w,
                        previous_routes, cross_weights, *, temperature=1.0,
                        residual_scale=0.01, query_scale=1.0 / 16.0,
                        cross_grad_scale=0.1, route_parameter_grad_scale=0.1,
                        output_final_state=False, residual_grad_scale=0.1,
                        return_residual=False, next_center=None):
    if len(previous_routes) != len(cross_weights) or len(previous_routes) > 3:
        raise ValueError("expected zero to three matching previous routes/cross weights")
    empty = q.new_empty(0)
    prevs = list(previous_routes) + [empty] * (3 - len(previous_routes))
    crosses = list(cross_weights) + [empty] * (3 - len(cross_weights))
    center_arg = next_center if next_center is not None else empty
    result = FusedTwoStageGDNFunction.apply(
        q.contiguous(), key.contiguous(), slot.contiguous(), value.contiguous(),
        g_i.contiguous(), beta_i.contiguous(), g_o.contiguous(), beta_o.contiguous(), h0_i, h0_o,
        up_w, down_w, wrs_w, wqs_w,
        prevs[0], crosses[0], prevs[1], crosses[1], prevs[2], crosses[2], center_arg,
        len(previous_routes), float(temperature), float(residual_scale),
        float(query_scale), float(cross_grad_scale),
        float(route_parameter_grad_scale), bool(output_final_state),
        float(residual_grad_scale), bool(return_residual), next_center is not None)
    if next_center is not None:
        return result
    return result[:6] if return_residual else result[:4]


__all__ = ["fused_two_stage_gdn", "FusedTwoStageGDNFunction", "fused_two_stage_output_only"]
