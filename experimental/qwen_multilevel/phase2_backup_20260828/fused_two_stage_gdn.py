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
    chunk_fwd_o,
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
from fused_hasq_bridge import (
    fused_hasq_bridge,
    _fused_hasq_bridge_tiled_backward,
    _fused_hasq_bridge_tiled_forward,
)


_STAGE_STREAMS = {}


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
    ).to(tl.float32)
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
    up = tl.load(up_w + oh[:, None] * M + om[None, :]).to(tl.float32)
    hidden = _gelu_exact(tl.dot(p, tl.trans(up), allow_tf32=False))
    down = tl.load(down_w + om[:, None] * (2 * M) + oh[None, :]).to(tl.float32)
    base = p + RESIDUAL_SCALE * tl.dot(hidden, tl.trans(down), allow_tf32=False)

    product = tl.full((BR, M), 1.0, tl.float32)
    flat_r = ((i_b * T + rt[:, None]) * H + i_h) * M + om[None, :]
    if NPREV >= 1:
        pv0 = tl.load(prev0 + flat_r, mask=md_r[:, None], other=0.0).to(tl.float32)
        cw0 = tl.load(cross0_w + om[:, None] * M + om[None, :]).to(tl.float32)
        product *= 2.0 * tl.sigmoid(tl.dot(pv0, tl.trans(cw0), allow_tf32=False))
    if NPREV >= 2:
        pv1 = tl.load(prev1 + flat_r, mask=md_r[:, None], other=0.0).to(tl.float32)
        cw1 = tl.load(cross1_w + om[:, None] * M + om[None, :]).to(tl.float32)
        product *= 2.0 * tl.sigmoid(tl.dot(pv1, tl.trans(cw1), allow_tf32=False))
    if NPREV >= 3:
        pv2 = tl.load(prev2 + flat_r, mask=md_r[:, None], other=0.0).to(tl.float32)
        cw2 = tl.load(cross2_w + om[:, None] * M + om[None, :]).to(tl.float32)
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
    prev0, prev1, prev2,
    up_w, down_w, cross0_w, cross1_w, cross2_w, wrs_w, wqs_w,
    route_out, out,
    T: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
    K: tl.constexpr, M: tl.constexpr, BT: tl.constexpr,
    BR: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
    NPREV: tl.constexpr, TEMPERATURE: tl.constexpr,
    RESIDUAL_SCALE: tl.constexpr, QUERY_SCALE: tl.constexpr,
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
    ).to(tl.float32)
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

    xs = inner / TEMPERATURE
    xs -= tl.max(xs, axis=1)[:, None]
    ex = tl.exp(xs)
    p = ex / tl.sum(ex, axis=1)[:, None]

    oh = tl.arange(0, 2 * M)
    up = tl.load(up_w + oh[:, None] * M + om[None, :]).to(tl.float32)
    hidden = _gelu_exact(tl.dot(p, tl.trans(up), allow_tf32=False))
    down = tl.load(down_w + om[:, None] * (2 * M) + oh[None, :]).to(tl.float32)
    base = p + RESIDUAL_SCALE * tl.dot(hidden, tl.trans(down), allow_tf32=False)

    product = tl.full((BR, M), 1.0, tl.float32)
    flat_r = ((i_b * T + rt[:, None]) * H + i_h) * M + om[None, :]
    if NPREV >= 1:
        pv0 = tl.load(prev0 + flat_r, mask=md_r[:, None], other=0.0).to(tl.float32)
        cw0 = tl.load(cross0_w + om[:, None] * M + om[None, :]).to(tl.float32)
        product *= 2.0 * tl.sigmoid(tl.dot(pv0, tl.trans(cw0), allow_tf32=False))
    if NPREV >= 2:
        pv1 = tl.load(prev1 + flat_r, mask=md_r[:, None], other=0.0).to(tl.float32)
        cw1 = tl.load(cross1_w + om[:, None] * M + om[None, :]).to(tl.float32)
        product *= 2.0 * tl.sigmoid(tl.dot(pv1, tl.trans(cw1), allow_tf32=False))
    if NPREV >= 3:
        pv2 = tl.load(prev2 + flat_r, mask=md_r[:, None], other=0.0).to(tl.float32)
        cw2 = tl.load(cross2_w + om[:, None] * M + om[None, :]).to(tl.float32)
        product *= 2.0 * tl.sigmoid(tl.dot(pv2, tl.trans(cw2), allow_tf32=False))
    route = base * product

    if i_v == 0:
        tl.store(route_out + flat_r, route, mask=md_r[:, None])

    wrs = tl.load(wrs_w + om[:, None] * M + om[None, :]).to(tl.float32)
    wqs = tl.load(wqs_w + om[:, None] * D + tl.arange(0, D)[None, :]).to(tl.float32)
    oq = tl.dot(route, tl.trans(wrs), allow_tf32=False)
    oq += QUERY_SCALE * tl.dot(qfull, tl.trans(wqs), allow_tf32=False)
    # Match the former bridge output boundary before outer-query L2 norm.
    oq = oq.to(tl.bfloat16).to(tl.float32)
    oq *= tl.rsqrt(tl.sum(oq * oq, axis=1) + 1e-6)[:, None]
    oq = oq.to(tl.bfloat16)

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
    tl.store(
        out + ((i_b * T + rt[:, None]) * H + i_h) * D + od[None, :],
        outer, mask=md_r[:, None] & (od[None, :] < D),
    )


def _prepare_inner(keyn, slot, g, beta, h0, output_final_state):
    G = chunk_local_cumsum(g, chunk_size=64)
    eG = G.exp().unsqueeze(-1)
    slot_scaled = (slot.float() / eG).to(slot.dtype)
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


class FusedTwoStageGDNFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, key, slot, value, g_i, beta_i, g_o, beta_o,
                h0_i, h0_o, up_w, down_w, wrs_w, wqs_w,
                prev0, cross0, prev1, cross1, prev2, cross2,
                nprev, temperature, residual_scale, query_scale,
                cross_grad_scale, route_parameter_grad_scale,
                output_final_state):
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
            eGi = Gi.exp().unsqueeze(-1)
            inner_scaled = chunk_fwd_o(
                q=qn, k=keyn, v=vi, h=hi, g=None,
                scale=1.0, cu_seqlens=None)
            inner = (inner_scaled.float() * eGi).to(slot.dtype)
            route, outer_q = fused_hasq_bridge(
                inner, q, up_w, down_w, wrs_w, wqs_w,
                prevs[:int(nprev)], crosses[:int(nprev)],
                temperature=float(temperature),
                residual_scale=float(residual_scale),
                query_scale=float(query_scale),
                cross_grad_scale=float(cross_grad_scale),
                route_parameter_grad_scale=float(route_parameter_grad_scale))
            outer_qn, outer_q_rstd = l2norm_fwd(outer_q)
        current.wait_stream(inner_stream)
        current.wait_stream(outer_stream)
        out = chunk_fwd_o(
            q=outer_qn, k=slotn, v=vo, h=ho, g=Go,
            scale=1.0, cu_seqlens=None)

        h0i_saved = h0_i if h0_i is not None else q.new_empty(0)
        h0o_saved = h0_o if h0_o is not None else q.new_empty(0)
        ctx.save_for_backward(
            q, qn, q_rstd, keyn, key_rstd, slot, slotn, slot_rstd, value,
            inner, outer_qn, outer_q_rstd,
            Gi, Ai, Go, Ao, beta_i, beta_o, h0i_saved, h0o_saved,
            up_w, down_w, wrs_w, wqs_w, *prevs, *crosses, route)
        ctx.has_h0i = h0_i is not None
        ctx.has_h0o = h0_o is not None
        ctx.nprev = int(nprev)
        ctx.temperature = float(temperature)
        ctx.residual_scale = float(residual_scale)
        ctx.query_scale = float(query_scale)
        ctx.cross_grad_scale = float(cross_grad_scale)
        ctx.route_parameter_grad_scale = float(route_parameter_grad_scale)
        return out, route, hti if output_final_state else None, hto if output_final_state else None

    @staticmethod
    def backward(ctx, dout, droute, dhti, dhto):
        (q, qn, q_rstd, keyn, key_rstd, slot, slotn, slot_rstd, value,
         inner, outer_qn, outer_q_rstd,
         Gi, Ai, Go, Ao, beta_i, beta_o, h0i_saved, h0o_saved,
         up_w, down_w, wrs_w, wqs_w,
         prev0, prev1, prev2, cross0, cross1, cross2, route) = ctx.saved_tensors
        h0i = h0i_saved if ctx.has_h0i else None
        h0o = h0o_saved if ctx.has_h0o else None
        prevs, crosses = [prev0, prev1, prev2], [cross0, cross1, cross2]
        # Gradients arriving from the fused inter-level residual kernel are not
        # guaranteed to preserve the [B,T,H,D] contiguous layout.  The raw FLA
        # backward entry points below consume pointer-linear tensors.
        dout = dout.contiguous()
        if droute is not None:
            droute = droute.contiguous()
        if dhti is not None:
            dhti = dhti.contiguous()
        if dhto is not None:
            dhto = dhto.contiguous()

        eGi = Gi.exp().unsqueeze(-1)
        slot_scaled = (slot.float() / eGi).to(slot.dtype)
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
        dslot_outer = l2norm_bwd(slotn, slot_rstd, dslot_outer_n)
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

        dinner_scaled = (dinner.float() * eGi).to(dinner.dtype)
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
        dkeyn.add_(dkey2)
        dGi = dGi_boundary + (dinner.float() * inner.float()).sum(dim=-1)
        dGi.add_(-(dslot_scaled.float() * slot_scaled.float()).sum(dim=-1))
        dg_i = chunk_local_cumsum(dGi, chunk_size=64, reverse=True).to(Gi.dtype)
        dslot_inner = (dslot_scaled.float() / eGi).to(slot.dtype)
        dq_inner = l2norm_bwd(qn, q_rstd, dqn)
        dkey = l2norm_bwd(keyn, key_rstd, dkeyn)

        dq = dq_inner + dq_direct.view_as(q)
        dslot = dslot_inner + dslot_outer
        dprev_shaped = [
            dprevs[i].view_as(route) if i < ctx.nprev else None for i in range(3)]
        return (
            dq, dkey, dslot, dvalue, dg_i, dbeta_i.to(beta_i.dtype),
            dg_o, dbeta_o.to(beta_o.dtype), dh0i, dh0o,
            dup, ddown, dwrs, dwqs,
            dprev_shaped[0], dcrosses[0], dprev_shaped[1], dcrosses[1],
            dprev_shaped[2], dcrosses[2],
            None, None, None, None, None, None, None)


def fused_two_stage_gdn(q, key, slot, value, g_i, beta_i, g_o, beta_o,
                        h0_i, h0_o, up_w, down_w, wrs_w, wqs_w,
                        previous_routes, cross_weights, *, temperature=1.0,
                        residual_scale=0.01, query_scale=1.0 / 16.0,
                        cross_grad_scale=0.1, route_parameter_grad_scale=0.1,
                        output_final_state=False):
    if len(previous_routes) != len(cross_weights) or len(previous_routes) > 3:
        raise ValueError("expected zero to three matching previous routes/cross weights")
    empty = q.new_empty(0)
    prevs = list(previous_routes) + [empty] * (3 - len(previous_routes))
    crosses = list(cross_weights) + [empty] * (3 - len(cross_weights))
    return FusedTwoStageGDNFunction.apply(
        q.contiguous(), key.contiguous(), slot.contiguous(), value.contiguous(),
        g_i.contiguous(), beta_i.contiguous(), g_o.contiguous(), beta_o.contiguous(), h0_i, h0_o,
        up_w, down_w, wrs_w, wqs_w,
        prevs[0], crosses[0], prevs[1], crosses[1], prevs[2], crosses[2],
        len(previous_routes), float(temperature), float(residual_scale),
        float(query_scale), float(cross_grad_scale),
        float(route_parameter_grad_scale), bool(output_final_state))


__all__ = ["fused_two_stage_gdn", "FusedTwoStageGDNFunction"]
