"""Tiled Has-Q bridge for 8/16-level GDN with M up to 512.

Unlike the original four-level specialization, previous routes and their
cross projections are represented by a leading level dimension.  One Triton
program tiles both rows and output slots and loops over 0..7 or 0..15 previous
levels at compile time.  This keeps register use bounded for M=128/256/512.
"""

from __future__ import annotations

from typing import Sequence

import torch
import triton
import triton.language as tl

from fused_hasq_bridge import (
    _gelu_bwd_pointwise_kernel,
    _linear_down_residual_tiled_fwd_kernel,
    _linear_gelu_tiled_fwd_kernel,
    _linear_input_grad_tiled,
    _outer_hasq_tiled_fwd_kernel,
    _softmax_rows_bwd_kernel,
    _softmax_rows_fwd_kernel,
    _triton_weight_grad,
)


@triton.jit
def _cross_routes_levels_fwd_kernel(
    base, previous, cross_weights, route, factors,
    N: tl.constexpr, M: tl.constexpr, NPREV: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    STORE_FACTORS: tl.constexpr,
):
    im, io = tl.program_id(0), tl.program_id(1)
    on = im * BM + tl.arange(0, BM)
    om = io * BN + tl.arange(0, BN)
    ok = tl.arange(0, BK)
    out_mask = (on[:, None] < N) & (om[None, :] < M)
    out = tl.load(
        base + on[:, None] * M + om[None, :],
        mask=out_mask, other=0.0,
    ).to(tl.float32)
    product = tl.full((BM, BN), 1.0, tl.float32)
    for level in range(0, NPREV):
        z = tl.zeros((BM, BN), tl.float32)
        for k0 in range(0, M, BK):
            pv = tl.load(
                previous + level * N * M + on[:, None] * M + k0 + ok[None, :],
                mask=(on[:, None] < N) & (k0 + ok[None, :] < M),
                other=0.0,
            )
            cw = tl.load(
                cross_weights + level * M * M + om[None, :] * M + k0 + ok[:, None],
                mask=(om[None, :] < M) & (k0 + ok[:, None] < M),
                other=0.0,
            )
            z += tl.dot(pv, cw, allow_tf32=False)
        factor = 2.0 * tl.sigmoid(z)
        product *= factor
        if STORE_FACTORS:
            tl.store(
                factors + level * N * M + on[:, None] * M + om[None, :],
                factor, mask=out_mask,
            )
    tl.store(
        route + on[:, None] * M + om[None, :],
        out * product, mask=out_mask,
    )


@triton.jit
def _cross_routes_levels_bwd_pointwise_kernel(
    base, factors, dmixed, dbase, ddown_y, dz,
    NE: tl.constexpr, NPREV: tl.constexpr,
    residual_scale: tl.constexpr, BLOCK: tl.constexpr,
):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < NE
    b = tl.load(base + off, mask=mask, other=0.0).to(tl.float32)
    dm = tl.load(dmixed + off, mask=mask, other=0.0).to(tl.float32)
    product = tl.full((BLOCK,), 1.0, tl.float32)
    for level in range(0, NPREV):
        factor = tl.load(
            factors + level * NE + off, mask=mask, other=1.0
        ).to(tl.float32)
        product *= factor
    db = dm * product
    tl.store(dbase + off, db, mask=mask)
    tl.store(ddown_y + off, db * residual_scale, mask=mask)
    for level in range(0, NPREV):
        factor = tl.load(
            factors + level * NE + off, mask=mask, other=1.0
        ).to(tl.float32)
        sigmoid = 0.5 * factor
        # 2*sigmoid is strictly positive.  The clamp only guards underflow in
        # BF16 for deliberately adversarial correctness tests.
        product_without = product / tl.maximum(factor, 1.0e-12)
        value = (
            dm * b * product_without
            * (2.0 * sigmoid * (1.0 - sigmoid))
        )
        tl.store(dz + level * NE + off, value, mask=mask)


def _tile_config(m: int):
    # tl.dot reaches the A100 tensor-core path efficiently only once the row
    # tile is at least 16.  Reducing BM for M=256/512 looked register-friendly
    # but made each cross projection a collection of tiny SIMT-like GEMMs.
    return (16, 64, 32, 8) if m >= 512 else (16, 32, 32, 4)


def _softmax_rows_per_program(m: int):
    return max(1, min(8, 512 // m))


def _levels_forward(
    inner, q, up_w, down_w, wrs_w, wqs_w,
    previous, cross_weights, *, nprev, temperature,
    residual_scale, query_scale,
):
    n, m = inner.shape
    d, mh = q.shape[1], 2 * m
    p = torch.empty_like(inner)
    pre = inner.new_empty((n, mh))
    hidden = inner.new_empty((n, mh))
    base = torch.empty_like(inner)
    route = torch.empty_like(inner)
    outer = torch.empty_like(inner)
    br = _softmax_rows_per_program(m)
    _softmax_rows_fwd_kernel[(triton.cdiv(n, br),)](
        inner, p, N=n, M=m, BR=br,
        temperature=temperature, num_warps=4,
    )
    _linear_gelu_tiled_fwd_kernel[
        (triton.cdiv(n, 64), triton.cdiv(mh, 64))
    ](
        p, up_w, pre, hidden, N=n, K=m, O=mh,
        BM=64, BN=64, BK=32, num_warps=4,
    )
    _linear_down_residual_tiled_fwd_kernel[
        (triton.cdiv(n, 64), triton.cdiv(m, 64))
    ](
        hidden, down_w, p, base, N=n, M=m, MH=mh,
        BM=64, BN=64, BK=32, residual_scale=residual_scale,
        num_warps=4,
    )
    bm, bn, bk, nw = _tile_config(m)
    empty = inner.new_empty(0)
    _cross_routes_levels_fwd_kernel[
        (triton.cdiv(n, bm), triton.cdiv(m, bn))
    ](
        base, previous, cross_weights, route, empty,
        N=n, M=m, NPREV=nprev, BM=bm, BN=bn, BK=bk,
        STORE_FACTORS=False, num_warps=nw,
    )
    _outer_hasq_tiled_fwd_kernel[
        (triton.cdiv(n, 64), triton.cdiv(m, 64))
    ](
        route, q, wrs_w, wqs_w, outer,
        N=n, M=m, D=d, BM=64, BN=64, BK=32,
        query_scale=query_scale, num_warps=4,
    )
    return route, outer


def _levels_backward(
    inner, q, up_w, down_w, wrs_w, wqs_w,
    previous, cross_weights, route, droute, douter, *,
    nprev, temperature, residual_scale, query_scale,
    cross_grad_scale, route_parameter_grad_scale,
):
    n, m = inner.shape
    d, mh = q.shape[1], 2 * m
    p = torch.empty_like(inner)
    pre = inner.new_empty((n, mh))
    hidden = inner.new_empty((n, mh))
    base = torch.empty_like(inner)
    route_recomputed = torch.empty_like(inner)
    factors = inner.new_empty((nprev, n, m))
    br = _softmax_rows_per_program(m)
    _softmax_rows_fwd_kernel[(triton.cdiv(n, br),)](
        inner, p, N=n, M=m, BR=br,
        temperature=temperature, num_warps=4,
    )
    _linear_gelu_tiled_fwd_kernel[
        (triton.cdiv(n, 64), triton.cdiv(mh, 64))
    ](
        p, up_w, pre, hidden, N=n, K=m, O=mh,
        BM=64, BN=64, BK=32, num_warps=4,
    )
    _linear_down_residual_tiled_fwd_kernel[
        (triton.cdiv(n, 64), triton.cdiv(m, 64))
    ](
        hidden, down_w, p, base, N=n, M=m, MH=mh,
        BM=64, BN=64, BK=32, residual_scale=residual_scale,
        num_warps=4,
    )
    bm, bn, bk, nw = _tile_config(m)
    _cross_routes_levels_fwd_kernel[
        (triton.cdiv(n, bm), triton.cdiv(m, bn))
    ](
        base, previous, cross_weights, route_recomputed, factors,
        N=n, M=m, NPREV=nprev, BM=bm, BN=bn, BK=bk,
        STORE_FACTORS=True, num_warps=nw,
    )

    dmixed = _linear_input_grad_tiled(douter, wrs_w, add=droute)
    dq = _linear_input_grad_tiled(douter, wqs_w, scale=query_scale)
    dbase = torch.empty_like(inner)
    ddown_y = torch.empty_like(inner)
    dz = inner.new_empty((nprev, n, m))
    ne = n * m
    _cross_routes_levels_bwd_pointwise_kernel[(triton.cdiv(ne, 256),)](
        base, factors, dmixed, dbase, ddown_y, dz,
        NE=ne, NPREV=nprev, residual_scale=residual_scale,
        BLOCK=256, num_warps=4,
    )

    dprevious = []
    dcross = []
    for level in range(nprev):
        dprevious.append(_linear_input_grad_tiled(
            dz[level], cross_weights[level], scale=cross_grad_scale))
        dcross.append(_triton_weight_grad(
            dz[level], previous[level], cross_weights[level]))
    if nprev:
        dprevious = torch.stack(dprevious, dim=0)
        dcross = torch.stack(dcross, dim=0)
    else:
        dprevious = torch.empty_like(previous)
        dcross = torch.empty_like(cross_weights)

    dhidden = _linear_input_grad_tiled(ddown_y, down_w)
    dup_y = torch.empty_like(hidden)
    neh = n * mh
    _gelu_bwd_pointwise_kernel[(triton.cdiv(neh, 256),)](
        pre, dhidden, dup_y, n_elements=neh,
        BLOCK=256, num_warps=4,
    )
    dp = _linear_input_grad_tiled(dup_y, up_w, add=dbase)
    dinner = torch.empty_like(inner)
    _softmax_rows_bwd_kernel[(triton.cdiv(n, br),)](
        p, dp, dinner, N=n, M=m, BR=br,
        temperature=temperature, num_warps=4,
    )
    dup = _triton_weight_grad(dup_y, p, up_w)
    ddown = _triton_weight_grad(ddown_y, hidden, down_w)
    dwrs = _triton_weight_grad(
        douter, route, wrs_w,
        grad_scale=route_parameter_grad_scale,
    )
    dwqs = _triton_weight_grad(
        douter, q, wqs_w, x_scale=query_scale,
    )
    return (
        dinner, dq, dup, ddown, dwrs, dwqs,
        dprevious, dcross,
    )


class FusedHasQBridgeLevelsFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, inner, q, up_w, down_w, wrs_w, wqs_w,
        previous_stack, cross_stack, nprev: int, max_levels: int,
        temperature: float, residual_scale: float, query_scale: float,
        cross_grad_scale: float, route_parameter_grad_scale: float,
    ):
        shape = inner.shape
        if inner.shape[:-1] != q.shape[:-1]:
            raise ValueError("inner and q must share [B,T,H]")
        m, d = inner.shape[-1], q.shape[-1]
        if m not in (64, 128, 256, 512):
            raise ValueError("multilevel fused bridge supports M=64/128/256/512")
        if d > 256 or (d & (d - 1)):
            raise ValueError("multilevel fused bridge requires power-of-two D<=256")
        if not 0 <= nprev < max_levels or max_levels not in (8, 16):
            raise ValueError("invalid previous-route count for fused 8/16-level bridge")
        inner2 = inner.contiguous().view(-1, m)
        q2 = q.contiguous().view(-1, d)
        n = inner2.shape[0]
        previous2 = previous_stack.contiguous().view(nprev, n, m)
        cross2 = cross_stack.contiguous().view(nprev, m, m)
        route2, outer2 = _levels_forward(
            inner2, q2, up_w, down_w, wrs_w, wqs_w,
            previous2, cross2, nprev=nprev,
            temperature=float(temperature),
            residual_scale=float(residual_scale),
            query_scale=float(query_scale),
        )
        ctx.save_for_backward(
            inner2, q2, up_w, down_w, wrs_w, wqs_w,
            previous2, cross2, route2,
        )
        ctx.shape = shape
        ctx.previous_shape = previous_stack.shape
        ctx.cross_shape = cross_stack.shape
        ctx.nprev = int(nprev)
        ctx.temperature = float(temperature)
        ctx.residual_scale = float(residual_scale)
        ctx.query_scale = float(query_scale)
        ctx.cross_grad_scale = float(cross_grad_scale)
        ctx.route_parameter_grad_scale = float(route_parameter_grad_scale)
        return route2.view(shape), outer2.view(shape)

    @staticmethod
    def backward(ctx, droute, douter):
        (
            inner, q, up_w, down_w, wrs_w, wqs_w,
            previous, cross_weights, route,
        ) = ctx.saved_tensors
        n, m = inner.shape
        d = q.shape[1]
        droute2 = (
            torch.zeros_like(inner) if droute is None
            else droute.contiguous().view(n, m)
        )
        douter2 = douter.contiguous().view(n, m)
        grads = _levels_backward(
            inner, q, up_w, down_w, wrs_w, wqs_w,
            previous, cross_weights, route, droute2, douter2,
            nprev=ctx.nprev, temperature=ctx.temperature,
            residual_scale=ctx.residual_scale,
            query_scale=ctx.query_scale,
            cross_grad_scale=ctx.cross_grad_scale,
            route_parameter_grad_scale=ctx.route_parameter_grad_scale,
        )
        dinner, dq, dup, ddown, dwrs, dwqs, dprevious, dcross = grads
        shape = ctx.shape
        return (
            dinner.view(shape), dq.view(*shape[:-1], d),
            dup, ddown, dwrs, dwqs,
            dprevious.view(ctx.previous_shape), dcross.view(ctx.cross_shape),
            None, None, None, None, None, None, None,
        )


def _fused_hasq_bridge_levels(
    inner: torch.Tensor,
    q: torch.Tensor,
    up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    wrs_weight: torch.Tensor,
    wqs_weight: torch.Tensor,
    previous: Sequence[torch.Tensor],
    cross_weights: Sequence[torch.Tensor],
    *,
    max_levels: int,
    temperature: float = 1.0,
    residual_scale: float = 0.01,
    query_scale: float = 1.0 / 16.0,
    cross_grad_scale: float = 0.1,
    route_parameter_grad_scale: float = 0.1,
):
    if len(previous) != len(cross_weights) or len(previous) >= max_levels:
        raise ValueError(
            f"fused {max_levels}-level bridge accepts 0..{max_levels - 1} previous routes")
    m = inner.shape[-1]
    # ZeRO-3 may materialize trainable module weights as FP32 even when the
    # activation path is BF16. Triton tensor-core dot requires matching input
    # dtypes; casting here keeps FP32 accumulation inside the kernels and lets
    # autograd cast the returned parameter gradients back to their owners.
    compute_dtype = inner.dtype
    up_weight = up_weight.to(dtype=compute_dtype)
    down_weight = down_weight.to(dtype=compute_dtype)
    wrs_weight = wrs_weight.to(dtype=compute_dtype)
    wqs_weight = wqs_weight.to(dtype=compute_dtype)
    if previous:
        if any(item.shape != inner.shape for item in previous):
            raise ValueError("all previous routes must match inner shape")
        if any(weight.shape != (m, m) for weight in cross_weights):
            raise ValueError("all cross weights must be [M,M]")
        previous_stack = torch.stack(tuple(previous), dim=0)
        cross_stack = torch.stack(
            tuple(weight.to(dtype=compute_dtype) for weight in cross_weights),
            dim=0,
        )
    else:
        previous_stack = inner.new_empty((0, *inner.shape))
        cross_stack = up_weight.new_empty((0, m, m))
    return FusedHasQBridgeLevelsFunction.apply(
        inner, q, up_weight, down_weight, wrs_weight, wqs_weight,
        previous_stack, cross_stack, len(previous), max_levels,
        temperature, residual_scale, query_scale,
        cross_grad_scale, route_parameter_grad_scale,
    )


def fused_hasq_bridge8(*args, **kwargs):
    return _fused_hasq_bridge_levels(*args, max_levels=8, **kwargs)


def fused_hasq_bridge16(*args, **kwargs):
    return _fused_hasq_bridge_levels(*args, max_levels=16, **kwargs)


__all__ = [
    "fused_hasq_bridge8",
    "fused_hasq_bridge16",
    "FusedHasQBridgeLevelsFunction",
]
