"""FLA chunk output with fused inter-level residual writes.

The outer GDN output tile is still resident in registers when the original
key/value sequences are read.  Writing ``key - out`` and ``value - out`` here
avoids materializing and then re-reading ``out`` in two pointwise kernels.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from fla.ops.utils.op import exp
from fla.utils import check_shared_mem


@triton.heuristics({"USE_G": lambda args: args["g"] is not None})
@triton.autotune(
    configs=[
        triton.Config({"BK": 128, "BV": 128}, num_warps=8, num_stages=3),
        triton.Config({"BK": 64, "BV": 64}, num_warps=4, num_stages=3),
        triton.Config({"BK": 32, "BV": 32}, num_warps=2, num_stages=3),
    ] if check_shared_mem() else [
        triton.Config({"BK": 64, "BV": 64}, num_warps=4, num_stages=3),
        triton.Config({"BK": 32, "BV": 32}, num_warps=2, num_stages=3),
    ],
    key=["H", "K", "V", "BT"],
)
@triton.jit(do_not_specialize=["T"])
def chunk_fwd_kernel_o_residual(
    q, k, v, h, g, residual_key, residual_value,
    o, key_residual, value_residual,
    scale, T,
    H: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    BT: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
    USE_G: tl.constexpr,
):
    i_v, i_t, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_b, i_h = i_bh // H, i_bh % H
    nt = tl.cdiv(T, BT)
    bos = i_b * T
    i_tg = i_b * nt + i_t

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    v += (bos * H + i_h) * V
    residual_key += (bos * H + i_h) * V
    residual_value += (bos * H + i_h) * V
    o += (bos * H + i_h) * V
    key_residual += (bos * H + i_h) * V
    value_residual += (bos * H + i_h) * V
    h += (i_tg * H + i_h).to(tl.int64) * K * V

    b_o = tl.zeros((BT, BV), tl.float32)
    b_a = tl.zeros((BT, BT), tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        p_q = tl.make_block_ptr(
            q, (T, K), (H * K, 1), (i_t * BT, i_k * BK),
            (BT, BK), (1, 0))
        p_k = tl.make_block_ptr(
            k, (K, T), (1, H * K), (i_k * BK, i_t * BT),
            (BK, BT), (0, 1))
        p_h = tl.make_block_ptr(
            h, (K, V), (V, 1), (i_k * BK, i_v * BV),
            (BK, BV), (1, 0))
        b_q = tl.load(p_q, boundary_check=(0, 1))
        b_k = tl.load(p_k, boundary_check=(0, 1))
        b_h = tl.load(p_h, boundary_check=(0, 1))
        b_o += tl.dot(b_q, b_h)
        b_a += tl.dot(b_q, b_k)

    if USE_G:
        g += bos * H + i_h
        p_g = tl.make_block_ptr(g, (T,), (H,), (i_t * BT,), (BT,), (0,))
        b_g = tl.load(p_g, boundary_check=(0,))
        b_o *= exp(b_g)[:, None]
        b_a *= exp(b_g[:, None] - b_g[None, :])

    ot = i_t * BT + tl.arange(0, BT)
    mt = ot < T
    ma = (ot[:, None] >= ot[None, :]) & mt[:, None] & mt[None, :]
    b_a = tl.where(ma, b_a, 0.0)

    p_v = tl.make_block_ptr(
        v, (T, V), (H * V, 1), (i_t * BT, i_v * BV),
        (BT, BV), (1, 0))
    p_o = tl.make_block_ptr(
        o, (T, V), (H * V, 1), (i_t * BT, i_v * BV),
        (BT, BV), (1, 0))
    p_rk = tl.make_block_ptr(
        residual_key, (T, V), (H * V, 1), (i_t * BT, i_v * BV),
        (BT, BV), (1, 0))
    p_rv = tl.make_block_ptr(
        residual_value, (T, V), (H * V, 1), (i_t * BT, i_v * BV),
        (BT, BV), (1, 0))
    p_kr = tl.make_block_ptr(
        key_residual, (T, V), (H * V, 1), (i_t * BT, i_v * BV),
        (BT, BV), (1, 0))
    p_vr = tl.make_block_ptr(
        value_residual, (T, V), (H * V, 1), (i_t * BT, i_v * BV),
        (BT, BV), (1, 0))

    b_v = tl.load(p_v, boundary_check=(0, 1))
    b_o = b_o * scale + tl.dot(b_a.to(b_v.dtype), b_v) * scale
    b_rk = tl.load(p_rk, boundary_check=(0, 1)).to(tl.float32)
    b_rv = tl.load(p_rv, boundary_check=(0, 1)).to(tl.float32)
    # Preserve the original materialized-output numerical boundary while
    # keeping the rounded value in registers for both residual writes.
    b_o_store = b_o.to(p_o.dtype.element_ty)
    b_o_rounded = b_o_store.to(tl.float32)
    tl.store(p_o, b_o_store, boundary_check=(0, 1))
    tl.store(p_kr, (b_rk - b_o_rounded).to(p_kr.dtype.element_ty), boundary_check=(0, 1))
    tl.store(p_vr, (b_rv - b_o_rounded).to(p_vr.dtype.element_ty), boundary_check=(0, 1))


def chunk_fwd_o_residual(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h: torch.Tensor,
    residual_key: torch.Tensor,
    residual_value: torch.Tensor,
    g: Optional[torch.Tensor] = None,
    scale: float = 1.0,
    chunk_size: int = 64,
):
    b, t, heads, dim_k = q.shape
    dim_v = v.shape[-1]
    if residual_key.shape != v.shape or residual_value.shape != v.shape:
        raise ValueError("residual key/value must have the outer value shape")
    bt = min(chunk_size, max(16, triton.next_power_of_2(t)))
    nt = triton.cdiv(t, bt)
    out = torch.empty_like(v)
    key_residual = torch.empty_like(residual_key)
    value_residual = torch.empty_like(residual_value)

    def grid(meta):
        return (triton.cdiv(dim_v, meta["BV"]), nt, b * heads)

    chunk_fwd_kernel_o_residual[grid](
        q, k, v, h, g, residual_key, residual_value,
        out, key_residual, value_residual,
        scale=float(scale), T=t, H=heads, K=dim_k, V=dim_v, BT=bt)
    return out, key_residual, value_residual


__all__ = ["chunk_fwd_o_residual"]
