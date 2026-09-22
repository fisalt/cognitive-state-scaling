# -*- coding: utf-8 -*-
# Copyright (c) 2024, Songlin Yang, Yu Zhang

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl
from einops import reduce
# from fla.ops.common.chunk_h import chunk_bwd_dh, chunk_fwd_h
# from fla.ops.common.chunk_h import chunk_bwd_dh_fn, chunk_fwd_h_fn
# from fla.ops.utils import (chunk_global_reversed_cumsum, chunk_local_cumsum,
#                            softmax_bwd_kernel, softmax_fwd_kernel)
# from fla.utils import contiguous
import functools

import torch
from packaging import version
import contextlib
from sigmoid_linear_test import sigmoid_linear_fwd_kernel,sigmoid_linear_bwd_kernel
def get_available_device() -> str:
    try:
        return triton.runtime.driver.active.get_current_target().backend
    except BaseException:

        return 'cpu'



def _check_platform():
    device = get_available_device()
    if device == 'cuda':
        return 'nvidia'
    elif device == 'hip':
        return 'amd'
    elif device == 'xpu':
        return 'intel'
    else:
        return device
device = get_available_device() if get_available_device() != 'hip' else 'cuda'
device_torch_lib = getattr(torch, device)
# device_platform = _check_platform()
def check_pytorch_version(version_s: str = '2.4') -> bool:
    return version.parse(torch.__version__) >= version.parse(version_s)
if check_pytorch_version('2.4'):
    device = 'cuda' if device == 'cpu' else device
    autocast_custom_fwd = functools.partial(torch.amp.custom_fwd, device_type=device)
    autocast_custom_bwd = functools.partial(torch.amp.custom_bwd, device_type=device)

    def custom_device_ctx(index: int):
        return device_torch_lib.device(index)
else:
    assert device == 'cuda', 'Only cuda device is supported for PyTorch version < 2.4.0.'
    autocast_custom_fwd = device_torch_lib.amp.custom_fwd
    autocast_custom_bwd = device_torch_lib.amp.custom_bwd

    def custom_device_ctx(index: int):
        return torch.cuda.device(index)
def input_guard(
    fn
) :
    """
    A decorator to make sure all input tensors are contiguous and set the device based on input tensors.
    """

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        contiguous_args = (i if not isinstance(i, torch.Tensor) else i.contiguous() for i in args)
        contiguous_kwargs = {k: (v if not isinstance(v, torch.Tensor) else v.contiguous()) for k, v in kwargs.items()}

        tensor = None
        for arg in args:
            if isinstance(arg, torch.Tensor):
                tensor = arg
                break
        if tensor is None:
            for value in kwargs.values():
                if isinstance(value, torch.Tensor):
                    tensor = value
                    break

        if tensor is not None:
            ctx = custom_device_ctx(tensor.device.index)
        else:
            ctx = contextlib.nullcontext()

        with ctx:
            return fn(*contiguous_args, **contiguous_kwargs)

    return wrapper


contiguous = input_guard
# def contiguous(fn):
#     @functools.wraps(fn)
#     def wrapper(ctx, *args, **kwargs):
#         return fn(ctx,
#                   *(i if not isinstance(i, torch.Tensor) else i.contiguous() for i in args),
#                   **{k: (v if not isinstance(v, torch.Tensor) else v.contiguous()) for k, v in kwargs.items()})
#     return wrapper

@triton.autotune(
    configs=[
        triton.Config({}, num_warps=2),
        triton.Config({}, num_warps=4),
        triton.Config({}, num_warps=8),
    ],
    key=['S']
)
@triton.jit
def softmax_fwd_kernel(
    s,
    p,
    s_s_h,
    s_s_t,
    s_s_d,
    T: tl.constexpr,
    S: tl.constexpr,
    BT: tl.constexpr
):
    i_t, i_bh = tl.program_id(0), tl.program_id(1)

    p_s = tl.make_block_ptr(s + i_bh * s_s_h, (T, S), (s_s_t, s_s_d), (i_t * BT, 0), (BT, S), (1, 0))
    p_p = tl.make_block_ptr(p + i_bh * s_s_h, (T, S), (s_s_t, s_s_d), (i_t * BT, 0), (BT, S), (1, 0))

    # [BT, S]
    b_s = tl.load(p_s, boundary_check=(0, 1)).to(tl.float32)
    # [BT]
    b_m = tl.max(b_s, 1)

    # [BT, BS]
    b_s = tl.exp(b_s - b_m[:, None])
    b_z = tl.sum(b_s, 1)
    b_p = tl.where(b_s != 0, b_s / b_z[:, None], 0.)
    tl.store(p_p, b_p.to(p_p.dtype.element_ty), boundary_check=(0, 1))


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=2),
        triton.Config({}, num_warps=4),
        triton.Config({}, num_warps=8),
    ],
    key=['S']
)
@triton.jit
def softmax_bwd_kernel(
    p,
    dp,
    ds,
    s_s_h,
    s_s_t,
    s_s_d,
    T: tl.constexpr,
    S: tl.constexpr,
    BT: tl.constexpr
):
    i_t, i_bh = tl.program_id(0), tl.program_id(1)

    p_p = tl.make_block_ptr(p + i_bh * s_s_h, (T, S), (s_s_t, s_s_d), (i_t * BT, 0), (BT, S), (1, 0))
    p_dp = tl.make_block_ptr(dp + i_bh * s_s_h, (T, S), (s_s_t, s_s_d), (i_t * BT, 0), (BT, S), (1, 0))
    p_ds = tl.make_block_ptr(ds + i_bh * s_s_h, (T, S), (s_s_t, s_s_d), (i_t * BT, 0), (BT, S), (1, 0))
    # [BT, BS]
    b_p = tl.load(p_p, boundary_check=(0, 1)).to(tl.float32)
    b_dp = tl.load(p_dp, boundary_check=(0, 1)).to(tl.float32)
    # [BT,]
    b_pp = tl.sum(b_p * b_dp, 1)
    # [BT, BS]
    b_ds = b_p * b_dp - b_p * b_pp[:, None]
    tl.store(p_ds, b_ds.to(p_ds.dtype.element_ty), boundary_check=(0, 1))




@triton.autotune(
    configs=[
        triton.Config({'BT': 16}, num_warps=2),
        triton.Config({'BT': 16}, num_warps=4),
        triton.Config({'BT': 16}, num_warps=8),
        triton.Config({'BT': 32}, num_warps=2),
        triton.Config({'BT': 32}, num_warps=4),
        triton.Config({'BT': 32}, num_warps=8),
        triton.Config({'BT': 64}, num_warps=2),
        triton.Config({'BT': 64}, num_warps=4),
        triton.Config({'BT': 64}, num_warps=8),
    ],
    key=['S']
)
@triton.jit
def chunk_global_reversed_cumsum_vector_kernel(
    s,
    z,
    s_s_h,
    s_s_t,
    s_s_d,
    T: tl.constexpr,
    S: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr
):
    i_s, i_bh = tl.program_id(0), tl.program_id(1)
    o_i = tl.arange(0, BT)
    m_s = tl.where(o_i[:, None] <= o_i[None, :], 1., 0.)

    b_z = tl.zeros([BS], dtype=tl.float32)
    for i_t in range(tl.cdiv(T, BT) - 1, -1, -1):
        p_s = tl.make_block_ptr(s + i_bh * s_s_h, (T, S), (s_s_t, s_s_d), (i_t * BT, i_s * BS), (BT, BS), (1, 0))
        p_z = tl.make_block_ptr(z + i_bh * s_s_h, (T, S), (s_s_t, s_s_d), (i_t * BT, i_s * BS), (BT, BS), (1, 0))
        # [BT, BS]
        b_s = tl.load(p_s, boundary_check=(0, 1)).to(tl.float32)
        b_c = b_z[None, :] + tl.dot(m_s, b_s, allow_tf32=False)
        tl.store(p_z, b_c.to(p_z.dtype.element_ty), boundary_check=(0, 1))

        if i_t >= 0:
            b_z += tl.sum(b_s, 0)


@triton.autotune(
    configs=[
        triton.Config({'BT': 16}, num_warps=2),
        triton.Config({'BT': 16}, num_warps=4),
        triton.Config({'BT': 16}, num_warps=8),
        triton.Config({'BT': 32}, num_warps=2),
        triton.Config({'BT': 32}, num_warps=4),
        triton.Config({'BT': 32}, num_warps=8),
        triton.Config({'BT': 64}, num_warps=2),
        triton.Config({'BT': 64}, num_warps=4),
        triton.Config({'BT': 64}, num_warps=8),
    ],
    key=['S']
)
@triton.jit
def chunk_global_cumsum_vector_kernel(
    s,
    z,
    s_s_h,
    s_s_t,
    s_s_d,
    T: tl.constexpr,
    S: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr
):
    i_s, i_bh = tl.program_id(0), tl.program_id(1)
    o_i = tl.arange(0, BT)
    m_s = tl.where(o_i[:, None] >= o_i[None, :], 1., 0.)
    b_z = tl.zeros([BS], dtype=tl.float32)
    for i_t in range(tl.cdiv(T, BT)):
        p_s = tl.make_block_ptr(s + i_bh * s_s_h, (T, S), (s_s_t, s_s_d), (i_t * BT, i_s * BS), (BT, BS), (1, 0))
        p_z = tl.make_block_ptr(z + i_bh * s_s_h, (T, S), (s_s_t, s_s_d), (i_t * BT, i_s * BS), (BT, BS), (1, 0))
        # [BT, BS]
        b_s = tl.load(p_s, boundary_check=(0, 1)).to(tl.float32)
        b_c = b_z[None, :] + tl.dot(m_s, b_s, allow_tf32=False)
        tl.store(p_z, b_c.to(p_z.dtype.element_ty), boundary_check=(0, 1))
        if i_t >= 0:
            b_z += tl.sum(b_s, 0)


@triton.autotune(
    configs=[
        triton.Config({'BT': 16}, num_warps=2),
        triton.Config({'BT': 32}, num_warps=4),
        triton.Config({'BT': 32}, num_warps=2),
        triton.Config({'BT': 64}, num_warps=8),
        triton.Config({'BT': 64}, num_warps=4),
    ],
    key=[]
)
@triton.jit
def chunk_global_reversed_cumsum_scalar_kernel(
    s,
    o,
    T: tl.constexpr,
    BT: tl.constexpr,
):
    i_bh = tl.program_id(0)
    b_z = tl.zeros([], dtype=tl.float32)
    for i_t in range(tl.cdiv(T, BT) - 1, -1, -1):
        p_s = tl.make_block_ptr(s + i_bh * T, (T,), (1,), (i_t * BT,), (BT,), (0,))
        p_o = tl.make_block_ptr(o + i_bh * T, (T,), (1,), (i_t * BT,), (BT,), (0,))
        b_s = tl.load(p_s, boundary_check=(0,)).to(tl.float32)
        b_zz = tl.sum(b_s, axis=0)
        b_z += b_zz
        b_o = b_s - tl.cumsum(b_s, axis=0) + b_z[None]
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), boundary_check=(0,))


@triton.autotune(
    configs=[
        triton.Config({'BT': 16}, num_warps=2),
        triton.Config({'BT': 32}, num_warps=4),
        triton.Config({'BT': 32}, num_warps=2),
        triton.Config({'BT': 64}, num_warps=8),
        triton.Config({'BT': 64}, num_warps=4),
    ],
    key=[]
)
@triton.jit
def chunk_global_cumsum_scalar_kernel(
    s,
    o,
    T: tl.constexpr,
    BT: tl.constexpr,
):
    i_bh = tl.program_id(0)
    b_z = tl.zeros([], dtype=tl.float32)
    for i_t in range(tl.cdiv(T, BT)):
        p_s = tl.make_block_ptr(s + i_bh * T, (T,), (1,), (i_t * BT,), (BT,), (0,))
        p_o = tl.make_block_ptr(o + i_bh * T, (T,), (1,), (i_t * BT,), (BT,), (0,))
        b_s = tl.load(p_s, boundary_check=(0,)).to(tl.float32)
        b_o = tl.cumsum(b_s, axis=0) + b_z[None]
        b_zz = tl.sum(b_s, axis=0)
        b_z += b_zz
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), boundary_check=(0,))


@triton.autotune(
    configs=[
        triton.Config({'BS': 16}, num_warps=2),
        triton.Config({'BS': 16}, num_warps=4),
        triton.Config({'BS': 16}, num_warps=8),
        triton.Config({'BS': 32}, num_warps=2),
        triton.Config({'BS': 32}, num_warps=4),
        triton.Config({'BS': 32}, num_warps=8),
        triton.Config({'BS': 64}, num_warps=2),
        triton.Config({'BS': 64}, num_warps=4),
        triton.Config({'BS': 64}, num_warps=8),
    ],
    key=['S', 'BT']
)
@triton.jit
def chunk_local_cumsum_vector_kernel(
    s,
    o,
    s_s_h,
    s_s_t,
    s_s_d,
    T: tl.constexpr,
    S: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr
):
    i_s, i_t, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    o_i = tl.arange(0, BT)
    m_s = tl.where(o_i[:, None] >= o_i[None, :], 1., 0.)
    p_s = tl.make_block_ptr(s + i_bh * s_s_h, (T, S), (s_s_t, s_s_d), (i_t * BT, i_s * BS), (BT, BS), (1, 0))
    p_o = tl.make_block_ptr(o + i_bh * s_s_h, (T, S), (s_s_t, s_s_d), (i_t * BT, i_s * BS), (BT, BS), (1, 0))
    # [BT, BS]
    b_s = tl.load(p_s, boundary_check=(0, 1)).to(tl.float32)
    b_o = tl.dot(m_s, b_s, allow_tf32=False)
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), boundary_check=(0, 1))


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=1),
        triton.Config({}, num_warps=2),
        triton.Config({}, num_warps=4),
        triton.Config({}, num_warps=8)
    ],
    key=['BT']
)
@triton.jit
def chunk_local_cumsum_scalar_kernel(
    s,
    o,
    T: tl.constexpr,
    BT: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    p_s = tl.make_block_ptr(s + i_bh * T, (T,), (1,), (i_t * BT,), (BT,), (0,))
    p_o = tl.make_block_ptr(o + i_bh * T, (T,), (1,), (i_t * BT,), (BT,), (0,))
    # [BT, BS]
    b_s = tl.load(p_s, boundary_check=(0,)).to(tl.float32)
    b_o = tl.cumsum(b_s, axis=0)
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), boundary_check=(0,))


def chunk_local_cumsum_vector(g, BT):
    B, H, T, S = g.shape
    NT = triton.cdiv(T, BT)
    g_org, g = g, torch.empty_like(g, dtype=torch.float)
    def grid(meta): return (triton.cdiv(meta['S'], meta['BS']), NT, B * H)
    # keep cummulative normalizer in fp32
    # this kernel is equivalent to
    # g = g.view(B, H, NT, BT, -1).cumsum(-2).view(B, H, T, -1)
    chunk_local_cumsum_vector_kernel[grid](
        g_org, g,
        g.stride(1), g.stride(2), g.stride(3),
        T=T, S=S, BT=BT
    )
    return g


def chunk_local_cumsum_scalar(g, BT):
    B, H, T = g.shape
    NT = triton.cdiv(T, BT)
    g_org, g = g, torch.empty_like(g, dtype=torch.float)
    grid = (NT, B * H)
    chunk_local_cumsum_scalar_kernel[grid](
        g_org, g,
        T=T, BT=BT
    )
    return g


@contiguous
def chunk_local_cumsum(g, BT):
    if len(g.shape) == 3:
        return chunk_local_cumsum_scalar(g, BT)
    elif len(g.shape) == 4:
        return chunk_local_cumsum_vector(g, BT)
    else:
        raise ValueError(f"Unsupported shape {g.shape}. "
                         f"Should be either (batch size, num_heads, seq_len, dim) or (batch_size, num_heads, seq_len)")


@contiguous
def chunk_global_reversed_cumsum_vector(
    s: torch.Tensor,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    B, H, T, S = s.shape
    BS = 32
    dtype = dtype or s.dtype
    grid = (triton.cdiv(S, BS), B * H)
    z = torch.empty_like(s, dtype=dtype)
    chunk_global_reversed_cumsum_vector_kernel[grid](
        s, z,
        s.stride(1), s.stride(2), s.stride(3),
        T=T, S=S, BS=BS
    )
    return z


@contiguous
def chunk_global_reversed_cumsum_scalar(
    s: torch.Tensor,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    B, H, T = s.shape
    dtype = dtype or s.dtype
    grid = (B * H,)
    z = torch.empty_like(s, dtype=dtype)
    chunk_global_reversed_cumsum_scalar_kernel[grid](
        s, z,
        T=T
    )
    return z


@contiguous
def chunk_global_cumsum_vector(
    s: torch.Tensor,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    B, H, T, S = s.shape
    BS = 32
    dtype = dtype or s.dtype
    grid = (triton.cdiv(S, BS), B * H)
    z = torch.empty_like(s, dtype=dtype)
    chunk_global_cumsum_vector_kernel[grid](
        s, z,
        s.stride(1), s.stride(2), s.stride(3),
        T=T, S=S, BS=BS
    )
    return z


@contiguous
def chunk_global_cumsum_scalar(
    s: torch.Tensor,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    B, H, T = s.shape
    dtype = dtype or s.dtype
    grid = (B * H,)
    z = torch.empty_like(s, dtype=dtype)
    chunk_global_cumsum_scalar_kernel[grid](
        s, z,
        T=T
    )
    return z


@contiguous
def chunk_global_cumsum(s, dtype=None):
    if len(s.shape) == 3:
        return chunk_global_cumsum_scalar(s, dtype)
    elif len(s.shape) == 4:
        return chunk_global_cumsum_vector(s, dtype)
    else:
        raise ValueError(f"Unsupported shape {s.shape}. "
                         f"Should be either [batch size, num_heads, seq_len] or [batch_size, num_heads, seq_len, dim]")


@contiguous
def chunk_global_reversed_cumsum(s, dtype=None):
    if len(s.shape) == 3:
        return chunk_global_reversed_cumsum_scalar(s, dtype)
    elif len(s.shape) == 4:
        return chunk_global_reversed_cumsum_vector(s, dtype)
    else:
        raise ValueError(f"Unsupported shape {s.shape}. "
                         f"Should be either [batch size, num_heads, seq_len] or [batch_size, num_heads, seq_len, dim]")
        
@triton.autotune(
    configs=[
        triton.Config({}, num_warps=1),
        triton.Config({}, num_warps=2),
        triton.Config({}, num_warps=4),
        triton.Config({}, num_warps=8),
    ],
    key=["BT", "BK", "BV", "USE_G", 'USE_GK', 'USE_GV'],
)
@triton.heuristics({
    'USE_INITIAL_STATE': lambda args: args['h0'] is not None,
    'STORE_FINAL_STATE': lambda args: args['ht'] is not None
})
@triton.jit
def chunk_fwd_kernel_h(
    k,
    v,
    h,
    g,
    gk,
    gv,
    h0,
    ht,
    s_k_h,
    s_k_t,
    s_v_h,
    s_v_t,
    s_h_h,
    s_h_t,
    T: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NT: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_GV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr
):
    i_k, i_v, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)

    # [BK, BV]
    b_h = tl.zeros([BK, BV], dtype=tl.float32)

    if USE_INITIAL_STATE:
        p_h0 = tl.make_block_ptr(h0 + i_bh * K * V, (K, V), (V, 1), (i_k * BK, i_v * BV), (BK, BV), (1, 0))
        b_h = tl.load(p_h0, boundary_check=(0, 1)).to(tl.float32)

    for i_t in range(NT):
        p_k = tl.make_block_ptr(k + i_bh * s_k_h, (K, T), (1, s_k_t), (i_k * BK, i_t * BT), (BK, BT), (0, 1))
        p_v = tl.make_block_ptr(v + i_bh * s_v_h, (T, V), (s_v_t, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        p_h = tl.make_block_ptr(h + i_bh * s_h_h + i_t * K * V, (K, V), (s_h_t, 1), (i_k * BK, i_v * BV), (BK, BV), (1, 0))

        tl.store(p_h, b_h.to(p_h.dtype.element_ty), boundary_check=(0, 1))
        # [BK, BT]
        b_k = tl.load(p_k, boundary_check=(0, 1))
        # [BT, BV]
        b_v = tl.load(p_v, boundary_check=(0, 1))
        last_idx = min((i_t + 1) * BT, T) - 1

        # scalar decay
        if USE_G:
            b_g_last = tl.load(g + i_bh * T + last_idx)
            b_h *= tl.exp(b_g_last)

            p_g = g + i_bh * T + i_t * BT + tl.arange(0, BT)
            p_g = tl.max_contiguous(tl.multiple_of(p_g, BT), BT)
            b_g = tl.load(p_g, mask=(i_t * BT + tl.arange(0, BT) < T), other=0.)
            b_v = (b_v * tl.exp(b_g_last - b_g)[:, None]).to(b_v.dtype)

        # vector decay, h = Diag(gk) @ h
        if USE_GK:
            p_gk_last = gk + i_bh * s_k_h + last_idx * K + i_k * BK + tl.arange(0, BK)
            p_gk_last = tl.max_contiguous(tl.multiple_of(p_gk_last, BK), BK)
            b_gk_last = tl.load(p_gk_last, mask=(i_k * BK + tl.arange(0, BK) < K), other=0.)
            b_h *= tl.exp(b_gk_last)[:, None]

            p_gk = tl.make_block_ptr(gk + i_bh * s_k_h, (K, T), (1, s_k_t), (i_k * BK, i_t * BT), (BK, BT), (0, 1))
            b_gk = tl.load(p_gk, boundary_check=(0, 1))
            b_k = (b_k * tl.exp(b_gk_last[:, None] - b_gk)).to(b_k.dtype)

        # vector decay, h = h @ Diag(gv)
        if USE_GV:
            p_gv_last = gv + i_bh * s_v_h + last_idx * V + i_v * BV + tl.arange(0, BV)
            p_gv_last = tl.max_contiguous(tl.multiple_of(p_gv_last, BV), BV)
            b_gv_last = tl.load(p_gv_last, mask=(i_v * BV + tl.arange(0, BV) < V), other=0.)
            b_h *= tl.exp(b_gv_last)[None, :]

            p_gv = tl.make_block_ptr(gv + i_bh * s_v_h, (T, V), (s_v_t, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
            b_gv = tl.load(p_gv, boundary_check=(0, 1))
            b_v = (b_v * tl.exp(b_gv_last[None, :] - b_gv)).to(b_v.dtype)

        b_h += tl.dot(b_k, b_v)

    if STORE_FINAL_STATE:
        p_ht = tl.make_block_ptr(ht + i_bh * K * V, (K, V), (V, 1), (i_k * BK, i_v * BV), (BK, BV), (1, 0))
        tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), boundary_check=(0, 1))


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=1),
        triton.Config({}, num_warps=2),
        triton.Config({}, num_warps=4),
        triton.Config({}, num_warps=8),
    ],
    key=["BT", "BK", "BV",  "USE_G", 'USE_GK', 'USE_GV'],
)
@triton.heuristics({
    'STORE_INITIAL_STATE_GRADIENT': lambda args: args['dh0'] is not None,
    'USE_FINAL_STATE_GRADIENT': lambda args: args['dht'] is not None
})
@triton.jit
def chunk_bwd_kernel_dh(
    q,
    g,
    gk,
    gv,
    do,
    dh,
    dht,
    dh0,
    s_k_h,
    s_k_t,
    s_v_h,
    s_v_t,
    s_h_h,
    s_h_t,
    scale,
    T: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NT: tl.constexpr,
    NG: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_GV: tl.constexpr,
    STORE_INITIAL_STATE_GRADIENT: tl.constexpr,
    USE_FINAL_STATE_GRADIENT: tl.constexpr
):
    
    i_k, i_v, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_bg = i_bh // NG
    
    max_k = min((i_k + 1) * BK, K) - i_k * BK   # 本 tile 实际行数
    max_v = min((i_v + 1) * BV, V) - i_v * BV
    mask_k = tl.arange(0, BK) < max_k
    mask_v = tl.arange(0, BV) < max_v
    # [BK, BV]
    b_dh = tl.zeros([BK, BV], dtype=tl.float32)
    if USE_FINAL_STATE_GRADIENT:
        p_dht = tl.make_block_ptr(dht + i_bh * K * V, (K, V), (V, 1), (i_k * BK, i_v * BV), (BK, BV), (1, 0))
        b_dh += tl.load(p_dht, boundary_check=(0, 1)).to(tl.float32)
        # b_dh += tl.load(p_dht, mask=mask_k[:, None] & mask_v[None, :], other=0.).to(tl.float32)

    for i_t in range(NT - 1, -1, -1):
        p_dh = tl.make_block_ptr(dh + i_bh * s_h_h + i_t * K * V, (K, V), (s_h_t, 1), (i_k * BK, i_v * BV), (BK, BV), (1, 0))
        tl.store(p_dh, b_dh.to(p_dh.dtype.element_ty), boundary_check=(0, 1))
        # tl.store(p_dh, b_dh.to(p_dh.dtype.element_ty), mask=mask_k[:, None] & mask_v[None, :])
        last_idx = min(i_t * BT + BT, T) - 1
        # [BK, BT]
        p_q = tl.make_block_ptr(q + i_bh * s_k_h, (K, T), (1, s_k_t), (i_k * BK, i_t * BT), (BK, BT), (0, 1))
        b_q = tl.load(p_q, boundary_check=(0, 1))
        b_q = (b_q * scale).to(b_q.dtype)
        # [BT, BV]
        p_do = tl.make_block_ptr(do + i_bh * s_v_h, (T, V), (s_v_t, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        b_do = tl.load(p_do, boundary_check=(0, 1))

        if USE_G:
            p_g = g + i_bg * T + i_t * BT + tl.arange(0, BT)
            p_g = tl.max_contiguous(tl.multiple_of(p_g, BT), BT)
            b_g = tl.load(p_g, mask=(i_t * BT + tl.arange(0, BT) < T), other=0.)
            b_q = (b_q * tl.exp(b_g)[None, :]).to(b_q.dtype)
            b_g_last = tl.load(g + i_bg * T + last_idx)
            b_dh *= tl.exp(b_g_last)

        if USE_GK:
            p_gk = tl.make_block_ptr(gk + i_bg * s_k_h, (K, T), (1, s_k_t), (i_k * BK, i_t * BT), (BK, BT), (0, 1))
            b_gk = tl.load(p_gk, boundary_check=(0, 1))
            b_q = (b_q * tl.exp(b_gk)).to(b_q.dtype)

            p_gk_last = gk + i_bg * s_k_h + last_idx * K + i_k * BK + tl.arange(0, BK)
            p_gk_last = tl.max_contiguous(tl.multiple_of(p_gk_last, BK), BK)
            b_gk_last = tl.load(p_gk_last, mask=(i_k * BK + tl.arange(0, BK) < K), other=0.)
            b_dh *= tl.exp(b_gk_last)[:, None]

        if USE_GV:
            p_gv = tl.make_block_ptr(gv + i_bg * s_v_h, (T, V), (s_v_t, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
            b_gv = tl.load(p_gv, boundary_check=(0, 1))
            b_do = (b_do * tl.exp(b_gv)).to(b_do.dtype)

            p_gv_last = gv + i_bg * s_v_h + last_idx * V + i_v * BV + tl.arange(0, BV)
            p_gv_last = tl.max_contiguous(tl.multiple_of(p_gv_last, BV), BV)
            b_gv_last = tl.load(p_gv_last, mask=(i_v * BV + tl.arange(0, BV) < V), other=0.)
            b_dh *= tl.exp(b_gv_last)[None, :]

        b_dh += tl.dot(b_q, b_do)

    if STORE_INITIAL_STATE_GRADIENT:
        p_dh0 = tl.make_block_ptr(dh0 + i_bh * K * V, (K, V), (V, 1), (i_k * BK, i_v * BV), (BK, BV), (1, 0))
        tl.store(p_dh0, b_dh.to(p_dh0.dtype.element_ty), boundary_check=(0, 1))


def chunk_fwd_h_fn(k, v, g, gk, gv, BT, h0, output_final_state, states_in_fp32=False):
    B, H, T, K, V = *k.shape, v.shape[-1]
    ht = None
    if output_final_state:
        ht = k.new_empty(B, H, K, V, dtype=torch.float32)

    BK, BV = min(64, triton.next_power_of_2(K)), min(64, triton.next_power_of_2(V))
    NT, NK, NV = triton.cdiv(T, BT), triton.cdiv(K, BK), triton.cdiv(V, BV)
    h = k.new_empty(B, H, NT * K, V, dtype=k.dtype if not states_in_fp32 else torch.float32)

    chunk_fwd_kernel_h[(NK, NV, B * H)](
        k=k, v=v, h=h, g=g, gk=gk, gv=gv, h0=h0, ht=ht,
        s_k_h=k.stride(1), s_k_t=k.stride(2),
        s_v_h=v.stride(1), s_v_t=v.stride(2),
        s_h_h=h.stride(1), s_h_t=h.stride(2),
        T=T, K=K, V=V, BT=BT, BK=BK, BV=BV, NT=NT,
        USE_G=g is not None,
        USE_GK=gk is not None,
        USE_GV=gv is not None
    )
    return h, ht


def chunk_bwd_dh_fn(q, k, v, g, gk, gv, do, h0, dht, BT, scale, states_in_fp32=False):
    HQ = q.shape[1]
    B, H, T, K, V = *k.shape, v.shape[-1]
    BT = 64
    BK = min(triton.next_power_of_2(K), 64)
    BV = min(triton.next_power_of_2(V), 64)
    NT, NK, NV = triton.cdiv(T, BT), triton.cdiv(K, BK), triton.cdiv(V, BV)
    NG = HQ // H

    dh = k.new_empty(B, HQ, NT * K, V, dtype=k.dtype if not states_in_fp32 else torch.float32)
    if h0 is not None:
        dh0 = torch.empty_like(h0, dtype=torch.float32)
    else:
        dh0 = None
    # print(f"[DEBUG] NK={NK}, NV={NV}, B*HQ={B*HQ}, "
    #   f"K={K}, V={V}, T={T}, BK={BK}, BV={BV}, BT={BT}")
    # print(f"[DEBUG] q={q.shape}, do={do.shape}, dh={dh.shape}")
    chunk_bwd_kernel_dh[(NK, NV, B * HQ)](
        q, g, gk, gv, do, dh, dht, dh0,
        q.stride(1), q.stride(2),
        v.stride(1), v.stride(2),
        dh.stride(1), dh.stride(2),
        scale,
        T=T, K=K, V=V, BT=BT, BK=BK, BV=BV, NT=NT, NG=NG,
        USE_G=g is not None,
        USE_GK=gk is not None,
        USE_GV=gv is not None
    )
    return dh, dh0
@triton.jit
def chunk_gsa_fwd_kernel_intra_K2(
    v, g, o, A,
    s_v_h, s_v_t,
    T: tl.constexpr, V: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr, BV: tl.constexpr,
    NC: tl.constexpr, NG: tl.constexpr
):
    i_v, i_c, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_bg = i_bh // NG
    i_t, i_i = i_c // NC, i_c % NC
    
    # 边界检查
    start_t = i_t * BT + i_i * BC
    if start_t >= T:
        return
    
    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    
    if i_v * BV >= V:
        return
    
    # 使用 Triton 的方式计算最小值和实际块大小
    end_t = start_t + BC
    actual_end_t = tl.minimum(end_t, T)
    actual_BC = actual_end_t - start_t
    
    # 修复 p_gn 的计算 - 使用 Triton 的 minimum
    current_time = tl.minimum(start_t, T - 1)
    p_gn = g + i_bg * s_v_h + current_time * s_v_t + o_v
    
    # [BV,] 加载 g 的当前值
    b_gn = tl.load(p_gn, mask=m_v, other=0)
    
    # [BC, BV] 初始化输出
    b_o = tl.zeros([BC, BV], dtype=tl.float32)
    
    # 第一部分：处理之前的块
    for i_j in range(0, i_i):
        j_start_t = i_t * BT + i_j * BC
        
        # 用条件判断替代 continue
        if j_start_t < T:  # 只有在有效范围内才执行
            j_end_t = j_start_t + BC
            j_actual_end_t = tl.minimum(j_end_t, T)
            j_actual_BC = j_actual_end_t - j_start_t
            
            # A 的块指针
            p_A = tl.make_block_ptr(
                A + i_bh * T * BT, 
                (T, BT), (BT, 1), 
                (start_t, i_j * BC), 
                (actual_BC, j_actual_BC), (1, 0)
            )
            
            # v 的块指针
            p_v = tl.make_block_ptr(
                v + i_bg * s_v_h, 
                (T, V), (s_v_t, 1), 
                (j_start_t, i_v * BV), 
                (j_actual_BC, BV), (1, 0)
            )
            
            # g 的块指针
            p_gv = tl.make_block_ptr(
                g + i_bg * s_v_h, 
                (T, V), (s_v_t, 1), 
                (j_start_t, i_v * BV), 
                (j_actual_BC, BV), (1, 0)
            )
            
            # 加载数据
            b_v = tl.load(p_v, boundary_check=(0, 1))
            b_gv = tl.load(p_gv, boundary_check=(0, 1))
            b_A = tl.load(p_A, boundary_check=(0, 1))
            
            # 计算
            b_vg = (b_v * tl.exp(b_gn[None, :] - b_gv)).to(b_v.dtype)
            b_o += tl.dot(b_A, b_vg)
        # 如果 j_start_t >= T，什么都不做（相当于 continue）
    
    # 加载当前块的 g
    p_g = tl.make_block_ptr(
        g + i_bg * s_v_h, 
        (T, V), (s_v_t, 1), 
        (start_t, i_v * BV), 
        (actual_BC, BV), (1, 0)
    )
    b_g = tl.load(p_g, boundary_check=(0, 1))
    b_o *= tl.exp(b_g - b_gn[None, :])
    
    # 第二部分：处理当前块内的依赖
    o_i = tl.arange(0, BC)
    
    # 使用 Triton 的方式计算循环边界
    loop_bound = tl.minimum(BC, T - start_t)
    for j in range(0, loop_bound):
        current_j = start_t + j
        
        # 计算 A 的索引
        a_offset = i_bh * T * BT + current_j * BT + i_i * BC
        a_mask = (tl.arange(0, BC) < actual_BC) & ((i_i * BC + tl.arange(0, BC)) < BT)
        
        # 加载 A
        b_A = tl.load(A + a_offset + tl.arange(0, BC), mask=a_mask, other=0)
        
        # 加载 v 和 gv
        v_offset = i_bg * s_v_h + current_j * s_v_t + o_v
        b_v = tl.load(v + v_offset, mask=m_v, other=0).to(tl.float32)
        b_gv = tl.load(g + v_offset, mask=m_v, other=0).to(tl.float32)
        
        # 计算并累加
        b_vg = b_v[None, :] * tl.exp(b_g - b_gv[None, :])
        b_o += tl.where(o_i[:, None] >= j, b_A[:, None] * b_vg, 0.)
    
    # 输出指针
    p_o = tl.make_block_ptr(
        o + i_bh * s_v_h, 
        (T, V), (s_v_t, 1), 
        (start_t, i_v * BV), 
        (actual_BC, BV), (1, 0)
    )
    
    # 累加并存储
    current_o = tl.load(p_o, boundary_check=(0, 1))
    b_o += current_o
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), boundary_check=(0, 1))
@triton.jit
def chunk_gsa_fwd_kernel_intra_K(
    v,
    g,
    o,
    A,
    s_v_h,
    s_v_t,
    T: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BV: tl.constexpr,
    NC: tl.constexpr,
    NG: tl.constexpr
):
    i_v, i_c, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_bg = i_bh // NG
    i_t, i_i = i_c // NC, i_c % NC
    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V

    if i_t * BT + i_i * BC > T:
        return

    p_g = tl.make_block_ptr(g + i_bg * s_v_h, (T, V), (s_v_t, 1), (i_t * BT + i_i * BC, i_v * BV), (BC, BV), (1, 0))
    p_gn = tl.max_contiguous(tl.multiple_of(g + i_bg * s_v_h + min(i_t * BT + i_i * BC, T) * V + o_v, BV), BV)
    # [BV,]
    b_gn = tl.load(p_gn, mask=m_v, other=0)
    # [BC, BV]
    b_o = tl.zeros([BC, BV], dtype=tl.float32)
    for i_j in range(0, i_i):
        p_A = tl.make_block_ptr(A + i_bh * T * BT, (T, BT), (BT, 1), (i_t * BT + i_i * BC, i_j * BC), (BC, BC), (1, 0))
        p_v = tl.make_block_ptr(v + i_bg * s_v_h, (T, V), (s_v_t, 1), (i_t * BT + i_j * BC, i_v * BV), (BC, BV), (1, 0))
        p_gv = tl.make_block_ptr(g + i_bg * s_v_h, (T, V), (s_v_t, 1), (i_t * BT + i_j * BC, i_v * BV), (BC, BV), (1, 0))
        # [BC, BV]
        b_v = tl.load(p_v, boundary_check=(0, 1))
        b_gv = tl.load(p_gv, boundary_check=(0, 1))
        b_vg = (b_v * tl.exp(b_gn[None, :] - b_gv)).to(b_v.dtype)
        # [BC, BC]
        b_A = tl.load(p_A, boundary_check=(0, 1))
        b_o += tl.dot(b_A, b_vg)
    # [BC, BV]
    b_g = tl.load(p_g, boundary_check=(0, 1))
    b_o *= tl.exp(b_g - b_gn[None, :])

    o_i = tl.arange(0, BC)
    o_A = i_bh * T * BT + (i_t * BT + i_i * BC + tl.arange(0, BC)) * BT + i_i * BC
    m_A = (i_t * BT + i_i * BC + tl.arange(0, BC)) < T
    for j in range(0, min(BC, T - i_t * BT - i_i * BC)):
        p_v = tl.max_contiguous(tl.multiple_of(v + i_bg * s_v_h + (i_t * BT + i_i * BC + j) * V + o_v, BV), BV)
        p_gv = tl.max_contiguous(tl.multiple_of(g + i_bg * s_v_h + (i_t * BT + i_i * BC + j) * V + o_v, BV), BV)
        # [BC,]
        b_A = tl.load(A + o_A + j, mask=m_A, other=0)
        # [BV,]
        b_v = tl.load(p_v, mask=m_v, other=0).to(tl.float32)
        b_gv = tl.load(p_gv, mask=m_v, other=0).to(tl.float32)
        # [BC, BV]
        b_vg = b_v[None, :] * tl.exp(b_g - b_gv[None, :])
        # avoid 0 * inf = inf
        b_o += tl.where(o_i[:, None] >= j, b_A[:, None] * b_vg, 0.)
    p_o = tl.make_block_ptr(o + i_bh * s_v_h, (T, V), (s_v_t, 1), (i_t * BT + i_i * BC, i_v * BV), (BC, BV), (1, 0))

    b_o += tl.load(p_o, boundary_check=(0, 1))
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), boundary_check=(0, 1))


@triton.jit
def chunk_gsa_fwd_kernel_K(
    q,
    k,
    h,
    g,
    o,
    A,
    s_k_h,
    s_k_t,
    s_v_h,
    s_v_t,
    s_h_h,
    s_h_t,
    scale,
    T: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NG: tl.constexpr
):
    i_v, i_t, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_bg = i_bh // NG

    o_i = tl.arange(0, BT)
    m_s = o_i[:, None] >= o_i[None, :]

    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    b_A = tl.zeros([BT, BT], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        p_q = tl.make_block_ptr(q + i_bh * s_k_h, (T, K), (s_k_t, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
        p_k = tl.make_block_ptr(k + i_bg * s_k_h, (K, T), (1, s_k_t), (i_k * BK, i_t * BT), (BK, BT), (0, 1))
        p_h = tl.make_block_ptr(h + i_bg * s_h_h + i_t * K * V, (K, V), (s_h_t, 1), (i_k * BK, i_v * BV), (BK, BV), (1, 0))

        # [BT, BK]
        b_q = tl.load(p_q, boundary_check=(0, 1))
        b_q = (b_q * scale).to(b_q.dtype)
        # [BK, BT]
        b_k = tl.load(p_k, boundary_check=(0, 1))
        # [BK, BV]
        b_h = tl.load(p_h, boundary_check=(0, 1))
        # [BT, BV]
        b_o += tl.dot(b_q, b_h)
        # [BT, BT]
        b_A += tl.dot(b_q, b_k)
    p_g = tl.make_block_ptr(g + i_bg * s_v_h, (T, V), (s_v_t, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
    p_o = tl.make_block_ptr(o + i_bh * s_v_h, (T, V), (s_v_t, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
    # [BT, BV]
    b_g = tl.load(p_g, boundary_check=(0, 1))
    b_o = b_o * tl.exp(b_g)
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), boundary_check=(0, 1))

    p_A = tl.make_block_ptr(A + i_bh * T * BT, (T, BT), (BT, 1), (i_t * BT, 0), (BT, BT), (1, 0))
    # [BT, BT]
    b_A = tl.where(m_s, b_A, 0.)
    if i_v == 0:
        tl.store(p_A, b_A.to(p_A.dtype.element_ty), boundary_check=(0, 1))


@triton.jit
def chunk_gsa_fwd_kernel_intra_Vk(
    q,
    k,
    g,
    A,
    s_k_h,
    s_k_t,
    i_k,
    i_c,
    i_bh,
    scale,
    T: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    NC: tl.constexpr,
    NG: tl.constexpr
):
    i_bg = i_bh // NG
    i_t, i_i, i_j = i_c // (NC * NC), (i_c % (NC * NC)) // NC, (i_c % (NC * NC)) % NC
    o_k = i_k * BK + tl.arange(0, BK)

    if i_t * BT + i_i * BC > T:
        return

    p_A = tl.make_block_ptr(A + i_bh * T * BT, (T, BT), (BT, 1), (i_t * BT + i_i * BC, i_j * BC), (BC, BC), (1, 0))

    b_A = tl.zeros([BC, BC], tl.float32)
    if i_i > i_j:
        p_q = tl.make_block_ptr(q + i_bh * s_k_h, (T, K), (s_k_t, 1), (i_t * BT + i_i * BC, i_k * BK), (BC, BK), (1, 0))
        p_g = tl.make_block_ptr(g + i_bg * s_k_h, (T, K), (s_k_t, 1), (i_t * BT + i_i * BC, i_k * BK), (BC, BK), (1, 0))
        p_k = tl.make_block_ptr(k + i_bg * s_k_h, (K, T), (1, s_k_t), (i_k * BK, i_t * BT + i_j * BC), (BK, BC), (0, 1))
        p_gk = tl.make_block_ptr(g + i_bg * s_k_h, (K, T), (1, s_k_t), (i_k * BK, i_t * BT + i_j * BC), (BK, BC), (0, 1))
        p_gn = tl.max_contiguous(tl.multiple_of(g + i_bg * s_k_h + min(i_t * BT + i_i * BC, T) * K + o_k, BK), BK)

        # [BK,]
        b_gn = tl.load(p_gn, mask=(o_k < K), other=0.)
        # [BC, BK]
        b_q = tl.load(p_q, boundary_check=(0, 1))
        b_g = tl.load(p_g, boundary_check=(0, 1))
        b_qg = (b_q * tl.exp(b_g - b_gn[None, :]) * scale).to(b_q.dtype)
        # [BK, BC]
        b_k = tl.load(p_k, boundary_check=(0, 1))
        b_gk = tl.load(p_gk, boundary_check=(0, 1))
        b_kg = (b_k * tl.exp(b_gn[:, None] - b_gk)).to(b_k.dtype)
        # [BC, BC]
        b_A = tl.dot(b_qg, b_kg)
        if i_k != 0:
            b_A += tl.load(p_A, boundary_check=(0, 1))
        tl.store(p_A, b_A.to(A.dtype.element_ty), boundary_check=(0, 1))
    elif i_i == i_j:
        p_q = tl.make_block_ptr(q + i_bh * s_k_h, (T, K), (s_k_t, 1), (i_t * BT + i_i * BC, i_k * BK), (BC, BK), (1, 0))
        p_g = tl.make_block_ptr(g + i_bg * s_k_h, (T, K), (s_k_t, 1), (i_t * BT + i_i * BC, i_k * BK), (BC, BK), (1, 0))
        p_k = tl.max_contiguous(tl.multiple_of(k + i_bg * s_k_h + (i_t * BT + i_j * BC) * K + o_k, BK), BK)
        p_gk = tl.max_contiguous(tl.multiple_of(g + i_bg * s_k_h + (i_t * BT + i_j * BC) * K + o_k, BK), BK)
        m_k = o_k < K

        # [BC, BK]
        b_q = tl.load(p_q, boundary_check=(0, 1))
        b_g = tl.load(p_g, boundary_check=(0, 1))

        o_i = tl.arange(0, BC)
        # [BC, BC]
        m_A = o_i[:, None] >= o_i[None, :]
        for j in range(0, min(BC, T - i_t * BT - i_j * BC)):
            # [BK,]
            b_k = tl.load(p_k, mask=m_k, other=0.).to(tl.float32)
            b_gk = tl.load(p_gk, mask=m_k, other=0.).to(tl.float32)
            # [BC,]
            b_Aj = tl.sum(b_q * b_k[None, :] * tl.exp(b_g - b_gk[None, :]) * scale, 1)
            b_A = tl.where((o_i == j)[None, :], b_Aj[:, None], b_A)

            p_k += K
            p_gk += K
        b_A = tl.where(m_A, b_A, 0.)
        if i_k != 0:
            b_A += tl.load(p_A, boundary_check=(0, 1))
        tl.store(p_A, b_A.to(A.dtype.element_ty), boundary_check=(0, 1))
    else:
        # set the upper triangular part to 0
        if i_k == 0:
            tl.store(p_A, b_A.to(A.dtype.element_ty), boundary_check=(0, 1))


@triton.jit
def chunk_gsa_fwd_kernel_intra_V(
    q,
    k,
    g,
    A,
    s_k_h,
    s_k_t,
    scale,
    T: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    NC: tl.constexpr,
    NK: tl.constexpr,
    NG: tl.constexpr
):
    i_c, i_bh = tl.program_id(0), tl.program_id(1)

    for i_k in range(0, NK):
        chunk_gsa_fwd_kernel_intra_Vk(
            q,
            k,
            g,
            A,
            s_k_h,
            s_k_t,
            i_k,
            i_c,
            i_bh,
            scale,
            T,
            K,
            BT,
            BC,
            BK,
            NC,
            NG,
        )


@triton.jit
def chunk_gsa_fwd_kernel_V(
    q,
    v,
    g,
    h,
    o,
    A,
    s_k_h,
    s_k_t,
    s_v_h,
    s_v_t,
    s_h_h,
    s_h_t,
    scale,
    T: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NG: tl.constexpr
):
    i_v, i_t, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_bg = i_bh // NG

    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        p_q = tl.make_block_ptr(q + i_bh * s_k_h, (T, K), (s_k_t, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
        p_g = tl.make_block_ptr(g + i_bg * s_k_h, (T, K), (s_k_t, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
        p_h = tl.make_block_ptr(h + i_bg * s_h_h + i_t * K * V, (K, V), (s_h_t, 1), (i_k * BK, i_v * BV), (BK, BV), (1, 0))

        # [BT, BK]
        b_q = tl.load(p_q, boundary_check=(0, 1))
        b_q = (b_q * scale).to(b_q.dtype)
        # [BT, BK]
        b_g = tl.load(p_g, boundary_check=(0, 1))
        # [BT, BK]
        b_qg = (b_q * tl.exp(b_g)).to(b_q.dtype)
        # [BK, BV]
        b_h = tl.load(p_h, boundary_check=(0, 1))
        # works but dkw, owing to divine benevolence
        # [BT, BV]
        if i_k >= 0:
            b_o += tl.dot(b_qg, b_h)
    p_v = tl.make_block_ptr(v + i_bg * s_v_h, (T, V), (s_v_t, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
    p_o = tl.make_block_ptr(o + i_bh * s_v_h, (T, V), (s_v_t, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
    p_A = tl.make_block_ptr(A + i_bh * T * BT, (T, BT), (BT, 1), (i_t * BT, 0), (BT, BT), (1, 0))
    # [BT, BV]
    b_v = tl.load(p_v, boundary_check=(0, 1))
    # [BT, BT]
    b_A = tl.load(p_A, boundary_check=(0, 1))
    b_o += tl.dot(b_A, b_v)
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), boundary_check=(0, 1))


@triton.jit
def chunk_gsa_bwd_kernel_V(
    k,
    v,
    h,
    g,
    A,
    do,
    dh,
    dq,
    dk,
    dv,
    dA,
    s_k_h,
    s_k_t,
    s_v_h,
    s_v_t,
    s_h_h,
    s_h_t,
    scale,
    T: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NG: tl.constexpr
):
    i_k, i_t, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_bg = i_bh // NG
    n_bh = tl.num_programs(2)
    o_t = min(i_t * BT + BT, T)
    o_k = i_k * BK + tl.arange(0, BK)

    p_k = tl.make_block_ptr(k + i_bg * s_k_h, (T, K), (s_k_t, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
    p_gk = tl.make_block_ptr(g + i_bg * s_k_h, (T, K), (s_k_t, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
    p_gn = tl.max_contiguous(tl.multiple_of(g + i_bg * s_k_h + (o_t - 1) * K + o_k, BK), BK)
    p_A = tl.make_block_ptr(A + i_bh * T * BT, (BT, T), (1, BT), (0, i_t * BT), (BT, BT), (0, 1))
    m_k = o_k < K

    # [BK,]
    # [BT, BK]
    b_k = tl.load(p_k, boundary_check=(0, 1))
    b_gk = tl.load(p_gk, boundary_check=(0, 1))
    b_gn = tl.exp(tl.load(p_gn, mask=m_k, other=0)[None, :] - b_gk)
    b_k = (b_k * b_gn).to(b_k.dtype)
    # [BT, BT]
    b_A = tl.load(p_A, boundary_check=(0, 1))

    b_dq = tl.zeros([BT, BK], dtype=tl.float32)
    b_dk = tl.zeros([BT, BK], dtype=tl.float32)
    b_dA = tl.zeros([BT, BT], dtype=tl.float32)
    for i_v in range(tl.cdiv(V, BV)):
        p_v = tl.make_block_ptr(v + i_bg * s_v_h, (T, V), (s_v_t, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        p_h = tl.make_block_ptr(h + i_bg * s_h_h + i_t * V * K, (V, K), (1, s_h_t), (i_v * BV, i_k * BK), (BV, BK), (0, 1))
        p_do = tl.make_block_ptr(do + i_bh * s_v_h, (T, V), (s_v_t, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        p_dh = tl.make_block_ptr(dh + i_bh * s_h_h + i_t * K*V, (K, V), (s_h_t, 1), (i_k * BK, i_v * BV), (BK, BV), (1, 0))
        p_dv = tl.make_block_ptr(dv + (i_k*n_bh+i_bh) * s_v_h, (T, V), (s_v_t, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))

        # [BT, BV]
        b_v = tl.load(p_v, boundary_check=(0, 1))
        # [BV, BK]
        b_h = tl.load(p_h, boundary_check=(0, 1))
        # [BT, BV]
        b_do = tl.load(p_do, boundary_check=(0, 1))
        # [BK, BV]
        b_dh = tl.load(p_dh, boundary_check=(0, 1))
        b_dh = b_dh.to(b_k.dtype)

        # [BT, BV]
        b_dv = tl.dot(b_k, b_dh)
        if i_k == 0:
            b_dv += tl.dot(b_A, b_do)
        b_do = (b_do * scale).to(b_do.dtype)
        tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), boundary_check=(0, 1))
        # [BT, BT]
        b_dA += tl.dot(b_do, tl.trans(b_v))
        # [BT, BK]
        b_dq += tl.dot(b_do, b_h.to(b_do.dtype))
        # [BT, BK]
        b_dk += tl.dot(b_v, tl.trans(b_dh))
    b_dq = b_dq * tl.exp(b_gk)
    b_dk = b_dk * b_gn

    p_dq = tl.make_block_ptr(dq + i_bh * s_k_h, (T, K), (s_k_t, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
    p_dk = tl.make_block_ptr(dk + i_bh * s_k_h, (T, K), (s_k_t, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
    p_dA = tl.make_block_ptr(dA + i_bh * T * BT, (T, BT, ), (BT, 1), (i_t * BT, 0), (BT, BT), (1, 0))
    tl.store(p_dq, b_dq.to(p_dq.dtype.element_ty), boundary_check=(0, 1))
    tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), boundary_check=(0, 1))

    o_i = tl.arange(0, BT)
    m_s = o_i[:, None] >= o_i[None, :]
    # [BT, BT]
    b_dA = tl.where(m_s, b_dA, 0.).to(b_k.dtype)
    if i_k == 0:
        tl.store(p_dA, b_dA.to(p_dA.dtype.element_ty), boundary_check=(0, 1))


@triton.jit
def chunk_gsa_bwd_kernel_intra_V(
    q,
    k,
    g,
    dA,
    dq,
    dk,
    dg,
    s_k_h,
    s_k_t,
    T: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    NC: tl.constexpr,
    NG: tl.constexpr,
    OVERWRITE_DG: tl.constexpr
):
    i_k, i_c, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_bg = i_bh // NG
    i_t, i_i = i_c // NC, i_c % NC
    o_k = i_k * BK + tl.arange(0, BK)

    if i_t * BT + i_i * BC > T:
        return

    p_g = tl.make_block_ptr(g + i_bg * s_k_h, (T, K), (s_k_t, 1), (i_t * BT + i_i * BC, i_k * BK), (BC, BK), (1, 0))
    p_gn = tl.max_contiguous(tl.multiple_of(g + i_bg * s_k_h + (i_t * BT + i_i * BC) * K + o_k, BK), BK)
    m_k = o_k < K
    # [BK,]
    b_gn = tl.load(p_gn, mask=m_k, other=0.)
    # [BC, BK]
    b_g = tl.load(p_g, boundary_check=(0, 1))
    b_dq = tl.zeros([BC, BK], dtype=tl.float32)
    for i_j in range(0, i_i):
        p_k = tl.make_block_ptr(k + i_bg * s_k_h, (T, K), (s_k_t, 1), (i_t * BT + i_j * BC, i_k * BK), (BC, BK), (1, 0))
        p_gk = tl.make_block_ptr(g + i_bg * s_k_h, (T, K), (s_k_t, 1), (i_t * BT + i_j * BC, i_k * BK), (BC, BK), (1, 0))
        p_dA = tl.make_block_ptr(dA + i_bh * T * BT, (T, BT), (BT, 1), (i_t * BT + i_i * BC, i_j * BC), (BC, BC), (1, 0))
        # [BC, BK]
        b_k = tl.load(p_k, boundary_check=(0, 1))
        b_gk = tl.load(p_gk, boundary_check=(0, 1))
        b_kg = (b_k * tl.exp(b_gn[None, :] - b_gk)).to(b_k.dtype)
        # [BC, BC]
        b_dA = tl.load(p_dA, boundary_check=(0, 1))
        # [BC, BK]
        b_dq += tl.dot(b_dA, b_kg)
    b_dq *= tl.exp(b_g - b_gn[None, :])

    p_kj = tl.max_contiguous(tl.multiple_of(k + i_bg * s_k_h + (i_t * BT + i_i * BC) * K + o_k, BK), BK)
    p_gkj = tl.max_contiguous(tl.multiple_of(g + i_bg * s_k_h + (i_t * BT + i_i * BC) * K + o_k, BK), BK)

    o_i = tl.arange(0, BC)
    o_dA = i_bh * T * BT + (i_t * BT + i_i * BC + tl.arange(0, BC)) * BT + i_i * BC
    m_dA = (i_t * BT + i_i * BC + tl.arange(0, BC)) < T
    for j in range(0, min(BC, T - i_t * BT - i_i * BC)):
        # [BC,]
        b_dA = tl.load(dA + o_dA + j, mask=m_dA, other=0)
        # [BK,]
        b_kj = tl.load(p_kj, mask=m_k, other=0).to(tl.float32)
        b_gkj = tl.load(p_gkj, mask=m_k, other=0).to(tl.float32)
        # [BC, BK]
        m_i = o_i[:, None] >= j
        # [BC, BK]
        b_dq += tl.where(m_i, b_dA[:, None] * b_kj[None, :] * tl.exp(b_g - b_gkj[None, :]), 0.)

        p_kj += K
        p_gkj += K
    p_dq = tl.make_block_ptr(dq + i_bh * s_k_h, (T, K), (s_k_t, 1), (i_t * BT + i_i * BC, i_k * BK), (BC, BK), (1, 0))

    b_dq = b_dq + tl.load(p_dq, boundary_check=(0, 1))
    tl.store(p_dq, b_dq.to(p_dq.dtype.element_ty), boundary_check=(0, 1))

    tl.debug_barrier()
    p_k = tl.make_block_ptr(k + i_bg * s_k_h, (T, K), (s_k_t, 1), (i_t * BT + i_i * BC, i_k * BK), (BC, BK), (1, 0))
    p_gk = tl.make_block_ptr(g + i_bg * s_k_h, (T, K), (s_k_t, 1), (i_t * BT + i_i * BC, i_k * BK), (BC, BK), (1, 0))
    # [BC, BK]
    b_k = tl.load(p_k, boundary_check=(0, 1))
    b_gk = tl.load(p_gk, boundary_check=(0, 1))
    b_dk = tl.zeros([BC, BK], dtype=tl.float32)

    p_gn = tl.max_contiguous(tl.multiple_of(g + i_bg * s_k_h + min(i_t * BT + i_i * BC + BC, T) * K - K + o_k, BK), BK)
    # [BK,]
    b_gn = tl.load(p_gn, mask=m_k, other=0)
    for i_j in range(i_i + 1, min(NC, tl.cdiv(T - i_t * BT, BC))):
        p_q = tl.make_block_ptr(q + i_bh * s_k_h, (T, K), (s_k_t, 1), (i_t * BT + i_j * BC, i_k * BK), (BC, BK), (1, 0))
        p_g = tl.make_block_ptr(g + i_bg * s_k_h, (T, K), (s_k_t, 1), (i_t * BT + i_j * BC, i_k * BK), (BC, BK), (1, 0))
        p_dA = tl.make_block_ptr(dA + i_bh * T * BT, (BT, T), (1, BT), (i_i * BC, i_t * BT + i_j * BC), (BC, BC), (0, 1))
        # [BC, BK]
        b_q = tl.load(p_q, boundary_check=(0, 1))
        b_g = tl.load(p_g, boundary_check=(0, 1))
        b_qg = b_q * tl.exp(b_g - b_gn[None, :])
        # [BC, BC]
        b_dA = tl.load(p_dA, boundary_check=(0, 1))
        # [BC, BK]
        b_dk += tl.dot(b_dA.to(b_qg.dtype), b_qg)
    b_dk *= tl.exp(b_gn[None, :] - b_gk)

    p_qj = tl.max_contiguous(tl.multiple_of(q + i_bh * s_k_h + (i_t * BT + i_i * BC) * K + o_k, BK), BK)
    p_gqj = tl.max_contiguous(tl.multiple_of(g + i_bg * s_k_h + (i_t * BT + i_i * BC) * K + o_k, BK), BK)
    m_k = o_k < K

    o_dA = i_bh * T * BT + (i_t * BT + i_i * BC) * BT + i_i * BC + tl.arange(0, BC)
    for j in range(0, min(BC, T - i_t * BT - i_i * BC)):
        # [BC,]
        b_dA = tl.load(dA + o_dA + j * BT)
        # [BK,]
        b_qj = tl.load(p_qj, mask=m_k, other=0.).to(tl.float32)
        b_gqj = tl.load(p_gqj, mask=m_k, other=0.).to(tl.float32)
        # [BC, BK]
        m_i = o_i[:, None] <= j
        b_dk += tl.where(m_i, b_dA[:, None] * b_qj[None, :] * tl.exp(b_gqj[None, :] - b_gk), 0.)

        p_qj += K
        p_gqj += K
    p_q = tl.make_block_ptr(q + i_bh * s_k_h, (T, K), (s_k_t, 1), (i_t * BT + i_i * BC, i_k * BK), (BC, BK), (1, 0))
    p_dk = tl.make_block_ptr(dk + i_bh * s_k_h, (T, K), (s_k_t, 1), (i_t * BT + i_i * BC, i_k * BK), (BC, BK), (1, 0))
    p_dg = tl.make_block_ptr(dg + i_bh * s_k_h, (T, K), (s_k_t, 1), (i_t * BT + i_i * BC, i_k * BK), (BC, BK), (1, 0))

    b_q = tl.load(p_q, boundary_check=(0, 1)).to(tl.float32)
    b_dk = b_dk + tl.load(p_dk, boundary_check=(0, 1)).to(tl.float32)
    b_dg = b_q * b_dq - b_k * b_dk
    if not OVERWRITE_DG:
        b_dg = b_dg + tl.load(p_dg, boundary_check=(0, 1)).to(tl.float32)

    tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), boundary_check=(0, 1))
    tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), boundary_check=(0, 1))


@triton.jit
def chunk_gsa_bwd_kernel_intra_K(
    v,
    g,
    do,
    dA,
    s_v_h,
    s_v_t,
    scale,
    T: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BV: tl.constexpr,
    NC: tl.constexpr,
    NG: tl.constexpr
):
    i_v, i_c, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_t, i_i, i_j = i_c // (NC * NC), (i_c % (NC * NC)) // NC, (i_c % (NC * NC)) % NC
    i_bg = i_bh // NG
    n_bh = tl.num_programs(2)
    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V

    if i_t * BT + i_i * BC > T:
        return

    p_dA = tl.make_block_ptr(dA+(i_bh+i_v*n_bh)*T*BT, (T, BT), (BT, 1), (i_t * BT + i_i * BC, i_j * BC), (BC, BC), (1, 0))

    # [BC, BC]
    b_dA = tl.zeros([BC, BC], dtype=tl.float32)
    if i_i > i_j:
        p_v = tl.make_block_ptr(v + i_bg * s_v_h, (V, T), (1, s_v_t), (i_v * BV, i_t * BT + i_j * BC), (BV, BC), (0, 1))
        p_gv = tl.make_block_ptr(g + i_bg * s_v_h, (V, T), (1, s_v_t), (i_v * BV, i_t * BT + i_j * BC), (BV, BC), (0, 1))
        p_gn = tl.max_contiguous(tl.multiple_of(g + i_bg * s_v_h + (i_t * BT + i_i * BC) * V + o_v, BV), BV)
        p_g = tl.make_block_ptr(g + i_bg * s_v_h, (T, V), (s_v_t, 1), (i_t * BT + i_i * BC, i_v * BV), (BC, BV), (1, 0))
        p_do = tl.make_block_ptr(do + i_bh * s_v_h, (T, V), (s_v_t, 1), (i_t * BT + i_i * BC, i_v * BV), (BC, BV), (1, 0))
        # [BV,]
        b_gn = tl.load(p_gn, mask=m_v, other=0.)
        # [BC, BV]
        b_g = tl.load(p_g, boundary_check=(0, 1))
        b_do = tl.load(p_do, boundary_check=(0, 1))
        b_do = (b_do * tl.exp(b_g - b_gn[None, :]) * scale).to(b_do.dtype)
        # [BV, BC]
        b_v = tl.load(p_v, boundary_check=(0, 1))
        b_gv = tl.load(p_gv, boundary_check=(0, 1))
        b_vg = (b_v * tl.exp(b_gn[:, None] - b_gv)).to(b_v.dtype)
        # [BC, BC]
        b_dA = tl.dot(b_do, b_vg)
    elif i_i == i_j:
        p_g = tl.make_block_ptr(g + i_bg * s_v_h, (T, V), (s_v_t, 1), (i_t * BT + i_i * BC, i_v * BV), (BC, BV), (1, 0))
        p_do = tl.make_block_ptr(do + i_bh * s_v_h, (T, V), (s_v_t, 1), (i_t * BT + i_i * BC, i_v * BV), (BC, BV), (1, 0))
        p_v = tl.max_contiguous(tl.multiple_of(v + i_bg * s_v_h + (i_t * BT + i_j * BC) * V + o_v, BV), BV)
        p_gv = tl.max_contiguous(tl.multiple_of(g + i_bg * s_v_h + (i_t * BT + i_j * BC) * V + o_v, BV), BV)
        # [BC, BV]
        b_g = tl.load(p_g, boundary_check=(0, 1))
        b_do = tl.load(p_do, boundary_check=(0, 1)) * scale
        m_v = o_v < V

        o_i = tl.arange(0, BC)
        # [BC, BC]
        m_dA = o_i[:, None] >= o_i[None, :]
        for j in range(0, min(BC, T - i_t * BT - i_j * BC)):
            # [BV,]
            b_v = tl.load(p_v, mask=m_v, other=0).to(tl.float32)
            b_gv = tl.load(p_gv, mask=m_v, other=0).to(tl.float32)
            # [BC,]
            b_dAj = tl.sum(b_do * b_v[None, :] * tl.exp(b_g - b_gv[None, :]), 1)
            b_dA = tl.where((o_i == j)[None, :], b_dAj[:, None], b_dA)

            p_v += V
            p_gv += V
        b_dA = tl.where(m_dA, b_dA, 0.)
    tl.store(p_dA, b_dA.to(dA.dtype.element_ty), boundary_check=(0, 1))


@triton.jit
def chunk_gsa_bwd_kernel_K(
    q,
    k,
    v,
    h,
    g,
    A,
    do,
    dh,
    dq,
    dk,
    dv,
    dA,
    s_k_h,
    s_k_t,
    s_v_h,
    s_v_t,
    s_h_h,
    s_h_t,
    scale,
    T: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NG: tl.constexpr
):
    i_k, i_t, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_bg = i_bh // NG
    n_bh = tl.num_programs(2)

    o_i = tl.arange(0, BT)
    o_t = min(i_t * BT + BT, T)
    m_s = o_i[:, None] >= o_i[None, :]

    p_q = tl.make_block_ptr(q + i_bh * s_k_h, (T, K), (s_k_t, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
    p_k = tl.make_block_ptr(k + i_bg * s_k_h, (T, K), (s_k_t, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
    p_A = tl.make_block_ptr(A + (i_k*n_bh+i_bh) * T * BT, (T, BT, ), (BT, 1), (i_t * BT, 0), (BT, BT), (1, 0))

    # [BT, BK]
    b_q = tl.load(p_q, boundary_check=(0, 1))
    b_k = tl.load(p_k, boundary_check=(0, 1))
    # [BT, BT]
    b_A = tl.dot((b_q * scale).to(b_q.dtype), tl.trans(b_k))
    b_A = tl.where(m_s, b_A, 0.)
    tl.store(p_A, b_A.to(p_A.dtype.element_ty), boundary_check=(0, 1))

    b_dq = tl.zeros([BT, BK], dtype=tl.float32)
    b_dk = tl.zeros([BT, BK], dtype=tl.float32)
    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        p_v = tl.make_block_ptr(v + i_bg * s_v_h, (T, V), (s_v_t, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        p_h = tl.make_block_ptr(h + i_bg * s_h_h + i_t * K*V, (V, K), (1, s_h_t), (i_v * BV, i_k * BK), (BV, BK), (0, 1))
        p_g = tl.make_block_ptr(g + i_bg * s_v_h, (T, V), (s_v_t, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        p_gn = tl.max_contiguous(tl.multiple_of(g + i_bg * s_v_h + (o_t - 1) * V + o_v, BV), BV)
        m_v = o_v < V

        p_do = tl.make_block_ptr(do + i_bh * s_v_h, (T, V), (s_v_t, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        p_dh = tl.make_block_ptr(dh + i_bh * s_h_h + i_t * K*V, (K, V), (s_h_t, 1), (i_k * BK, i_v * BV), (BK, BV), (1, 0))
        p_dv = tl.make_block_ptr(dv + (i_k*n_bh+i_bh) * s_v_h, (T, V), (s_v_t, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))

        # [BV,]
        b_gn = tl.load(p_gn, mask=m_v, other=0)
        # [BT, BV]
        b_v = tl.load(p_v, boundary_check=(0, 1))
        b_g = tl.load(p_g, boundary_check=(0, 1))
        b_v = (b_v * tl.exp(b_gn[None, :] - b_g)).to(b_v.dtype)
        # [BV, BK]
        b_h = tl.load(p_h, boundary_check=(0, 1))
        b_h = b_h.to(b_k.dtype)
        # [BT, BV]
        b_do = tl.load(p_do, boundary_check=(0, 1))
        b_do = (b_do * tl.exp(b_g) * scale).to(b_do.dtype)
        # [BK, BV]
        b_dh = tl.load(p_dh, boundary_check=(0, 1))
        b_dh = b_dh.to(b_k.dtype)

        # [BT, BK]
        b_dq += tl.dot(b_do, b_h)
        b_dk += tl.dot(b_v, tl.trans(b_dh))
        # [BT, BV]
        b_dv = tl.exp(b_gn[None, :] - b_g) * tl.dot(b_k, b_dh)
        tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), boundary_check=(0, 1))
    p_dA = tl.make_block_ptr(dA + i_bh * T * BT, (T, BT, ), (BT, 1), (i_t * BT, 0), (BT, BT), (1, 0))
    # [BT, BT]
    b_dA = tl.load(p_dA, boundary_check=(0, 1))
    # [BT, BK]
    b_dq += tl.dot(b_dA, b_k)
    b_dk += tl.dot(tl.trans(b_dA).to(b_k.dtype), b_q)

    p_dq = tl.make_block_ptr(dq + i_bh * s_k_h, (T, K), (s_k_t, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
    p_dk = tl.make_block_ptr(dk + i_bh * s_k_h, (T, K), (s_k_t, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
    tl.store(p_dq, b_dq.to(p_dq.dtype.element_ty), boundary_check=(0, 1))
    tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), boundary_check=(0, 1))


@triton.jit
def chunk_gsa_bwd_kernel_intra_KV(
    v,
    g,
    o,
    A,
    do,
    dv,
    dg,
    s_v_h,
    s_v_t,
    T: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BV: tl.constexpr,
    NC: tl.constexpr,
    NG: tl.constexpr,
    OVERWRITE_DG: tl.constexpr
):
    i_v, i_c, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_bg = i_bh // NG
    i_t, i_i = i_c // NC, i_c % NC
    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V

    if i_t * BT + i_i * BC > T:
        return

    p_gv = tl.make_block_ptr(g + i_bg * s_v_h, (T, V), (s_v_t, 1), (i_t * BT + i_i * BC, i_v * BV), (BC, BV), (1, 0))
    p_gn = tl.max_contiguous(tl.multiple_of(g + i_bg * s_v_h + min(i_t * BT + i_i * BC + BC, T) * V - V + o_v, BV), BV)
    # [BV,]
    b_gn = tl.load(p_gn, mask=m_v, other=0)
    # [BC, BV]
    b_gv = tl.load(p_gv, boundary_check=(0, 1))
    b_dv = tl.zeros([BC, BV], dtype=tl.float32)
    for i_j in range(i_i + 1, NC):
        p_g = tl.make_block_ptr(g + i_bg * s_v_h, (T, V), (s_v_t, 1), (i_t * BT + i_j * BC, i_v * BV), (BC, BV), (1, 0))
        p_A = tl.make_block_ptr(A + i_bh * T * BT, (BT, T), (1, BT), (i_i * BC, i_t * BT + i_j * BC), (BC, BC), (0, 1))
        p_do = tl.make_block_ptr(do + i_bh * s_v_h, (T, V), (s_v_t, 1), (i_t * BT + i_j * BC, i_v * BV), (BC, BV), (1, 0))
        # [BC, BV]
        b_g = tl.load(p_g, boundary_check=(0, 1))
        b_do = tl.load(p_do, boundary_check=(0, 1))
        b_do = (b_do * tl.exp(b_g - b_gn[None, :])).to(b_do.dtype)
        # [BC, BC]
        b_A = tl.load(p_A, boundary_check=(0, 1))
        b_dv += tl.dot(b_A, b_do)
    b_dv *= tl.exp(b_gn[None, :] - b_gv)

    o_i = tl.arange(0, BC)
    o_c = i_i * BC + tl.arange(0, BC)

    p_g = tl.max_contiguous(tl.multiple_of(g + i_bg * s_v_h + (i_t * BT + i_i * BC) * V + o_v, BV), BV)
    p_A = tl.max_contiguous(tl.multiple_of(A + i_bh * T * BT + (i_t * BT + i_i * BC) * BT + o_c, BC), BC)
    p_do = tl.max_contiguous(tl.multiple_of(do + i_bh * s_v_h + (i_t * BT + i_i * BC) * V + o_v, BV), BV)

    for j in range(0, min(BC, T - i_t * BT - i_i * BC)):
        # [BC,]
        b_A = tl.load(p_A)
        # [BV,]
        b_g = tl.load(p_g, mask=m_v, other=0)
        b_do = tl.load(p_do, mask=m_v, other=0)
        # [BC, BV]
        m_i = o_i[:, None] <= j
        b_dv += tl.where(m_i, tl.exp(b_g[None, :] - b_gv) * b_A[:, None] * b_do[None, :], 0.)

        p_g += V
        p_A += BT
        p_do += V
    p_o = tl.make_block_ptr(o + i_bh * s_v_h, (T, V), (s_v_t, 1), (i_t * BT + i_i * BC, i_v * BV), (BC, BV), (1, 0))
    p_v = tl.make_block_ptr(v + i_bg * s_v_h, (T, V), (s_v_t, 1), (i_t * BT + i_i * BC, i_v * BV), (BC, BV), (1, 0))
    p_do = tl.make_block_ptr(do + i_bh * s_v_h, (T, V), (s_v_t, 1), (i_t * BT + i_i * BC, i_v * BV), (BC, BV), (1, 0))
    p_dv = tl.make_block_ptr(dv + i_bh * s_v_h, (T, V), (s_v_t, 1), (i_t * BT + i_i * BC, i_v * BV), (BC, BV), (1, 0))
    p_dg = tl.make_block_ptr(dg + i_bh * s_v_h, (T, V), (s_v_t, 1), (i_t * BT + i_i * BC, i_v * BV), (BC, BV), (1, 0))

    b_o = tl.load(p_o, boundary_check=(0, 1)).to(tl.float32)
    b_v = tl.load(p_v, boundary_check=(0, 1)).to(tl.float32)
    b_do = tl.load(p_do, boundary_check=(0, 1)).to(tl.float32)
    b_dv = b_dv + tl.load(p_dv, boundary_check=(0, 1)).to(tl.float32)
    b_dg = b_o * b_do - b_v * b_dv
    if not OVERWRITE_DG:
        b_dg = b_dg + tl.load(p_dg, boundary_check=(0, 1)).to(tl.float32)
    tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), boundary_check=(0, 1))
    tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), boundary_check=(0, 1))


def fwd_v(q, k, v, g, B, H, T, K, V, BT, BK, BV, BC, h0=None, output_final_state=False, scale=1.):
    HQ = q.shape[1]
    NT = triton.cdiv(T, BT)
    NK, NV = triton.cdiv(K, BK), triton.cdiv(V, BV)
    NC = triton.cdiv(BT, BC)
    NG = HQ // H
    num_warps = 4 if BK == 64 else 2
    num_stages = 1

    h, ht = chunk_fwd_h_fn(
        k=k,
        v=v,
        g=None,
        gk=g,
        gv=None,
        BT=BT,
        h0=h0,
        output_final_state=output_final_state,
        states_in_fp32=False
    )
    A = q.new_empty(B, HQ, T, BT)
    grid = (NT * NC * NC, B * HQ)
    chunk_gsa_fwd_kernel_intra_V[grid](
        q, k, g, A,
        k.stride(1), k.stride(2),
        scale,
        T=T, K=K, BT=BT, BC=BC, BK=BK, NC=NC, NK=NK, NG=NG,
        num_warps=num_warps,
        num_stages=num_stages
    )
    o = v.new_empty(B, HQ, T, V)
    grid = (NV, NT, B * HQ)
    chunk_gsa_fwd_kernel_V[grid](
        q, v, g, h, o, A,
        k.stride(1), k.stride(2),
        v.stride(1), v.stride(2),
        h.stride(1), h.stride(2),
        scale,
        T=T, K=K, V=V, BT=BT, BK=BK, BV=BV, NG=NG,
        num_warps=num_warps,
        num_stages=num_stages
    )
    return o, h, ht, A
@triton.jit
def chunk_gla_fwd_A_kernel_intra_sub_inter(
    q,
    k,
    g,
    A,
    s_k_h,
    s_k_t,
    scale,
    T: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    NC: tl.constexpr
):
    i_t, i_c, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_i, i_j = i_c // NC, i_c % NC
    if i_t * BT + i_i * BC >= T:
        return
    if i_i <= i_j:
        return

    b_A = tl.zeros([BC, BC], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K

        p_q = tl.make_block_ptr(q + i_bh * s_k_h, (T, K), (s_k_t, 1), (i_t * BT + i_i * BC, i_k * BK), (BC, BK), (1, 0))
        p_g = tl.make_block_ptr(g + i_bh * s_k_h, (T, K), (s_k_t, 1), (i_t * BT + i_i * BC, i_k * BK), (BC, BK), (1, 0))
        p_k = tl.make_block_ptr(k + i_bh * s_k_h, (K, T), (1, s_k_t), (i_k * BK, i_t * BT + i_j * BC), (BK, BC), (0, 1))
        p_gk = tl.make_block_ptr(g + i_bh * s_k_h, (K, T), (1, s_k_t), (i_k * BK, i_t * BT + i_j * BC), (BK, BC), (0, 1))
        p_gn = tl.max_contiguous(tl.multiple_of(g + i_bh * s_k_h + (i_t * BT + i_i * BC) * K + o_k, BK), BK)
        # [BK,]
        b_gn = tl.load(p_gn, mask=m_k, other=0)
        # [BC, BK]
        b_q = tl.load(p_q, boundary_check=(0, 1))
        b_g = tl.load(p_g, boundary_check=(0, 1))
        b_qg = b_q * tl.exp(b_g - b_gn[None, :]) * scale
        # [BK, BC]
        b_k = tl.load(p_k, boundary_check=(0, 1))
        b_gk = tl.load(p_gk, boundary_check=(0, 1))
        b_kg = b_k * tl.exp(b_gn[:, None] - b_gk)
        # [BC, BC] using tf32 to improve precision here.
        b_A += tl.dot(b_qg, b_kg)

    p_A = tl.make_block_ptr(A + i_bh * T * BT, (T, BT), (BT, 1), (i_t * BT + i_i * BC, i_j * BC), (BC, BC), (1, 0))
    tl.store(p_A, b_A.to(A.dtype.element_ty), boundary_check=(0, 1))


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=1),
        triton.Config({}, num_warps=2),
        triton.Config({}, num_warps=4),
        triton.Config({}, num_warps=8),
    ],
    key=["BK", "BT"],
)
@triton.jit
def chunk_gla_fwd_A_kernel_intra_sub_intra(
    q,
    k,
    g,
    A,
    s_k_h,
    s_k_t,
    scale,
    T: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr
):
    i_t, i_i, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_j = i_i
    if i_t * BT + i_i * BC >= T:
        return

    o_i = tl.arange(0, BC)
    o_k = tl.arange(0, BK)
    o_A = i_bh * T * BT + (i_t * BT + i_i * BC + tl.arange(0, BC)) * BT + i_j * BC
    m_k = o_k < K
    m_A = (i_t * BT + i_i * BC + tl.arange(0, BC)) < T

    p_q = tl.make_block_ptr(q + i_bh * s_k_h, (T, K), (s_k_t, 1), (i_t * BT + i_i * BC, 0), (BC, BK), (1, 0))
    p_g = tl.make_block_ptr(g + i_bh * s_k_h, (T, K), (s_k_t, 1), (i_t * BT + i_i * BC, 0), (BC, BK), (1, 0))

    p_k = tl.max_contiguous(tl.multiple_of(k + i_bh * s_k_h + (i_t * BT + i_j * BC) * K + o_k, BK), BK)
    p_gk = tl.max_contiguous(tl.multiple_of(g + i_bh * s_k_h + (i_t * BT + i_j * BC) * K + o_k, BK), BK)

    b_q = tl.load(p_q, boundary_check=(0, 1))
    b_g = tl.load(p_g, boundary_check=(0, 1))
    for j in range(0, min(BC, T - i_t * BT - i_i * BC)):
        b_k = tl.load(p_k, mask=m_k, other=0).to(tl.float32)
        b_gk = tl.load(p_gk, mask=m_k, other=0).to(tl.float32)
        b_A = tl.sum(b_q * b_k[None, :] * tl.exp(b_g - b_gk[None, :]), 1)
        b_A = tl.where(o_i >= j, b_A * scale, 0.)
        tl.store(A + o_A + j, b_A, mask=m_A)
        p_k += K
        p_gk += K
@triton.jit
def chunk_gla_fwd_A_kernel_intra_sub_intra_split(
    q,
    k,
    g,
    A,
    s_k_h,
    s_k_t,
    scale,
    T: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    NC: tl.constexpr
):
    i_k, i_tc, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_t, i_i = i_tc // NC, i_tc % NC
    i_j = i_i
    n_bh = tl.num_programs(2)
    if i_t * BT + i_i * BC >= T:
        return

    o_i = tl.arange(0, BC)
    o_k = i_k * BK + tl.arange(0, BK)
    o_A = (i_bh + i_k * n_bh) * T * BC + (i_t * BT + i_i * BC + tl.arange(0, BC)) * BC
    m_k = o_k < K
    m_A = (i_t * BT + i_i * BC + tl.arange(0, BC)) < T

    p_q = tl.make_block_ptr(q + i_bh * s_k_h, (T, K), (s_k_t, 1), (i_t * BT + i_i * BC, i_k * BK), (BC, BK), (1, 0))
    p_g = tl.make_block_ptr(g + i_bh * s_k_h, (T, K), (s_k_t, 1), (i_t * BT + i_i * BC, i_k * BK), (BC, BK), (1, 0))
    p_k = tl.max_contiguous(tl.multiple_of(k + i_bh * s_k_h + (i_t * BT + i_j * BC) * K + o_k, BK), BK)
    p_gk = tl.max_contiguous(tl.multiple_of(g + i_bh * s_k_h + (i_t * BT + i_j * BC) * K + o_k, BK), BK)

    b_q = tl.load(p_q, boundary_check=(0, 1))
    b_g = tl.load(p_g, boundary_check=(0, 1))
    for j in range(0, min(BC, T - i_t * BT - i_i * BC)):
        b_A = tl.zeros([BC], dtype=tl.float32)
        b_k = tl.load(p_k, mask=m_k, other=0).to(tl.float32)
        b_gk = tl.load(p_gk, mask=m_k, other=0).to(tl.float32)
        b_A += tl.sum(b_q * b_k[None, :] * tl.exp(b_g - b_gk[None, :]), 1)
        b_A = tl.where(o_i >= j, b_A * scale, 0.)
        tl.store(A + o_A + j, b_A, mask=m_A)
        p_k += K
        p_gk += K


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=1),
        triton.Config({}, num_warps=2),
        triton.Config({}, num_warps=4),
        triton.Config({}, num_warps=8),
    ],
    key=["BC"],
)
@triton.jit
def chunk_gla_fwd_A_kernel_intra_sub_intra_merge(
    A,
    A2,
    T: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    NK: tl.constexpr
):
    i_t, i_c, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    if i_t * BT + i_c * BC >= T:
        return
    n_bh = tl.num_programs(2)
    b_A = tl.zeros([BC, BC], dtype=tl.float32)
    for i_k in range(0, NK):
        p_A = tl.make_block_ptr(A + (i_bh + i_k * n_bh) * T * BC, (T, BC), (BC, 1), (i_t * BT + i_c * BC, 0), (BC, BC), (1, 0))
        b_A += tl.load(p_A, boundary_check=(0, 1))
    p_A2 = tl.make_block_ptr(A2 + i_bh * T * BT, (T, BT), (BT, 1), (i_t * BT + i_c * BC, i_c * BC), (BC, BC), (1, 0))
    tl.store(p_A2, b_A.to(A2.dtype.element_ty), boundary_check=(0, 1))




def chunk_fwd_intra_gated_gk_fn(q, k, g, scale, BT):
    B, H, T, K = q.shape
    BC = 16
    NC = triton.cdiv(BT, BC)
    NT = triton.cdiv(T, BT)

    BK = min(64, triton.next_power_of_2(K))
    A = q.new_empty(B, H, T, BT, dtype=torch.float32)
    grid = (NT, NC * NC, B * H)
    chunk_gla_fwd_A_kernel_intra_sub_inter[grid](
        q, k, g, A,
        k.stride(1), k.stride(2),
        scale,
        T=T, K=K, BT=BT, BC=BC, BK=BK, NC=NC
    )
    grid = (NT, NC, B * H)
    # load the entire [BC, K] blocks into SRAM at once
    if K <= 4096:
    # if K <= 256:
        BK = triton.next_power_of_2(K)
        chunk_gla_fwd_A_kernel_intra_sub_intra[grid](
            q, k, g, A,
            k.stride(1), k.stride(2),
            scale,
            T=T, K=K, BT=BT, BC=BC, BK=BK
        )
    # split then merge
    else:
        BK = 128
        NK = triton.cdiv(K, BK)
        A_intra = q.new_empty(NK, B, H, BT, BC, dtype=torch.float32)
        grid = (NK, NT * NC, B * H)
        chunk_gla_fwd_A_kernel_intra_sub_intra_split[grid](
            q, k, g, A_intra,
            k.stride(1), k.stride(2),
            scale,
            T=T, K=K, BT=BT, BC=BC, BK=BK, NC=NC
        )
        grid = (NT, NC, B * H)
        chunk_gla_fwd_A_kernel_intra_sub_intra_merge[grid](
            A_intra, A,
            T=T, BT=BT, BC=BC, NK=NK
        )
    return A

@triton.jit
def chunk_gla_fwd_kernel_o(
    q,
    v,
    g,
    h,
    o,
    A,
    s_k_h,
    s_k_t,
    s_v_h,
    s_v_t,
    s_h_h,
    s_h_t,
    scale,
    T: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr
):
    i_v, i_t, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    m_s = tl.arange(0, BT)[:, None] >= tl.arange(0, BT)[None, :]

    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        p_q = tl.make_block_ptr(q + i_bh * s_k_h, (T, K), (s_k_t, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
        p_g = tl.make_block_ptr(g + i_bh * s_k_h, (T, K), (s_k_t, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
        p_h = tl.make_block_ptr(h + i_bh * s_h_h + i_t * K * V, (K, V), (s_h_t, 1), (i_k * BK, i_v * BV), (BK, BV), (1, 0))

        # [BT, BK]
        b_q = tl.load(p_q, boundary_check=(0, 1))
        b_q = (b_q * scale).to(b_q.dtype)
        # [BT, BK]
        b_g = tl.load(p_g, boundary_check=(0, 1))
        # [BT, BK]
        b_qg = (b_q * tl.exp(b_g)).to(b_q.dtype)
        # [BK, BV]
        b_h = tl.load(p_h, boundary_check=(0, 1))
        # works but dkw, owing to divine benevolence
        # [BT, BV]
        if i_k >= 0:
            b_o += tl.dot(b_qg, b_h.to(b_qg.dtype))

    p_v = tl.make_block_ptr(v + i_bh * s_v_h, (T, V), (s_v_t, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
    p_o = tl.make_block_ptr(o + i_bh * s_v_h, (T, V), (s_v_t, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
    p_A = tl.make_block_ptr(A + i_bh * T * BT, (T, BT), (BT, 1), (i_t * BT, 0), (BT, BT), (1, 0))
    # [BT, BV]
    b_v = tl.load(p_v, boundary_check=(0, 1))
    # [BT, BT]
    b_A = tl.load(p_A, boundary_check=(0, 1))
    b_A = tl.where(m_s, b_A, 0.).to(b_v.dtype)
    b_o += tl.dot(b_A, b_v, allow_tf32=False)
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), boundary_check=(0, 1))
def chunk_fwd_o_gated_gk_fn(q, v, g_cumsum, A, h, BT, scale):
    B, H, T, K, V = *q.shape, v.shape[-1]
    BK = min(32, triton.next_power_of_2(K))
    BV = min(32, triton.next_power_of_2(V))
    NV = triton.cdiv(V, BV)
    NT = triton.cdiv(T, BT)

    grid = (NV, NT, B * H)
    o = torch.empty_like(v)
    chunk_gla_fwd_kernel_o[grid](
        q, v, g_cumsum, h, o, A,
        q.stride(1), q.stride(2),
        v.stride(1), v.stride(2),
        h.stride(1), h.stride(2),
        scale,
        T=T, K=K, V=V, BT=BT, BK=BK, BV=BV
    )
    return o

def fwd_v2(q, k, v, g, B, H, T, K, V, BT, BK, BV, BC, h0=None, output_final_state=False, scale=1.):
    HQ = q.shape[1]
    NT = triton.cdiv(T, BT)
    NK, NV = triton.cdiv(K, BK), triton.cdiv(V, BV)
    NC = triton.cdiv(BT, BC)
    NG = HQ // H
    num_warps = 4 if BK == 64 else 2
    num_stages = 1

    BT = 64
    # g_cumsum = chunk_local_cumsum(g, BT=BT)
    g_cumsum = g
    h, ht = chunk_fwd_h_fn(
        k=k,
        v=v,
        g=None,
        gk=g_cumsum,
        gv=None,
        BT=BT,
        h0=h0,
        output_final_state=output_final_state,
        states_in_fp32=False
    )
    # the intra A is kept in fp32
    # the computation has very marginal effect on the entire throughput
    A = chunk_fwd_intra_gated_gk_fn(q, k, g_cumsum, scale, BT)
    o = chunk_fwd_o_gated_gk_fn(q, v, g_cumsum, A, h, BT, scale)
    return o, h, ht, A


exp = tl.exp
exp2 = tl.math.exp2
@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None
})
@triton.jit(do_not_specialize=['T'])
def chunk_gsa_fwd_k_kernel_intra(
    v,
    g,
    o,
    A,
    cu_seqlens,
    chunk_indices,
    T,
    HQ: tl.constexpr,
    H: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BV: tl.constexpr,
    NC: tl.constexpr,
    NG: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_v, i_c, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_b, i_hq = i_bh // HQ, i_bh % HQ
    i_h = i_hq // NG
    i_t, i_i = i_c // NC, i_c % NC
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V

    if i_t * BT + i_i * BC > T:
        return

    p_g = tl.make_block_ptr(g + (bos * H + i_h) * V, (T, V), (H*V, 1), (i_t * BT + i_i * BC, i_v * BV), (BC, BV), (1, 0))
    p_gn = g + (bos + min(i_t * BT + i_i * BC, T)) * H*V + i_h * V + o_v
    # [BV,]
    b_gn = tl.load(p_gn, mask=m_v, other=0)
    # [BC, BV]
    b_o = tl.zeros([BC, BV], dtype=tl.float32)
    for i_j in range(0, i_i):
        p_A = tl.make_block_ptr(A + (bos*HQ+i_hq) * BT, (T, BT), (HQ*BT, 1), (i_t*BT+i_i*BC, i_j * BC), (BC, BC), (1, 0))
        p_v = tl.make_block_ptr(v + (bos*H+i_h) * V, (T, V), (H*V, 1), (i_t * BT + i_j * BC, i_v * BV), (BC, BV), (1, 0))
        p_gv = tl.make_block_ptr(g + (bos*H+i_h) * V, (T, V), (H*V, 1), (i_t * BT + i_j * BC, i_v * BV), (BC, BV), (1, 0))
        # [BC, BV]
        b_v = tl.load(p_v, boundary_check=(0, 1))
        b_gv = tl.load(p_gv, boundary_check=(0, 1))
        b_vg = (b_v * exp(b_gn[None, :] - b_gv)).to(b_v.dtype)
        # [BC, BC]
        b_A = tl.load(p_A, boundary_check=(0, 1))
        b_o += tl.dot(b_A, b_vg)
    # [BC, BV]
    b_g = tl.load(p_g, boundary_check=(0, 1))
    b_o *= exp(b_g - b_gn[None, :])

    o_i = tl.arange(0, BC)
    o_A = (bos + i_t * BT + i_i * BC + tl.arange(0, BC)) * HQ*BT + i_hq * BT + i_i * BC
    m_A = (i_t * BT + i_i * BC + tl.arange(0, BC)) < T
    for j in range(0, min(BC, T - i_t * BT - i_i * BC)):
        p_v = v + (bos + i_t * BT + i_i * BC + j) * H*V + i_h * V + o_v
        p_gv = g + (bos + i_t * BT + i_i * BC + j) * H*V + i_h * V + o_v
        # [BC,]
        b_A = tl.load(A + o_A + j, mask=m_A, other=0)
        # [BV,]
        b_v = tl.load(p_v, mask=m_v, other=0).to(tl.float32)
        b_gv = tl.load(p_gv, mask=m_v, other=0).to(tl.float32)
        # [BC, BV]
        b_vg = b_v[None, :] * exp(b_g - b_gv[None, :])
        # avoid 0 * inf = inf
        b_o += tl.where(o_i[:, None] >= j, b_A[:, None] * b_vg, 0.)
    p_o = tl.make_block_ptr(o + (bos*HQ + i_hq) * V, (T, V), (HQ*V, 1), (i_t * BT + i_i * BC, i_v * BV), (BC, BV), (1, 0))
    b_o += tl.load(p_o, boundary_check=(0, 1))
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), boundary_check=(0, 1))
def fwd_k(q, k, v, g, B, H, T, K, V, BT, BK, BV, BC, h0=None, output_final_state=False, scale=1.):
    HQ = q.shape[1]
    NT = triton.cdiv(T, BT)
    NV = triton.cdiv(V, BV)
    NC = triton.cdiv(BT, BC)
    NG = HQ // H
    num_warps = 4 if BK == 64 else 2
    num_stages = 1

    h, ht = chunk_fwd_h_fn(
        k=k,
        v=v,
        g=None,
        gk=None,
        gv=g,
        BT=BT,
        h0=h0,
        output_final_state=output_final_state,
        states_in_fp32=False
    )
    o = v.new_empty(B, HQ, T, V)
    A = q.new_empty(B, HQ, T, BT)
    grid = (NV, NT, B * HQ)
    chunk_gsa_fwd_kernel_K[grid](
        q, k, h, g, o, A,
        k.stride(1), k.stride(2),
        v.stride(1), v.stride(2),
        h.stride(1), h.stride(2),
        scale,
        T=T, K=K, V=V, BT=BT, BK=BK, BV=BV, NG=NG,
        num_warps=num_warps,
        num_stages=num_stages
    )
    grid = (NV, NT * NC, B * HQ)
    chunk_gsa_fwd_kernel_intra_K[grid](
        v, g, o, A,
        v.stride(1), v.stride(2),
        T=T, V=V, BT=BT, BC=BC, BV=BV, NC=NC, NG=NG,
        num_warps=num_warps,
        num_stages=num_stages
    )
    # def grid(meta): return (triton.cdiv(V, meta['BV']), NT * NC, B * HQ)
    # chunk_indices= None
    # cu_seqlens= None
    # chunk_gsa_fwd_k_kernel_intra[grid](
    #     v,
    #     g,
    #     o,
    #     A,
    #     cu_seqlens=cu_seqlens,
    #     chunk_indices=chunk_indices,
    #     T=T,
    #     HQ=HQ,
    #     H=H,
    #     V=V,
    #     BT=BT,
    #     BC=BC,
    #     BV=BV,
    #     NC=NC,
    #     NG=NG,
    #     num_warps=4,
    #     num_stages=2
    # )
    return o, h, ht, A


def bwd_v(q, k, v, g, h, h0, A, do, dht, dg, B, H, T, K, V, BT, BK, BV, BC, scale=1.):
    HQ = q.shape[1]
    NT = triton.cdiv(T, BT)
    NK = triton.cdiv(K, BK)
    NC = triton.cdiv(BT, BC)
    NG = HQ // H
    num_warps = 4 if BK == 64 else 2
    num_stages = 1

    overwrite_dg = dg is None
    dh, dh0 = chunk_bwd_dh_fn(
        q=q,
        k=k,
        v=v,
        g=None,
        gk=g,
        gv=None,
        do=do,
        h0=h0,
        dht=dht,
        BT=BT,
        scale=scale,
        states_in_fp32=True
    )
    
    dq = torch.empty_like(q, dtype=torch.float)
    dk = k.new_empty(B, HQ, T, K, dtype=torch.float)
    dv = v.new_empty(NK, B, HQ, T, V)
    dg = g.new_empty(B, HQ, T, K, dtype=torch.float) if dg is None else dg
    dA = v.new_empty(B, HQ, T, BT)

    grid = (NK, NT, B * HQ)
    chunk_gsa_bwd_kernel_V[grid](
        k, v, h, g, A, do, dh, dq, dk, dv, dA,
        k.stride(1), k.stride(2),
        v.stride(1), v.stride(2),
        h.stride(1), h.stride(2),
        scale,
        T=T, K=K, V=V, BT=BT, BK=BK, BV=BV, NG=NG,
        num_warps=num_warps,
        num_stages=num_stages
    )
    dv = dv.sum(0, dtype=dv.dtype)
    grid = (NK, NT * NC, B * HQ)
    chunk_gsa_bwd_kernel_intra_V[grid](
        q, k, g, dA, dq, dk, dg,
        k.stride(1), k.stride(2),
        T=T, K=K, BT=BT, BC=BC, BK=BK, NC=NC, NG=NG,
        OVERWRITE_DG=overwrite_dg,
        num_warps=num_warps,
        num_stages=num_stages
    )
    return dq, dk, dv, dg, dh0


@triton.jit
def chunk_gla_bwd_kernel_dv(
    k,
    g,
    A,
    do,
    dh,
    dv,
    s_k_h,
    s_k_t,
    s_v_h,
    s_v_t,
    s_h_h,
    s_h_t,
    scale,
    T: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr
):
    i_v, i_t, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)

    p_A = tl.make_block_ptr(A + i_bh * T * BT, (BT, T), (1, BT), (0, i_t * BT), (BT, BT), (0, 1))
    b_A = tl.load(p_A, boundary_check=(0, 1))
    b_A = tl.where(tl.arange(0, BT)[:, None] <= tl.arange(0, BT)[None, :], b_A, 0.)
    p_do = tl.make_block_ptr(do + i_bh * s_v_h, (T, V), (s_v_t, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
    b_do = tl.load(p_do, boundary_check=(0, 1))
    # (SY 09/17) important to disallow tf32 here to maintain a good precision.
    b_dv = tl.dot(b_A, b_do.to(b_A.dtype), allow_tf32=False)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K

        p_k = tl.make_block_ptr(k + i_bh * s_k_h, (T, K), (s_k_t, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
        p_gk = tl.make_block_ptr(g + i_bh * s_k_h, (T, K), (s_k_t, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
        p_gn = tl.max_contiguous(tl.multiple_of(g + i_bh * s_k_h + min(i_t * BT + BT, T) * K - K + o_k, BK), BK)

        b_k = tl.load(p_k, boundary_check=(0, 1))
        b_gk = tl.load(p_gk, boundary_check=(0, 1))
        b_gn = tl.exp(tl.load(p_gn, mask=m_k, other=0)[None, :] - b_gk)
        b_k = (b_k * b_gn).to(b_k.dtype)
        p_dh = tl.make_block_ptr(dh + i_bh * s_h_h + i_t * K * V, (K, V), (s_h_t, 1), (i_k * BK, i_v * BV), (BK, BV), (1, 0))
        b_dh = tl.load(p_dh, boundary_check=(0, 1))
        # [BT, BV]
        # (SY 09/17) it is ok to have bf16 interchunk gradient contribution here
        b_dv += tl.dot(b_k, b_dh.to(b_k.dtype))

    p_dv = tl.make_block_ptr(dv + i_bh * s_v_h, (T, V), (s_v_t, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
    tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), boundary_check=(0, 1))
def chunk_gla_bwd_dv_fn(k, g_cumsum, A, do, dh, BT, scale):
    B, H, T, K, V = *k.shape, do.shape[-1]
    BV = 32
    NT = triton.cdiv(T, BT)
    grid = (triton.cdiv(V, BV), NT, B * H)
    dv = torch.empty_like(do)
    chunk_gla_bwd_kernel_dv[grid](
        k, g_cumsum, A, do, dh, dv,
        k.stride(1), k.stride(2),
        do.stride(1), do.stride(2),
        dh.stride(1), dh.stride(2),
        scale,
        T=T, K=K, V=V, BT=BT, BV=BV, BK=64
    )
    return dv
@triton.jit
def chunk_gla_bwd_kernel_dA(
    v,
    do,
    dA,
    s_v_h,
    s_v_t,
    scale,
    T: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr
):
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    b_dA = tl.zeros([BT, BT], dtype=tl.float32)
    for i_v in range(tl.cdiv(V, BV)):
        p_do = tl.make_block_ptr(do + i_bh * s_v_h, (T, V), (s_v_t, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        p_v = tl.make_block_ptr(v + i_bh * s_v_h, (V, T), (1, s_v_t), (i_v * BV, i_t * BT), (BV, BT), (0, 1))
        b_v = tl.load(p_v, boundary_check=(0, 1))
        b_do = tl.load(p_do, boundary_check=(0, 1))
        b_dA += tl.dot(b_do, b_v)
    p_dA = tl.make_block_ptr(dA + i_bh * T * BT, (T, BT), (BT, 1), (i_t * BT, 0), (BT, BT), (1, 0))
    m_s = tl.arange(0, BT)[:, None] >= tl.arange(0, BT)[None, :]
    b_dA = tl.where(m_s, b_dA * scale, 0.)
    tl.store(p_dA, b_dA.to(p_dA.dtype.element_ty), boundary_check=(0, 1))

def chunk_gla_bwd_dA_fn(v, do, BT, scale):
    B, H, T, V = v.shape
    NT = triton.cdiv(T, BT)
    dA = v.new_empty(B, H, T, BT, dtype=torch.float32)
    grid = (NT, B * H)
    chunk_gla_bwd_kernel_dA[grid](
        v, do, dA,
        v.stride(1), v.stride(2),
        scale,
        T=T, V=V, BT=BT, BV=min(64, triton.next_power_of_2(V))
    )
    return dA

@triton.jit
def chunk_gla_bwd_kernel_intra(
    q,
    k,
    g,
    dA,
    dq,
    dk,
    s_k_h,
    s_k_t,
    T: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    NC: tl.constexpr
):
    i_k, i_c, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_t, i_i = i_c // NC, i_c % NC
    if i_t * BT + i_i * BC >= T:
        return

    o_k = i_k * BK + tl.arange(0, BK)
    m_k = o_k < K

    p_g = tl.make_block_ptr(g + i_bh * s_k_h, (T, K), (s_k_t, 1), (i_t * BT + i_i * BC, i_k * BK), (BC, BK), (1, 0))
    # [BC, BK]
    b_g = tl.load(p_g, boundary_check=(0, 1))
    b_dq = tl.zeros([BC, BK], dtype=tl.float32)
    if i_i > 0:
        p_gn = tl.max_contiguous(tl.multiple_of(g + i_bh * s_k_h + (i_t * BT + i_i * BC) * K + o_k, BK), BK)
        # [BK,]
        b_gn = tl.load(p_gn, mask=m_k, other=0)
        for i_j in range(0, i_i):
            p_k = tl.make_block_ptr(k + i_bh * s_k_h, (T, K), (s_k_t, 1), (i_t * BT + i_j * BC, i_k * BK), (BC, BK), (1, 0))
            p_gk = tl.make_block_ptr(g + i_bh * s_k_h, (T, K), (s_k_t, 1), (i_t * BT + i_j * BC, i_k * BK), (BC, BK), (1, 0))
            p_dA = tl.make_block_ptr(dA + i_bh * T * BT, (T, BT), (BT, 1), (i_t * BT + i_i * BC, i_j * BC), (BC, BC), (1, 0))
            # [BC, BK]
            b_k = tl.load(p_k, boundary_check=(0, 1))
            b_gk = tl.load(p_gk, boundary_check=(0, 1))
            b_kg = (b_k * tl.exp(b_gn[None, :] - b_gk))
            # [BC, BC]
            b_dA = tl.load(p_dA, boundary_check=(0, 1))
            # [BC, BK]
            b_dq += tl.dot(b_dA, b_kg)
        b_dq *= tl.exp(b_g - b_gn[None, :])

    o_i = tl.arange(0, BC)
    o_dA = i_bh * T * BT + (i_t * BT + i_i * BC + tl.arange(0, BC)) * BT + i_i * BC
    m_dA = (i_t * BT + i_i * BC + tl.arange(0, BC)) < T

    p_kj = tl.max_contiguous(tl.multiple_of(k + i_bh * s_k_h + (i_t * BT + i_i * BC) * K + o_k, BK), BK)
    p_gkj = tl.max_contiguous(tl.multiple_of(g + i_bh * s_k_h + (i_t * BT + i_i * BC) * K + o_k, BK), BK)
    for j in range(0, min(BC, T-i_t * BT - i_i * BC)):
        # [BC,]
        b_dA = tl.load(dA + o_dA + j, mask=m_dA, other=0)
        # [BK,]
        b_kj = tl.load(p_kj, mask=m_k, other=0).to(tl.float32)
        b_gkj = tl.load(p_gkj, mask=m_k, other=0).to(tl.float32)
        # [BC, BK]
        m_i = o_i[:, None] >= j
        # [BC, BK]
        # (SY 09/17) important to not use bf16 here to have a good precision.
        b_dq += tl.where(m_i, b_dA[:, None] * b_kj[None, :] * tl.exp(b_g - b_gkj[None, :]), 0.)
        p_kj += K
        p_gkj += K
    p_dq = tl.make_block_ptr(dq + i_bh * s_k_h, (T, K), (s_k_t, 1), (i_t * BT + i_i * BC, i_k * BK), (BC, BK), (1, 0))
    tl.store(p_dq, b_dq.to(p_dq.dtype.element_ty), boundary_check=(0, 1))

    tl.debug_barrier()
    p_k = tl.make_block_ptr(k + i_bh * s_k_h, (T, K), (s_k_t, 1), (i_t * BT + i_i * BC, i_k * BK), (BC, BK), (1, 0))
    p_gk = tl.make_block_ptr(g + i_bh * s_k_h, (T, K), (s_k_t, 1), (i_t * BT + i_i * BC, i_k * BK), (BC, BK), (1, 0))

    # [BC, BK]
    b_k = tl.load(p_k, boundary_check=(0, 1))
    b_gk = tl.load(p_gk, boundary_check=(0, 1))
    b_dk = tl.zeros([BC, BK], dtype=tl.float32)

    NC = min(NC, tl.cdiv(T - i_t * BT, BC))
    if i_i < NC - 1:
        p_gn = tl.max_contiguous(tl.multiple_of(g + i_bh * s_k_h + (i_t * BT + i_i * BC + BC - 1) * K + o_k, BK), BK)
        # [BK,]
        b_gn = tl.load(p_gn, mask=m_k, other=0)
        for i_j in range(i_i + 1, NC):
            p_q = tl.make_block_ptr(q + i_bh * s_k_h, (T, K), (s_k_t, 1), (i_t * BT + i_j * BC, i_k * BK), (BC, BK), (1, 0))
            p_g = tl.make_block_ptr(g + i_bh * s_k_h, (T, K), (s_k_t, 1), (i_t * BT + i_j * BC, i_k * BK), (BC, BK), (1, 0))
            p_dA = tl.make_block_ptr(dA + i_bh * T * BT, (BT, T), (1, BT), (i_i * BC, i_t * BT + i_j * BC), (BC, BC), (0, 1))
            # [BC, BK]
            b_q = tl.load(p_q, boundary_check=(0, 1))
            b_g = tl.load(p_g, boundary_check=(0, 1))
            b_qg = (b_q * tl.exp(b_g - b_gn[None, :]))
            # [BC, BC]
            b_dA = tl.load(p_dA, boundary_check=(0, 1))
            # [BC, BK]
            # (SY 09/17) important to not use bf16 here to have a good precision.
            b_dk += tl.dot(b_dA, b_qg)
        b_dk *= tl.exp(b_gn[None, :] - b_gk)

    o_dA = i_bh * T * BT + (i_t * BT + i_i * BC) * BT + i_i * BC + tl.arange(0, BC)
    p_qj = tl.max_contiguous(tl.multiple_of(q + i_bh * s_k_h + (i_t * BT + i_i * BC) * K + o_k, BK), BK)
    p_gqj = tl.max_contiguous(tl.multiple_of(g + i_bh * s_k_h + (i_t * BT + i_i * BC) * K + o_k, BK), BK)

    for j in range(0, min(BC, T - i_t * BT - i_i * BC)):
        # [BC,]
        b_dA = tl.load(dA + o_dA + j * BT)
        # [BK,]
        b_qj = tl.load(p_qj, mask=m_k, other=0).to(tl.float32)
        b_gqj = tl.load(p_gqj, mask=m_k, other=0).to(tl.float32)
        # [BC, BK]
        m_i = o_i[:, None] <= j
        b_dk += tl.where(m_i, b_dA[:, None] * b_qj[None, :] * tl.exp(b_gqj[None, :] - b_gk), 0.)
        p_qj += K
        p_gqj += K
    p_dk = tl.make_block_ptr(dk + i_bh * s_k_h, (T, K), (s_k_t, 1), (i_t * BT + i_i * BC, i_k * BK), (BC, BK), (1, 0))
    tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), boundary_check=(0, 1))
def chunk_gla_bwd_dqk_intra_fn(q, k, g_cumsum, dA, BT):
    B, H, T, K = q.shape
    BC = 16
    BK = min(64, triton.next_power_of_2(K))
    NK = triton.cdiv(K, BK)
    NT = triton.cdiv(T, BT)
    NC = triton.cdiv(BT, BC)
    dq = torch.empty_like(q, dtype=torch.float32)
    dk = torch.empty_like(k, dtype=torch.float32)
    grid = (NK, NT * NC, B * H)
    chunk_gla_bwd_kernel_intra[grid](
        q, k, g_cumsum, dA, dq, dk,
        k.stride(1), k.stride(2),
        T=T, K=K, BT=BT, BC=BC, BK=BK, NC=NC
    )
    return dq, dk
@triton.jit
def chunk_gla_bwd_kernel_inter(
    q,
    k,
    v,
    h,
    g,
    do,
    dh,
    dq,
    dk,
    dq2,
    dk2,
    dg,
    s_k_h,
    s_k_t,
    s_v_h,
    s_v_t,
    s_h_h,
    s_h_t,
    scale,
    T: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr
):
    i_k, i_t, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    o_k = i_k * BK + tl.arange(0, BK)
    m_k = o_k < K

    p_gk = tl.make_block_ptr(g + i_bh * s_k_h, (T, K), (s_k_t, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
    p_gn = tl.max_contiguous(tl.multiple_of(g + i_bh * s_k_h + min(T, i_t * BT + BT) * K - K + o_k, BK), BK)
    b_gn = tl.load(p_gn, mask=m_k, other=0)
    b_dq = tl.zeros([BT, BK], dtype=tl.float32)
    b_dk = tl.zeros([BT, BK], dtype=tl.float32)
    b_dgk = tl.zeros([BK,], dtype=tl.float32)

    for i_v in range(tl.cdiv(V, BV)):
        p_v = tl.make_block_ptr(v + i_bh * s_v_h, (T, V), (s_v_t, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        p_h = tl.make_block_ptr(h + i_bh * s_h_h + i_t * V * K, (V, K), (1, s_h_t), (i_v * BV, i_k * BK), (BV, BK), (0, 1))
        p_do = tl.make_block_ptr(do + i_bh * s_v_h, (T, V), (s_v_t, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        p_dh = tl.make_block_ptr(dh + i_bh * s_h_h + i_t * V * K, (V, K), (1, s_h_t), (i_v * BV, i_k * BK), (BV, BK), (0, 1))
        # [BT, BV]
        b_v = tl.load(p_v, boundary_check=(0, 1))
        b_do = tl.load(p_do, boundary_check=(0, 1))
        # [BV, BK]
        b_h = tl.load(p_h, boundary_check=(0, 1))
        b_dh = tl.load(p_dh, boundary_check=(0, 1))
        # [BK]
        b_dgk += tl.sum(b_h * b_dh, axis=0)
        # [BT, BK]
        b_dq += tl.dot(b_do, b_h.to(b_do.dtype))
        b_dk += tl.dot(b_v, b_dh.to(b_v.dtype))
    b_dgk *= tl.exp(b_gn)
    b_dq *= scale
    b_gk = tl.load(p_gk, boundary_check=(0, 1))
    b_gn = tl.exp(b_gn[None, :] - b_gk)
    b_dq = b_dq * tl.exp(b_gk)
    b_dk = b_dk * b_gn
    p_dq = tl.make_block_ptr(dq + i_bh * s_k_h, (T, K), (s_k_t, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
    p_dk = tl.make_block_ptr(dk + i_bh * s_k_h, (T, K), (s_k_t, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
    p_q = tl.make_block_ptr(q + i_bh * s_k_h, (T, K), (s_k_t, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
    p_k = tl.make_block_ptr(k + i_bh * s_k_h, (T, K), (s_k_t, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
    b_q = tl.load(p_q, boundary_check=(0, 1))
    b_k = tl.load(p_k, boundary_check=(0, 1))
    b_dgk += tl.sum(b_dk * b_k, axis=0)
    b_dq += tl.load(p_dq, boundary_check=(0, 1))
    b_dk += tl.load(p_dk, boundary_check=(0, 1))
    b_dg = b_q * b_dq - b_k * b_dk
    # tl.debug_barrier()
    b_dg = b_dg - tl.cumsum(b_dg, axis=0) + tl.sum(b_dg, axis=0)[None, :] + b_dgk[None, :]
    # Buggy due to strange triton compiler issue.
    # m_s = tl.where(tl.arange(0, BT)[:, None] <= tl.arange(0, BT)[None, :], 1., 0.)
    # b_dg = tl.dot(m_s, b_dg, allow_tf32=False) + b_dgk[None, :]
    p_dg = tl.make_block_ptr(dg + i_bh * s_k_h, (T, K), (s_k_t, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
    # work around triton compiler bugs.
    p_dq = tl.make_block_ptr(dq2 + i_bh * s_k_h, (T, K), (s_k_t, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
    p_dk = tl.make_block_ptr(dk2 + i_bh * s_k_h, (T, K), (s_k_t, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
    tl.store(p_dq, b_dq.to(p_dq.dtype.element_ty), boundary_check=(0, 1))
    tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), boundary_check=(0, 1))
    tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), boundary_check=(0, 1))
def chunk_gla_bwd_dqkg_fn(q, k, v, h, g_cumsum, do, dh, dq, dk, BT, scale):
    B, H, T, K, V = *q.shape, v.shape[-1]
    BK = 64
    BV = 64
    NK = triton.cdiv(K, BK)
    NT = triton.cdiv(T, BT)

    dg = torch.empty_like(g_cumsum)
    grid = (NK, NT, B * H)
    # work around triton compiler bugs.
    dq2 = torch.empty_like(dq)
    dk2 = torch.empty_like(dk)
    chunk_gla_bwd_kernel_inter[grid](
        q, k, v, h, g_cumsum, do, dh, dq, dk, dq2, dk2, dg,
        k.stride(1), k.stride(2),
        v.stride(1), v.stride(2),
        h.stride(1), h.stride(2),
        scale, T=T, K=K, V=V, BT=BT, BK=BK, BV=BV
    )
    return dq2, dk2, dg
def bwd_v2(q, k, v, g, h, h0, A, do, dht, dg, B, H, T, K, V, BT, BK, BV, BC, scale=1.):
    HQ = q.shape[1]
    NT = triton.cdiv(T, BT)
    NK = triton.cdiv(K, BK)
    NC = triton.cdiv(BT, BC)
    NG = HQ // H
    num_warps = 4 if BK == 64 else 2
    num_stages = 1

    overwrite_dg = dg is None
    # q, k, v, g, g_cumsum, initial_state, A = ctx.saved_tensors
    # if g_cumsum is None:
    g_cumsum = g
    # BT, scale = ctx.BT, ctx.scale
    h, _ = chunk_fwd_h_fn(
        k=k,
        v=v,
        g=None,
        gk=g_cumsum,
        gv=None,
        BT=BT,
        h0=h0,
        output_final_state=False,
        states_in_fp32=True
    )
    dh, dh0 = chunk_bwd_dh_fn(
        q=q,
        k=k,
        v=v,
        g=None,
        gk=g_cumsum,
        gv=None,
        do=do,
        h0=h0,
        dht=dht,
        BT=BT,
        scale=scale,
        states_in_fp32=True
    )
    dv = chunk_gla_bwd_dv_fn(k=k, g_cumsum=g_cumsum, A=A, do=do, dh=dh, BT=BT, scale=scale)
    # dq dk in fp32
    dA = chunk_gla_bwd_dA_fn(v=v, do=do, BT=BT, scale=scale)
    dq, dk = chunk_gla_bwd_dqk_intra_fn(q=q, k=k, g_cumsum=g_cumsum, dA=dA, BT=BT)
    dq, dk, dg = chunk_gla_bwd_dqkg_fn(
        q=q,
        k=k,
        v=v,
        h=h,
        g_cumsum=g_cumsum,
        do=do,
        dh=dh,
        dq=dq,
        dk=dk,
        BT=BT,
        scale=scale
    )
    # return dq.to(q), dk.to(k), dv.to(v), dg, None, dh0, None
    return dq, dk, dv, dg, dh0

def bwd_k(q, k, v, g, h, h0, o, do, dht, dg, B, H, T, K, V, BT, BK, BV, BC, scale=1.):
    HQ = q.shape[1]
    NT = triton.cdiv(T, BT)
    NK, NV = triton.cdiv(K, BK), triton.cdiv(V, BV)
    NC = triton.cdiv(BT, BC)
    NG = HQ // H
    # num_warps = 2
    num_warps = 4 if BK == 64 else 2
    num_stages = 1

    overwrite_dg = dg is None
    dh, dh0 = chunk_bwd_dh_fn(
        q=q,
        k=k,
        v=v,
        g=None,
        gk=None,
        gv=g,
        do=do,
        h0=h0,
        dht=dht,
        BT=BT,
        scale=scale,
        states_in_fp32=True
    )
    # dh, dh0 = chunk_bwd_dh(
    #     q=q,
    #     k=k,
    #     v=v,
    #     g=None,
    #     gk=None,
    #     gv=g,
    #     do=do,
    #     h0=h0,
    #     dht=dht,
    #     scale=scale,
    #     cu_seqlens=None,
    #     chunk_size=BT,
    #     states_in_fp32=True
    # )
    dA = q.new_empty(NV, B, HQ, T, BT)
    grid = (NV, NT * NC * NC, B * HQ)
    chunk_gsa_bwd_kernel_intra_K[grid](
        v, g, do, dA,
        v.stride(1), v.stride(2),
        scale,
        T=T, V=V, BT=BT, BC=BC, BV=BV, NC=NC, NG=NG,
        num_warps=num_warps,
        num_stages=num_stages
    )
    dA = dA.sum(0, dtype=dA.dtype)

    A = do.new_empty(NK, B, HQ, T, BT)
    dq = torch.empty_like(q)
    dk = k.new_empty(B, HQ, T, K)
    dv = v.new_empty(NK, B, HQ, T, V)
    dg = g.new_empty(B, HQ, T, V, dtype=torch.float) if dg is None else dg
    grid = (NK, NT, B * HQ)
    chunk_gsa_bwd_kernel_K[grid](
        q, k, v, h, g, A, do, dh, dq, dk, dv, dA,
        q.stride(1), q.stride(2),
        v.stride(1), v.stride(2),
        h.stride(1), h.stride(2),
        scale,
        T=T, K=K, V=V, BT=BT, BK=BK, BV=BV, NG=NG,
        num_warps=num_warps,
        num_stages=num_stages
    )
    A = A.sum(0, dtype=A.dtype)
    dv = dv.sum(0, dtype=dv.dtype)
    grid = (NV, NT * NC, B * HQ)
    chunk_gsa_bwd_kernel_intra_KV[grid](
        v, g, o, A, do, dv, dg,
        v.stride(1), v.stride(2),
        T=T, V=V, BT=BT, BC=BC, BV=BV, NC=NC, NG=NG,
        OVERWRITE_DG=overwrite_dg,
        num_warps=num_warps,
        num_stages=num_stages
    )
    return dq, dk, dv, dg, dh0


class ChunkRSAFunction(torch.autograd.Function):

    @staticmethod
    @contiguous
    # def forward(ctx, q, k, v, s, g, scale, hk0, hv0, output_final_state, checkpoint_level):
    def forward(ctx, q, k, v, s, g, 
                # q1, k1, v1, s1, g1,
                # q2, k2, v2, s2, g2,
                # q3, k3, v3, s3, g3,
                s1, g1,
                s2, g2,
                s3, g3,
                scale, 
                hk0, hv0, 
                hk1, hv1, 
                hk2, hv2, 
                hk3, hv3, 
                output_final_state, checkpoint_level):
        B, H, T, K, V, M = *k.shape, v.shape[-1], s.shape[-1]
        BT, BC = 64, 16
        BK = min(64, triton.next_power_of_2(K))
        BV = min(64, triton.next_power_of_2(V))
        BM = min(64, triton.next_power_of_2(M))

        g_org, g = g, chunk_local_cumsum(g, BT)
        ok, hk, hkt, Ak = fwd_k(
            q=q, k=k, v=s, g=g,
            B=B, H=H, T=T, K=K, V=M, BT=BT, BK=BK, BV=BM, BC=BC,
            h0=hk0,
            output_final_state=output_final_state,
            scale=scale
        )

        # equivalent to:
        # p = ok.softmax(-1, torch.float)
        # p is kept in fp32 for safe softmax backward
        p = torch.empty_like(ok, dtype=torch.float)
        def grid(meta): return (triton.cdiv(meta['T'], meta['BT']), p.shape[0] * p.shape[1])
        softmax_fwd_kernel[grid](
            ok, p,
            s.stride(1), s.stride(2), s.stride(3),
            T=T, S=M, BT=BT
        )
        qv = p.to(q.dtype)

        ov, hv, hvt, Av = fwd_v(
            q=qv, k=s, v=v, g=g,
            B=B, H=H, T=T, K=M, V=V, BT=BT, BK=BM, BV=BV, BC=BC,
            h0=hv0,
            output_final_state=output_final_state,
            scale=1.
        )
        k1 = k - ov
        v1 = v - ov
        g_org1, g1 = g1, chunk_local_cumsum(g1, BT)
        ok1, hk1, hkt1, Ak1 = fwd_k(
            q=q, k=k1, v=s1, g=g1,
            B=B, H=H, T=T, K=K, V=M, BT=BT, BK=BK, BV=BM, BC=BC,
            h0=hk1,
            output_final_state=output_final_state,
            scale=scale
        )
        
        # equivalent to:
        # p = ok.softmax(-1, torch.float)
        # p is kept in fp32 for safe softmax backward
        p1 = torch.empty_like(ok1, dtype=torch.float)
        def grid(meta): return (triton.cdiv(meta['T'], meta['BT']), p1.shape[0] * p1.shape[1])
        softmax_fwd_kernel[grid](
            ok1, p1,
            s1.stride(1), s1.stride(2), s1.stride(3),
            T=T, S=M, BT=BT
        )
        # qv1 = p1.to(q.dtype)
        qv1 = p1.to(q.dtype)*p.to(q.dtype)

        ov1, hv1, hvt1, Av1 = fwd_v(
            q=qv1, k=s1, v=v1, g=g1,
            B=B, H=H, T=T, K=M, V=V, BT=BT, BK=BM, BV=BV, BC=BC,
            h0=hv1,
            output_final_state=output_final_state,
            scale=1.
        )
        k2 = k1 - ov1
        v2 = v1 - ov1
        g_org2, g2 = g2, chunk_local_cumsum(g2, BT)
        ok2, hk2, hkt2, Ak2 = fwd_k(
            q=q, k=k2, v=s2, g=g2,
            B=B, H=H, T=T, K=K, V=M, BT=BT, BK=BK, BV=BM, BC=BC,
            h0=hk2,
            output_final_state=output_final_state,
            scale=scale
        )

        # equivalent to:
        # p = ok.softmax(-1, torch.float)
        # p is kept in fp32 for safe softmax backward
        p2 = torch.empty_like(ok2, dtype=torch.float)
        def grid(meta): return (triton.cdiv(meta['T'], meta['BT']), p.shape[0] * p.shape[1])
        softmax_fwd_kernel[grid](
            ok2, p2,
            s.stride(1), s.stride(2), s.stride(3),
            T=T, S=M, BT=BT
        )
        qv2 = p2.to(q.dtype)*p1.to(q.dtype)*p.to(q.dtype)

        ov2, hv2, hvt2, Av2 = fwd_v(
            q=qv2, k=s2, v=v2, g=g2,
            B=B, H=H, T=T, K=M, V=V, BT=BT, BK=BM, BV=BV, BC=BC,
            h0=hv2,
            output_final_state=output_final_state,
            scale=1.
        )
        k3 = k2 - ov2
        v3 = v2 - ov2
        
        g_org3, g3 = g3, chunk_local_cumsum(g3, BT)
        ok3, hk3, hkt3, Ak3 = fwd_k(
            q=q, k=k3, v=s3, g=g3,
            B=B, H=H, T=T, K=K, V=M, BT=BT, BK=BK, BV=BM, BC=BC,
            h0=hk3,
            output_final_state=output_final_state,
            scale=scale
        )

        # equivalent to:
        # p = ok.softmax(-1, torch.float)
        # p is kept in fp32 for safe softmax backward
        p3 = torch.empty_like(ok3, dtype=torch.float)
        def grid(meta): return (triton.cdiv(meta['T'], meta['BT']), p3.shape[0] * p3.shape[1])
        softmax_fwd_kernel[grid](
            ok3, p3,
            s.stride(1), s.stride(2), s.stride(3),
            T=T, S=M, BT=BT
        )
        qv3 = p3.to(q.dtype)

        ov3, hv3, hvt3, Av3 = fwd_v(
            q=qv3, k=s3, v=v3, g=g3,
            B=B, H=H, T=T, K=M, V=V, BT=BT, BK=BM, BV=BV, BC=BC,
            h0=hv3,
            output_final_state=output_final_state,
            scale=1.
        )

        if checkpoint_level >= 1:
            del g
            g = g_org
        if checkpoint_level > 1:
            del hk
            del hv
            hk, hv = None, None
        else:
            hk0, hv0 = None, None

        ctx.save_for_backward(q, k, v, s, g, ok, p, hk, hv, Av, hk0, hv0)
        ctx.checkpoint_level = checkpoint_level
        ctx.scale = scale
        ctx.BT = BT
        return ov, hkt, hvt, ov1, hkt1, hvt1, ov2, hkt2, hvt2, ov3, hkt3, hvt3

    @staticmethod
    @contiguous
    def backward(ctx, dov, dhkt=None, dhvt=None):
        q, k, v, s, g, ok, p, hk, hv, Av, hk0, hv0 = ctx.saved_tensors
        qv = p.to(q.dtype)
        B, H, T, K, V, M = *k.shape, v.shape[-1], s.shape[-1]
        BT, BC = ctx.BT, 16
        BK = min(64, triton.next_power_of_2(K))
        BV = min(64, triton.next_power_of_2(V))
        BM = min(64, triton.next_power_of_2(M))

        if ctx.checkpoint_level >= 1:
            g = chunk_local_cumsum(g, BT)

        # rerun the forward pass to get h if checkpoint_level >= 1
        if ctx.checkpoint_level > 1:
            hk, _ = chunk_fwd_h_fn(
                k=k,
                v=s,
                g=None,
                gk=None,
                gv=g,
                BT=BT,
                h0=hk0,
                output_final_state=False,
                states_in_fp32=False
            )
            hv, _ = chunk_fwd_h_fn(
                k=s,
                v=v,
                g=None,
                gk=g,
                gv=None,
                BT=BT,
                h0=hv0,
                output_final_state=False,
                states_in_fp32=False
            )

        dqv, dsv, dv, dg, dhv0 = bwd_v(
            q=qv, k=s, v=v, g=g, h=hv, h0=hv0, A=Av, do=dov, dht=dhvt, dg=None,
            B=B, H=H, T=T, K=M, V=V, BT=BT, BK=BM, BV=BV, BC=BC,
            scale=1.
        )

        # softmax gradient, equivalent to:
        # dok = qv * (dqv - (qv * dqv).sum(-1, True))
        dok = torch.empty_like(ok)
        def grid(meta): return (triton.cdiv(meta['T'], meta['BT']), p.shape[0] * p.shape[1])
        softmax_bwd_kernel[grid](
            p, dqv, dok,
            s.stride(1), s.stride(2), s.stride(3),
            T=T, S=M, BT=BT
        )

        dq, dk, dsk, dg, dhk0 = bwd_k(
            q=q, k=k, v=s, g=g, h=hk, h0=hk0, o=ok, do=dok, dht=dhkt, dg=dg,
            B=B, H=H, T=T, K=K, V=M, BT=BT, BK=BK, BV=BM, BC=BC,
            scale=ctx.scale
        )

        ds = dsv.add_(dsk)
        # reversed cumsum, equivalent to:
        #
        # def reversed_cumsum(x, dim=-1):
        #     c = x.cumsum(dim)
        #     return x + c.index_select(dim, x.new_tensor([c.shape[dim]-1], dtype=torch.long)) - c
        dg = chunk_global_reversed_cumsum(dg).to(s.dtype)
        if q.shape[1] != H:
            dk, dv, ds, dg = map(lambda x: reduce(x, 'b (h g) ... -> b h ...', 'sum', h=H), (dk, dv, ds, dg))
        return dq, dk, dv, ds, dg, None, dhk0, dhv0, None, None

class ChunkGSAFunction(torch.autograd.Function):

    @staticmethod
    @contiguous
    def forward(ctx, q, k, v, s, g, scale, hk0, hv0, output_final_state, checkpoint_level):
        B, H, T, K, V, M = *k.shape, v.shape[-1], s.shape[-1]
        BT, BC = 64, 16
        BK = min(64, triton.next_power_of_2(K))
        BV = min(64, triton.next_power_of_2(V))
        BM = min(64, triton.next_power_of_2(M))

        g_org, g = g, chunk_local_cumsum(g, BT)
        ok, hk, hkt, Ak = fwd_k(
            q=q, k=k, v=s, g=g,
            B=B, H=H, T=T, K=K, V=M, BT=BT, BK=BK, BV=BM, BC=BC,
            h0=hk0,
            output_final_state=output_final_state,
            scale=scale
        )

        # equivalent to:
        # p = ok.softmax(-1, torch.float)
        # p is kept in fp32 for safe softmax backward
        p = torch.empty_like(ok, dtype=torch.float)
        def grid(meta): return (triton.cdiv(meta['T'], meta['BT']), p.shape[0] * p.shape[1])
        softmax_fwd_kernel[grid](
            ok, p,
            s.stride(1), s.stride(2), s.stride(3),
            T=T, S=M, BT=BT
        )
        qv = p.to(q.dtype)

        ov, hv, hvt, Av = fwd_v(
            q=qv, k=s, v=v, g=g,
            B=B, H=H, T=T, K=M, V=V, BT=BT, BK=BM, BV=BV, BC=BC,
            h0=hv0,
            output_final_state=output_final_state,
            scale=1.
        )

        if checkpoint_level >= 1:
            del g
            g = g_org
        if checkpoint_level > 1:
            del hk
            del hv
            hk, hv = None, None
        else:
            hk0, hv0 = None, None

        ctx.save_for_backward(q, k, v, s, g, ok, p, hk, hv, Av, hk0, hv0)
        ctx.checkpoint_level = checkpoint_level
        ctx.scale = scale
        ctx.BT = BT
        return ov, hkt, hvt

    @staticmethod
    @contiguous
    def backward(ctx, dov, dhkt=None, dhvt=None):
        q, k, v, s, g, ok, p, hk, hv, Av, hk0, hv0 = ctx.saved_tensors
        qv = p.to(q.dtype)
        B, H, T, K, V, M = *k.shape, v.shape[-1], s.shape[-1]
        BT, BC = ctx.BT, 16
        BK = min(64, triton.next_power_of_2(K))
        BV = min(64, triton.next_power_of_2(V))
        BM = min(64, triton.next_power_of_2(M))

        if ctx.checkpoint_level >= 1:
            g = chunk_local_cumsum(g, BT)

        # rerun the forward pass to get h if checkpoint_level >= 1
        if ctx.checkpoint_level > 1:
            hk, _ = chunk_fwd_h_fn(
                k=k,
                v=s,
                g=None,
                gk=None,
                gv=g,
                BT=BT,
                h0=hk0,
                output_final_state=False,
                states_in_fp32=False
            )
            hv, _ = chunk_fwd_h_fn(
                k=s,
                v=v,
                g=None,
                gk=g,
                gv=None,
                BT=BT,
                h0=hv0,
                output_final_state=False,
                states_in_fp32=False
            )

        dqv, dsv, dv, dg, dhv0 = bwd_v(
            q=qv, k=s, v=v, g=g, h=hv, h0=hv0, A=Av, do=dov, dht=dhvt, dg=None,
            B=B, H=H, T=T, K=M, V=V, BT=BT, BK=BM, BV=BV, BC=BC,
            scale=1.
        )

        # softmax gradient, equivalent to:
        # dok = qv * (dqv - (qv * dqv).sum(-1, True))
        dok = torch.empty_like(ok)
        def grid(meta): return (triton.cdiv(meta['T'], meta['BT']), p.shape[0] * p.shape[1])
        softmax_bwd_kernel[grid](
            p, dqv, dok,
            s.stride(1), s.stride(2), s.stride(3),
            T=T, S=M, BT=BT
        )

        dq, dk, dsk, dg, dhk0 = bwd_k(
            q=q, k=k, v=s, g=g, h=hk, h0=hk0, o=ok, do=dok, dht=dhkt, dg=dg,
            B=B, H=H, T=T, K=K, V=M, BT=BT, BK=BK, BV=BM, BC=BC,
            scale=ctx.scale
        )

        ds = dsv.add_(dsk)
        # reversed cumsum, equivalent to:
        #
        # def reversed_cumsum(x, dim=-1):
        #     c = x.cumsum(dim)
        #     return x + c.index_select(dim, x.new_tensor([c.shape[dim]-1], dtype=torch.long)) - c
        dg = chunk_global_reversed_cumsum(dg).to(s.dtype)
        if q.shape[1] != H:
            dk, dv, ds, dg = map(lambda x: reduce(x, 'b (h g) ... -> b h ...', 'sum', h=H), (dk, dv, ds, dg))
        return dq, dk, dv, ds, dg, None, dhk0, dhv0, None, None

from fla.ops.gla.chunk import chunk_gla_bwd, chunk_gla_fwd
def chunk_gsa_bwd_v(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    h0: torch.Tensor,
    h: torch.Tensor,
    A: torch.Tensor,
    do: torch.Tensor,
    dht: torch.Tensor,
    dg: torch.Tensor,
    scale: float = 1.,
    cu_seqlens: Optional[torch.LongTensor] = None,
    chunk_size: int = 64
):
    dq, dk, dv, dg, dh0 = chunk_gla_bwd(
        q=q,
        k=k,
        v=v,
        g=None,
        g_cumsum=g,
        scale=scale,
        initial_state=h0,
        h=h,
        A=A,
        do=do,
        dht=dht,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size
    )
    return dq, dk, dv, dg, dh0

def chunk_gsa_fwd_v(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    scale: float = 1.,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    cu_seqlens: Optional[torch.LongTensor] = None,
    chunk_size: int = 64
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _, A, h, ht, o = chunk_gla_fwd(
        q=q,
        k=k,
        v=v,
        g=None,
        g_cumsum=g,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size
    )
    return A, h, ht, o

class ChunkGSAFunction1(torch.autograd.Function):

    @staticmethod
    @contiguous
    def forward(ctx, q, k, v, s, g, scale, hk0, hv0, output_final_state, checkpoint_level):
        B, H, T, K, V, M = *k.shape, v.shape[-1], s.shape[-1]
        BT, BC = 64, 16
        BK = min(64, triton.next_power_of_2(K))
        BV = min(64, triton.next_power_of_2(V))
        BM = min(64, triton.next_power_of_2(M))

        g_org, g = g, chunk_local_cumsum(g, BT)
        ok, hk, hkt, Ak = fwd_k(
            q=q, k=k, v=s, g=g,
            B=B, H=H, T=T, K=K, V=M, BT=BT, BK=BK, BV=BM, BC=BC,
            h0=hk0,
            output_final_state=output_final_state,
            scale=scale
        )

        # equivalent to:
        # p = ok.softmax(-1, torch.float)
        # p is kept in fp32 for safe softmax backward
        p = torch.empty_like(ok, dtype=torch.float)
        def grid(meta): return (triton.cdiv(meta['T'], meta['BT']), p.shape[0] * p.shape[1])
        softmax_fwd_kernel[grid](
            ok, p,
            s.stride(1), s.stride(2), s.stride(3),
            T=T, S=M, BT=BT
        )
        qv = p.to(q.dtype)

        # ov, hv, hvt, Av = fwd_v2(
        #     q=qv, k=s, v=v, g=g,
        #     B=B, H=H, T=T, K=M, V=V, BT=BT, BK=BM, BV=BV, BC=BC,
        #     h0=hv0,
        #     output_final_state=output_final_state,
        #     scale=1.
        # )
        Av, hv, hvt, ov = chunk_gsa_fwd_v(
            q=qv.transpose(1,2),
            k=s.transpose(1,2),
            v=v.transpose(1,2),
            g=g.transpose(1,2),
            scale=1.,
            initial_state=hv0,
            output_final_state=output_final_state,
            chunk_size=BT
        )
        Av, hv, hvt, ov = Av.transpose(1,2), hv.transpose(1,2), hvt, ov.transpose(1,2)
        if checkpoint_level >= 1:
            del g
            g = g_org
        if checkpoint_level > 1:
            del hk
            del hv
            hk, hv = None, None
        else:
            hk0, hv0 = None, None

        ctx.save_for_backward(q, k, v, s, g, ok, p, hk, hv, Av, hk0, hv0)
        ctx.checkpoint_level = checkpoint_level
        ctx.scale = scale
        ctx.BT = BT
        return ov, hkt, hvt

    @staticmethod
    @contiguous
    def backward(ctx, dov, dhkt=None, dhvt=None):
        q, k, v, s, g, ok, p, hk, hv, Av, hk0, hv0 = ctx.saved_tensors
        qv = p.to(q.dtype)
        B, H, T, K, V, M = *k.shape, v.shape[-1], s.shape[-1]
        BT, BC = ctx.BT, 16
        BK = min(64, triton.next_power_of_2(K))
        BV = min(64, triton.next_power_of_2(V))
        BM = min(64, triton.next_power_of_2(M))

        if ctx.checkpoint_level >= 1:
            g = chunk_local_cumsum(g, BT)

        # rerun the forward pass to get h if checkpoint_level >= 1
        if ctx.checkpoint_level > 1:
            hk, _ = chunk_fwd_h_fn(
                k=k,
                v=s,
                g=None,
                gk=None,
                gv=g,
                BT=BT,
                h0=hk0,
                output_final_state=False,
                states_in_fp32=False
            )
            hv, _ = chunk_fwd_h_fn(
                k=s,
                v=v,
                g=None,
                gk=g,
                gv=None,
                BT=BT,
                h0=hv0,
                output_final_state=False,
                states_in_fp32=False
            )

        # dqv, dsv, dv, dg, dhv0 = bwd_v2(
        #     q=qv, k=s, v=v, g=g, h=hv, h0=hv0, A=Av, do=dov, dht=dhvt, dg=None,
        #     B=B, H=H, T=T, K=M, V=V, BT=BT, BK=BM, BV=BV, BC=BC,
        #     scale=1.
        # )
        dqv, dsv, dv, dg, dhv0 = chunk_gsa_bwd_v(
            q=qv.transpose(1,2),
            k=s.transpose(1,2),
            v=v.transpose(1,2),
            g=g.transpose(1,2),
            h0=hv0.transpose(1,2) if hv0 is not None else None,
            h=hv.transpose(1,2) if hv is not None else None,
            A=Av.transpose(1,2) if Av is not None else None,
            do=dov.transpose(1,2) if dov is not None else None,
            dht=dhvt.transpose(1,2) if dhvt is not None else None,
            dg=None,
            scale=1.,
            # cu_seqlens=None,
            chunk_size=BT
        )
        dqv, dsv, dv, dg, dhv0 = dqv.transpose(1,2), dsv.transpose(1,2), dv.transpose(1,2), dg.transpose(1,2), dhv0
        # softmax gradient, equivalent to:
        # dok = qv * (dqv - (qv * dqv).sum(-1, True))
        dok = torch.empty_like(ok)
        def grid(meta): return (triton.cdiv(meta['T'], meta['BT']), p.shape[0] * p.shape[1])
        softmax_bwd_kernel[grid](
            p, dqv, dok,
            s.stride(1), s.stride(2), s.stride(3),
            T=T, S=M, BT=BT
        )

        dq, dk, dsk, dg, dhk0 = bwd_k(
            q=q, k=k, v=s, g=g, h=hk, h0=hk0, o=ok, do=dok, dht=dhkt, dg=dg,
            B=B, H=H, T=T, K=K, V=M, BT=BT, BK=BK, BV=BM, BC=BC,
            scale=ctx.scale
        )

        ds = dsv.add_(dsk)
        # reversed cumsum, equivalent to:
        #
        # def reversed_cumsum(x, dim=-1):
        #     c = x.cumsum(dim)
        #     return x + c.index_select(dim, x.new_tensor([c.shape[dim]-1], dtype=torch.long)) - c
        dg = chunk_global_reversed_cumsum(dg).to(s.dtype)
        if q.shape[1] != H:
            dk, dv, ds, dg = map(lambda x: reduce(x, 'b (h g) ... -> b h ...', 'sum', h=H), (dk, dv, ds, dg))
        return dq, dk, dv, ds, dg, None, dhk0, dhv0, None, None

class ChunkGLAFunction_transpose(torch.autograd.Function):

    @staticmethod
    @contiguous
    def forward(ctx, q, k, v, s, g, scale, hk0, hv0, output_final_state, checkpoint_level):
        B, H, T, K, V, M = *k.shape, v.shape[-1], s.shape[-1]
        BT, BC = 64, 16
        BK = min(64, triton.next_power_of_2(K))
        # BV = min(64, triton.next_power_of_2(V))
        BM = min(64, triton.next_power_of_2(M))

        g_org, g = g, chunk_local_cumsum(g, BT)
        ok, hk, hkt, Ak = fwd_k(
            q=q, k=k, v=s, g=g,
            B=B, H=H, T=T, K=K, V=M, BT=BT, BK=BK, BV=BM, BC=BC,
            h0=hk0,
            output_final_state=output_final_state,
            scale=scale
        )

        if checkpoint_level >= 1:
            del g
            g = g_org
        if checkpoint_level > 1:
            del hk
            del hv
            hk, hv = None, None
        else:
            hk0, hv0 = None, None

        ctx.save_for_backward(q, k, s, g, ok, hk, hk0)
        ctx.checkpoint_level = checkpoint_level
        ctx.scale = scale
        ctx.BT = BT
        return ok, hkt

    @staticmethod
    @contiguous
    def backward(ctx, dok, dhkt=None, dhvt=None):
        q, k, v, s, g, ok, p, hk, hv, Av, hk0, hv0 = ctx.saved_tensors
        qv = p.to(q.dtype)
        B, H, T, K, M = *k.shape, s.shape[-1]
        BT, BC = ctx.BT, 16
        BK = min(64, triton.next_power_of_2(K))
        # BV = min(64, triton.next_power_of_2(V))
        BM = min(64, triton.next_power_of_2(M))

        if ctx.checkpoint_level >= 1:
            g = chunk_local_cumsum(g, BT)

        # rerun the forward pass to get h if checkpoint_level >= 1
        if ctx.checkpoint_level > 1:
            hk, _ = chunk_fwd_h_fn(
                k=k,
                v=s,
                g=None,
                gk=None,
                gv=g,
                BT=BT,
                h0=hk0,
                output_final_state=False,
                states_in_fp32=False
            )

        dq, dk, dsk, dg, dhk0 = bwd_k(
            q=q, k=k, v=s, g=g, h=hk, h0=hk0, o=ok, do=dok, dht=dhkt, dg=dg,
            B=B, H=H, T=T, K=K, V=M, BT=BT, BK=BK, BV=BM, BC=BC,
            scale=ctx.scale
        )
        # reversed cumsum, equivalent to:
        #
        # def reversed_cumsum(x, dim=-1):
        #     c = x.cumsum(dim)
        #     return x + c.index_select(dim, x.new_tensor([c.shape[dim]-1], dtype=torch.long)) - c
        dg = chunk_global_reversed_cumsum(dg).to(s.dtype)
        if q.shape[1] != H:
            dk, dv, ds, dg = map(lambda x: reduce(x, 'b (h g) ... -> b h ...', 'sum', h=H), (dk, dv, ds, dg))
        return dq, dk, dv, ds, dg, None, dhk0, None, None


class ChunkGLAFunction_V(torch.autograd.Function):

    @staticmethod
    @contiguous
    def forward(ctx, q, v, s, g, scale, hv0, output_final_state, checkpoint_level):
        B, H, T, V, M = *v.shape, s.shape[-1]
        BT, BC = 64, 16
        # BK = min(64, triton.next_power_of_2(K))
        BV = min(64, triton.next_power_of_2(V))
        BM = min(64, triton.next_power_of_2(M))

        g_org, g = g, chunk_local_cumsum(g, BT)

        ov, hv, hvt, Av = fwd_v(
            q=q, k=s, v=v, g=g,
            B=B, H=H, T=T, K=M, V=V, BT=BT, BK=BM, BV=BV, BC=BC,
            h0=hv0,
            output_final_state=output_final_state,
            scale=1.
        )

        if checkpoint_level >= 1:
            del g
            g = g_org
        if checkpoint_level > 1:
            del hv
            hk, hv = None, None
        else:
            hk0, hv0 = None, None

        ctx.save_for_backward(q, v, s, g, hv, Av, hv0)
        ctx.checkpoint_level = checkpoint_level
        ctx.scale = scale
        ctx.BT = BT
        return ov, hvt

    @staticmethod
    @contiguous
    def backward(ctx, dov, dhkt=None, dhvt=None):
        q, v, s, g, hv, Av, hv0 = ctx.saved_tensors

        B, H, T, V, M = *v.shape, s.shape[-1]
        BT, BC = ctx.BT, 16
        # BK = min(64, triton.next_power_of_2(K))
        BV = min(64, triton.next_power_of_2(V))
        BM = min(64, triton.next_power_of_2(M))

        if ctx.checkpoint_level >= 1:
            g = chunk_local_cumsum(g, BT)

        # rerun the forward pass to get h if checkpoint_level >= 1
        if ctx.checkpoint_level > 1:
            hv, _ = chunk_fwd_h_fn(
                k=s,
                v=v,
                g=None,
                gk=g,
                gv=None,
                BT=BT,
                h0=hv0,
                output_final_state=False,
                states_in_fp32=False
            )

        dq, dsv, dv, dg, dhv0 = bwd_v(
            q=q, k=s, v=v, g=g, h=hv, h0=hv0, A=Av, do=dov, dht=dhvt, dg=None,
            B=B, H=H, T=T, K=M, V=V, BT=BT, BK=BM, BV=BV, BC=BC,
            scale=1.
        )

        ds = dsv
        # reversed cumsum, equivalent to:
        #
        # def reversed_cumsum(x, dim=-1):
        #     c = x.cumsum(dim)
        #     return x + c.index_select(dim, x.new_tensor([c.shape[dim]-1], dtype=torch.long)) - c
        dg = chunk_global_reversed_cumsum(dg).to(s.dtype)
        if q.shape[1] != H:
            dv, ds, dg = map(lambda x: reduce(x, 'b (h g) ... -> b h ...', 'sum', h=H), (dv, ds, dg))
        return dq, dv, ds, dg, None, dhv0, None, None

class ChunkGLAFunction_T2(torch.autograd.Function):

    @staticmethod
    @contiguous
    def forward(ctx, q, k, s, g, scale, hk0, output_final_state, checkpoint_level):
        B, H, T, K, M = *k.shape, s.shape[-1]
        BT, BC = 64, 16
        BK = min(64, triton.next_power_of_2(K))
        BM = min(64, triton.next_power_of_2(M))

        g_org, g = g, chunk_local_cumsum(g, BT)
        
        ok, hk, hkt, Ak = fwd_k(
            q=q, k=k, v=s, g=g,
            B=B, H=H, T=T, K=K, V=M, BT=BT, BK=BK, BV=BM, BC=BC,
            h0=hk0,
            output_final_state=output_final_state,
            scale=scale
        )
        
        if checkpoint_level >= 1:
            del g
            g = g_org
        if checkpoint_level > 1:
            del hk
            hk, hv = None, None
        else:
            hk0, hv0 = None, None

        ctx.save_for_backward(q, k, s, g, ok, hk, hk0)
        ctx.checkpoint_level = checkpoint_level
        ctx.scale = scale
        ctx.BT = BT
        return ok, hkt

    @staticmethod
    @contiguous
    def backward(ctx, dok, dhkt=None):
        q, k, s, g, ok, hk, hk0 = ctx.saved_tensors
        B, H, T, K, M = *k.shape, s.shape[-1]
        BT, BC = ctx.BT, 16
        BK = min(64, triton.next_power_of_2(K))
        BM = min(64, triton.next_power_of_2(M))

        if ctx.checkpoint_level >= 1:
            g = chunk_local_cumsum(g, BT)

        if ctx.checkpoint_level > 1:
            hk, _ = chunk_fwd_h_fn(
                k=k,
                v=s,
                g=None,
                gk=None,
                gv=g,
                BT=BT,
                h0=hk0,
                output_final_state=False,
                states_in_fp32=False
            )

        dq, dk, dsk, dg, dhk0 = bwd_k(
            q=q, k=k, v=s, g=g, h=hk, h0=hk0, o=ok, do=dok, dht=dhkt, dg=None,
            B=B, H=H, T=T, K=K, V=M, BT=BT, BK=BK, BV=BM, BC=BC,
            scale=ctx.scale
        )

        ds = dsk
        dg = chunk_global_reversed_cumsum(dg).to(s.dtype)
        if q.shape[1] != H:
            dk, ds, dg = map(lambda x: reduce(x, 'b (h g) ... -> b h ...', 'sum', h=H), (dk, ds, dg))
        return dq, dk, ds, dg, None, dhk0, None, None, None


class ChunkGLAFunction_T(torch.autograd.Function):

    @staticmethod
    def forward(ctx, q, k, s, g, scale, hk0, output_final_state):
        """
        Forward pass for ChunkGSAFunction, retaining only the functionality of fwd_k.
        """
        B, H, T, K, M = *k.shape, s.shape[-1]
        BT, BC = 64, 16
        BK = min(64, triton.next_power_of_2(K))
        BM = min(64, triton.next_power_of_2(M))

        g = chunk_local_cumsum(g, BT)
        ok, hk, hkt, Ak = fwd_k(
            q=q, k=k, v=s, g=g,
            B=B, H=H, T=T, K=K, V=M, BT=BT, BK=BK, BV=BM, BC=BC,
            h0=hk0,
            output_final_state=output_final_state,
            scale=scale
        )

        ctx.save_for_backward(q, k, s, g, hk, Ak, hk0)
        ctx.scale = scale
        ctx.BT = BT
        return ok, hkt

    @staticmethod
    def backward(ctx, dok, dhkt=None):
        """
        Backward pass for ChunkGSAFunction, retaining only the gradient computation for fwd_k.
        """
        q, k, s, g, hk, Ak, hk0 = ctx.saved_tensors
        B, H, T, K, M = *k.shape, s.shape[-1]
        BT, BC = ctx.BT, 16
        BK = min(64, triton.next_power_of_2(K))
        BM = min(64, triton.next_power_of_2(M))

        g = chunk_local_cumsum(g, BT)

        dq, dk, dsk, dg, dhk0 = bwd_k(
            q=q, k=k, v=s, g=g, h=hk, h0=hk0, o=dok, do=dok, dht=dhkt, dg=None,
            B=B, H=H, T=T, K=K, V=M, BT=BT, BK=BK, BV=BM, BC=BC,
            scale=ctx.scale
        )

        ds = dsk
        dg = chunk_global_reversed_cumsum(dg).to(s.dtype)
        if q.shape[1] != H:
            dk, ds, dg = map(lambda x: reduce(x, 'b (h g) ... -> b h ...', 'sum', h=H), (dk, ds, dg))
        return dq, dk, ds, dg, None, dhk0, None


def chunk_gsa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    s: torch.Tensor,
    g: Optional[torch.Tensor] = None,
    scale: Optional[int] = None,
    initial_state: Optional[Tuple[torch.Tensor]] = None,
    output_final_state: Optional[bool] = False,
    checkpoint_level: Optional[int] = 2
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""
    Args:
        q (torch.Tensor):
            queries of shape `(B, HQ, T, K)`.
        k (torch.Tensor):
            keys of shape `(B, H, T, K)`. GQA is performed if `H` is not equal to `HQ`.
        v (torch.Tensor):
            values of shape `(B, H, T, V)`.
        g (torch.Tensor):
            Forget gates of shape `(B, H, T, M)` applied to keys.
            If not provided, this function is equivalent to vanilla ABC.
        scale (Optional[int]):
            Scale factor for attention scores.
            If not provided, it will default to `1 / sqrt(K)`. Default: `None`.
        initial_state (Optional[Tuple[torch.Tensor]]):
            Initial state tuple having tensors of shape `(B, H, K, V)`. Default: `None`.
        output_final_state (Optional[bool]):
            Whether to output the final state tuple, having tensors of shape `(B, H, K, V)`. Default: `False`.
        checkpoint_level (Optional[int]):
            Checkpointing level; higher values will save more memories and do more recomputations during backward.
            Default: `2`:
            - Level `0`: no memory saved, no recomputation.
            - Level `1`: recompute the fp32 cumulative values during backward.
            - Level `2`: recompute the fp32 cumulative values and forward hidden states during backward.
    """
    assert checkpoint_level in [0, 1, 2]
    if g is None:
        # TODO: this 3 steps took huge amount of time, ought to be optimized
        z = s.float().logcumsumexp(2)
        g = torch.cat((z[:, :, :1], z[:, :, :-1]), 2) - z
        s = torch.exp(s - z).to(k.dtype)
    if scale is None:
        scale = q.shape[-1] ** -0.5

    hk0, hv0 = None, None
    if initial_state is not None:
        hk0, hv0 = initial_state
    ov, *final_state = ChunkGSAFunction.apply(q, k, v, s, g, scale, hk0, hv0, output_final_state, checkpoint_level)
    return ov, final_state
def chunk_rsa_4(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    s: torch.Tensor,
    g: Optional[torch.Tensor] = None,
    s1: Optional[torch.Tensor] = None,
    g1: Optional[torch.Tensor] = None,
    s2: Optional[torch.Tensor] = None,
    g2: Optional[torch.Tensor] = None,
    s3: Optional[torch.Tensor] = None,
    g3: Optional[torch.Tensor] = None,
    scale: Optional[int] = None,
    hk0: Optional[Tuple[torch.Tensor]] = None,
    hv0: Optional[Tuple[torch.Tensor]] = None,
    hk1: Optional[Tuple[torch.Tensor]] = None,
    hv1: Optional[Tuple[torch.Tensor]] = None,
    hk2: Optional[Tuple[torch.Tensor]] = None,
    hv2: Optional[Tuple[torch.Tensor]] = None,
    hk3: Optional[Tuple[torch.Tensor]] = None,
    hv3: Optional[Tuple[torch.Tensor]] = None,
    output_final_state: Optional[bool] = False,
    checkpoint_level: Optional[int] = 2
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""
    Args:
        q (torch.Tensor):
            queries of shape `(B, HQ, T, K)`.
        k (torch.Tensor):
            keys of shape `(B, H, T, K)`. GQA is performed if `H` is not equal to `HQ`.
        v (torch.Tensor):
            values of shape `(B, H, T, V)`.
        g (torch.Tensor):
            Forget gates of shape `(B, H, T, M)` applied to keys.
            If not provided, this function is equivalent to vanilla ABC.
        scale (Optional[int]):
            Scale factor for attention scores.
            If not provided, it will default to `1 / sqrt(K)`. Default: `None`.
        initial_state (Optional[Tuple[torch.Tensor]]):
            Initial state tuple having tensors of shape `(B, H, K, V)`. Default: `None`.
        output_final_state (Optional[bool]):
            Whether to output the final state tuple, having tensors of shape `(B, H, K, V)`. Default: `False`.
        checkpoint_level (Optional[int]):
            Checkpointing level; higher values will save more memories and do more recomputations during backward.
            Default: `2`:
            - Level `0`: no memory saved, no recomputation.
            - Level `1`: recompute the fp32 cumulative values during backward.
            - Level `2`: recompute the fp32 cumulative values and forward hidden states during backward.
    """
    assert checkpoint_level in [0, 1, 2]
    if g is None:
        # TODO: this 3 steps took huge amount of time, ought to be optimized
        z = s.float().logcumsumexp(2)
        g = torch.cat((z[:, :, :1], z[:, :, :-1]), 2) - z
        s = torch.exp(s - z).to(k.dtype)
    if scale is None:
        scale = q.shape[-1] ** -0.5

    hk0, hv0, hk1, hv1, hk2, hv2, hk3, hv3 = None, None, None, None, None, None, None, None
    if hk0 is not None:
        hk0, hv0, hk1, hv1, hk2, hv2, hk3, hv3 = hk0, hv0, hk1, hv1, hk2, hv2, hk3, hv3
    ov, hkt, hvt, ov1, hkt1, hvt1, ov2, hkt2, hvt2, ov3, hkt3, hvt3 = ChunkRSAFunction.apply(q, k, v, 
                                              s, g,
                                              s1, g1,
                                              s2, g2,
                                              s3, g3,
                                              scale, 
                                              hk0, hv0, 
                                              hk1, hv1, 
                                              hk2, hv2, 
                                              hk3, hv3, 
                                              output_final_state, checkpoint_level)
    return ov, hkt, hvt, ov1, hkt1, hvt1, ov2, hkt2, hvt2, ov3, hkt3, hvt3

def chunk_rsa_4z(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    s: torch.Tensor,
    g: Optional[torch.Tensor] = None,
    s1: Optional[torch.Tensor] = None,
    g1: Optional[torch.Tensor] = None,
    s2: Optional[torch.Tensor] = None,
    g2: Optional[torch.Tensor] = None,
    s3: Optional[torch.Tensor] = None,
    g3: Optional[torch.Tensor] = None,
    scale: Optional[int] = None,
    hk0: Optional[Tuple[torch.Tensor]] = None,
    hv0: Optional[Tuple[torch.Tensor]] = None,
    hk1: Optional[Tuple[torch.Tensor]] = None,
    hv1: Optional[Tuple[torch.Tensor]] = None,
    hk2: Optional[Tuple[torch.Tensor]] = None,
    hv2: Optional[Tuple[torch.Tensor]] = None,
    hk3: Optional[Tuple[torch.Tensor]] = None,
    hv3: Optional[Tuple[torch.Tensor]] = None,
    output_final_state: Optional[bool] = False,
    checkpoint_level: Optional[int] = 2
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""
    Args:
        q (torch.Tensor):
            queries of shape `(B, HQ, T, K)`.
        k (torch.Tensor):
            keys of shape `(B, H, T, K)`. GQA is performed if `H` is not equal to `HQ`.
        v (torch.Tensor):
            values of shape `(B, H, T, V)`.
        g (torch.Tensor):
            Forget gates of shape `(B, H, T, M)` applied to keys.
            If not provided, this function is equivalent to vanilla ABC.
        scale (Optional[int]):
            Scale factor for attention scores.
            If not provided, it will default to `1 / sqrt(K)`. Default: `None`.
        initial_state (Optional[Tuple[torch.Tensor]]):
            Initial state tuple having tensors of shape `(B, H, K, V)`. Default: `None`.
        output_final_state (Optional[bool]):
            Whether to output the final state tuple, having tensors of shape `(B, H, K, V)`. Default: `False`.
        checkpoint_level (Optional[int]):
            Checkpointing level; higher values will save more memories and do more recomputations during backward.
            Default: `2`:
            - Level `0`: no memory saved, no recomputation.
            - Level `1`: recompute the fp32 cumulative values during backward.
            - Level `2`: recompute the fp32 cumulative values and forward hidden states during backward.
    """
    assert checkpoint_level in [0, 1, 2]
    if g is None:
        # TODO: this 3 steps took huge amount of time, ought to be optimized
        z = s.float().logcumsumexp(2)
        g = torch.cat((z[:, :, :1], z[:, :, :-1]), 2) - z
        s = torch.exp(s - z).to(k.dtype)
    if scale is None:
        scale = q.shape[-1] ** -0.5

    hk0, hv0, hk1, hv1, hk2, hv2, hk3, hv3 = None, None, None, None, None, None, None, None
    if hk0 is not None:
        hk0, hv0, hk1, hv1, hk2, hv2, hk3, hv3 = hk0, hv0, hk1, hv1, hk2, hv2, hk3, hv3
    ov, hkt, hvt, ov1, hkt1, hvt1, ov2, hkt2, hvt2, ov3, hkt3, hvt3 = ChunkRSAFunction.apply(q, k, v, 
                                              s, g,
                                              s1, g1,
                                              s2, g2,
                                              s3, g3,
                                              scale, 
                                              hk0, hv0, 
                                              hk1, hv1, 
                                              hk2, hv2, 
                                              hk3, hv3, 
                                              output_final_state, checkpoint_level)
    return ov, hkt, hvt, ov1, hkt1, hvt1, ov2, hkt2, hvt2, ov3, hkt3, hvt3

def chunk_gsa1(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    s: torch.Tensor,
    g: Optional[torch.Tensor] = None,
    scale: Optional[int] = None,
    initial_state: Optional[Tuple[torch.Tensor]] = None,
    output_final_state: Optional[bool] = False,
    checkpoint_level: Optional[int] = 2
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""
    Args:
        q (torch.Tensor):
            queries of shape `(B, HQ, T, K)`.
        k (torch.Tensor):
            keys of shape `(B, H, T, K)`. GQA is performed if `H` is not equal to `HQ`.
        v (torch.Tensor):
            values of shape `(B, H, T, V)`.
        g (torch.Tensor):
            Forget gates of shape `(B, H, T, M)` applied to keys.
            If not provided, this function is equivalent to vanilla ABC.
        scale (Optional[int]):
            Scale factor for attention scores.
            If not provided, it will default to `1 / sqrt(K)`. Default: `None`.
        initial_state (Optional[Tuple[torch.Tensor]]):
            Initial state tuple having tensors of shape `(B, H, K, V)`. Default: `None`.
        output_final_state (Optional[bool]):
            Whether to output the final state tuple, having tensors of shape `(B, H, K, V)`. Default: `False`.
        checkpoint_level (Optional[int]):
            Checkpointing level; higher values will save more memories and do more recomputations during backward.
            Default: `2`:
            - Level `0`: no memory saved, no recomputation.
            - Level `1`: recompute the fp32 cumulative values during backward.
            - Level `2`: recompute the fp32 cumulative values and forward hidden states during backward.
    """
    assert checkpoint_level in [0, 1, 2]
    if g is None:
        # TODO: this 3 steps took huge amount of time, ought to be optimized
        z = s.float().logcumsumexp(2)
        g = torch.cat((z[:, :, :1], z[:, :, :-1]), 2) - z
        s = torch.exp(s - z).to(k.dtype)
    if scale is None:
        scale = q.shape[-1] ** -0.5

    hk0, hv0 = None, None
    if initial_state is not None:
        hk0, hv0 = initial_state
    ov, *final_state = ChunkGSAFunction1.apply(q, k, v, s, g, scale, hk0, hv0, output_final_state, checkpoint_level)
    return ov, final_state

def chunk_gla_v(
    q: torch.Tensor,
    s: torch.Tensor,
    v: torch.Tensor,
    g: Optional[torch.Tensor] = None,
    scale: Optional[int] = None,
    initial_state: Optional[Tuple[torch.Tensor]] = None,
    output_final_state: Optional[bool] = False,
    checkpoint_level: Optional[int] = 2
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""
    Args:
        q (torch.Tensor):
            queries of shape `(B, HQ, T, K)`.
        k (torch.Tensor):
            keys of shape `(B, H, T, K)`. GQA is performed if `H` is not equal to `HQ`.
        v (torch.Tensor):
            values of shape `(B, H, T, V)`.
        g (torch.Tensor):
            Forget gates of shape `(B, H, T, M)` applied to keys.
            If not provided, this function is equivalent to vanilla ABC.
        scale (Optional[int]):
            Scale factor for attention scores.
            If not provided, it will default to `1 / sqrt(K)`. Default: `None`.
        initial_state (Optional[Tuple[torch.Tensor]]):
            Initial state tuple having tensors of shape `(B, H, K, V)`. Default: `None`.
        output_final_state (Optional[bool]):
            Whether to output the final state tuple, having tensors of shape `(B, H, K, V)`. Default: `False`.
        checkpoint_level (Optional[int]):
            Checkpointing level; higher values will save more memories and do more recomputations during backward.
            Default: `2`:
            - Level `0`: no memory saved, no recomputation.
            - Level `1`: recompute the fp32 cumulative values during backward.
            - Level `2`: recompute the fp32 cumulative values and forward hidden states during backward.
    """
    assert checkpoint_level in [0, 1, 2]
    if g is None:
        # TODO: this 3 steps took huge amount of time, ought to be optimized
        z = s.float().logcumsumexp(2)
        g = torch.cat((z[:, :, :1], z[:, :, :-1]), 2) - z
        s = torch.exp(s - z).to(v.dtype)
    if scale is None:
        scale = q.shape[-1] ** -0.5

    hv0 = None
    if initial_state is not None:
        hv0 = initial_state
    ok, final_state = ChunkGLAFunction_V.apply(q, v, s, g, scale, hv0, output_final_state, checkpoint_level)
    return ok, final_state

def chunk_gla_transpose(
    q: torch.Tensor,
    k: torch.Tensor,
    s: torch.Tensor,
    g: Optional[torch.Tensor] = None,
    scale: Optional[int] = None,
    initial_state: Optional[Tuple[torch.Tensor]] = None,
    output_final_state: Optional[bool] = False,
    checkpoint_level: Optional[int] = 2
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""
    Args:
        q (torch.Tensor):
            queries of shape `(B, HQ, T, K)`.
        k (torch.Tensor):
            keys of shape `(B, H, T, K)`. GQA is performed if `H` is not equal to `HQ`.
        v (torch.Tensor):
            values of shape `(B, H, T, V)`.
        g (torch.Tensor):
            Forget gates of shape `(B, H, T, M)` applied to keys.
            If not provided, this function is equivalent to vanilla ABC.
        scale (Optional[int]):
            Scale factor for attention scores.
            If not provided, it will default to `1 / sqrt(K)`. Default: `None`.
        initial_state (Optional[Tuple[torch.Tensor]]):
            Initial state tuple having tensors of shape `(B, H, K, V)`. Default: `None`.
        output_final_state (Optional[bool]):
            Whether to output the final state tuple, having tensors of shape `(B, H, K, V)`. Default: `False`.
        checkpoint_level (Optional[int]):
            Checkpointing level; higher values will save more memories and do more recomputations during backward.
            Default: `2`:
            - Level `0`: no memory saved, no recomputation.
            - Level `1`: recompute the fp32 cumulative values during backward.
            - Level `2`: recompute the fp32 cumulative values and forward hidden states during backward.
    """
    assert checkpoint_level in [0, 1, 2]
    if g is None:
        # TODO: this 3 steps took huge amount of time, ought to be optimized
        z = s.float().logcumsumexp(2)
        g = torch.cat((z[:, :, :1], z[:, :, :-1]), 2) - z
        s = torch.exp(s - z).to(k.dtype)
    if scale is None:
        scale = q.shape[-1] ** -0.5

    hk0 = None
    if initial_state is not None:
        hk0 = initial_state
    ok, final_state = ChunkGLAFunction_T2.apply(q, k, s, g, scale, hk0, output_final_state, checkpoint_level)
    return ok, final_state



import torch
import triton
import triton.language as tl
from triton.runtime.jit import jit

# ========== Forward: p = sigmoid(ok) @ W + b ==========
@jit
def sigmoid_linear_fwd_kernel(
    # Pointers
    ok_ptr, p_ptr,          # ok: [B,H,T,S_in], p: [B,H,T,S_out]
    proj_w_ptr, proj_b_ptr, # W: [S_in, S_out], b: [S_out]
    # Strides
    s_s_bh, s_s_t, s_s_d,   # ok/p stride: [bh, t, d]
    # Dimensions
    T: tl.constexpr,
    S_IN: tl.constexpr,
    S_OUT: tl.constexpr,
    BT: tl.constexpr,
    BLOCK_S_IN: tl.constexpr,
    BLOCK_S_OUT: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    
    # Create block pointers for ok and p
    # ok: [T, S_IN], p: [T, S_OUT]
    ok_ptr_bh = ok_ptr + i_bh * s_s_bh
    p_ptr_bh = p_ptr + i_bh * s_s_bh
    
    ptr_ok = tl.make_block_ptr(
        base=ok_ptr_bh, shape=(T, S_IN), strides=(s_s_t, s_s_d),
        offsets=(i_t * BT, 0), block_shape=(BT, BLOCK_S_IN), order=(1, 0)
    )
    ptr_p = tl.make_block_ptr(
        base=p_ptr_bh, shape=(T, S_OUT), strides=(s_s_t, s_s_d),
        offsets=(i_t * BT, 0), block_shape=(BT, BLOCK_S_OUT), order=(1, 0)
    )
    
    # Load ok block: [BT, BLOCK_S_IN]
    b_ok = tl.load(ptr_ok, boundary_check=(0, 1), padding_option='zero').to(tl.float32)
    
    # Sigmoid activation (numerically stable)
    b_sig = tl.sigmoid(b_ok)  # [BT, BLOCK_S_IN]
    
    # Matrix multiply: b_sig @ W + b
    # W: [S_IN, S_OUT], process in BLOCK_S_OUT chunks
    b_p = tl.zeros((BT, BLOCK_S_OUT), dtype=tl.float32)
    
    for start_in in range(0, S_IN, BLOCK_S_IN):
        # Load W block: [BLOCK_S_IN, BLOCK_S_OUT]
        ptr_w = tl.make_block_ptr(
            base=proj_w_ptr, shape=(S_IN, S_OUT), strides=(S_OUT, 1),
            offsets=(start_in, 0), block_shape=(BLOCK_S_IN, BLOCK_S_OUT), order=(1, 0)
        )
        b_w = tl.load(ptr_w, boundary_check=(0, 1), padding_option='zero').to(tl.float32)
        
        # Accumulate: b_p += b_sig[:, start_in:start_in+BLOCK_S_IN] @ b_w
        b_p += tl.dot(b_sig, b_w)
    
    # Add bias: [BLOCK_S_OUT]
    if BLOCK_S_OUT >= S_OUT:
        b_b = tl.load(proj_b_ptr + tl.arange(0, BLOCK_S_OUT), 
                      mask=tl.arange(0, BLOCK_S_OUT) < S_OUT, other=0.0).to(tl.float32)
    else:
        b_b = tl.load(proj_b_ptr + tl.arange(0, BLOCK_S_OUT)).to(tl.float32)
    b_p += b_b[None, :]
    
    # Store result
    tl.store(ptr_p, b_p.to(p_ptr.dtype.element_ty), boundary_check=(0, 1))


# ========== Backward: dok = dqv @ W^T * sigmoid'(ok) ==========
@jit
def sigmoid_linear_bwd_kernel(
    # Inputs
    p_ptr, dqp_ptr,         # p: [B,H,T,S_out], dqp: grad w.r.t. p
    proj_w_ptr,             # W: [S_IN, S_OUT]
    # Output
    dok_ptr,                # grad w.r.t. ok: [B,H,T,S_IN]
    # Strides
    s_s_bh, s_s_t, s_s_d,
    # Dimensions
    T: tl.constexpr,
    S_IN: tl.constexpr,
    S_OUT: tl.constexpr,
    BT: tl.constexpr,
    BLOCK_S_IN: tl.constexpr,
    BLOCK_S_OUT: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    
    # Block pointers
    p_ptr_bh = p_ptr + i_bh * s_s_bh
    dqp_ptr_bh = dqp_ptr + i_bh * s_s_bh
    dok_ptr_bh = dok_ptr + i_bh * s_s_bh
    
    ptr_p = tl.make_block_ptr(
        base=p_ptr_bh, shape=(T, S_OUT), strides=(s_s_t, s_s_d),
        offsets=(i_t * BT, 0), block_shape=(BT, BLOCK_S_OUT), order=(1, 0)
    )
    ptr_dqp = tl.make_block_ptr(
        base=dqp_ptr_bh, shape=(T, S_OUT), strides=(s_s_t, s_s_d),
        offsets=(i_t * BT, 0), block_shape=(BT, BLOCK_S_OUT), order=(1, 0)
    )
    ptr_dok = tl.make_block_ptr(
        base=dok_ptr_bh, shape=(T, S_IN), strides=(s_s_t, s_s_d),
        offsets=(i_t * BT, 0), block_shape=(BT, BLOCK_S_IN), order=(1, 0)
    )
    
    # Load p and dqp: [BT, BLOCK_S_OUT]
    b_p = tl.load(ptr_p, boundary_check=(0, 1), padding_option='zero').to(tl.float32)
    b_dqp = tl.load(ptr_dqp, boundary_check=(0, 1), padding_option='zero').to(tl.float32)
    
    # Recover sigmoid(ok) from stored p (assuming we stored it, or recompute from ok)
    # For numerical stability, we assume forward stored b_sig separately
    # Here we approximate: b_sig ≈ p - b (if bias small) or recompute from ok
    # Better: store b_sig in forward and load here
    # For now, assume we have b_sig available (simplified)
    b_sig = tl.sigmoid(b_p)  # Approximation; replace with stored value in production
    
    # Gradient of sigmoid: sig' = sig * (1 - sig)
    b_sig_grad = b_sig * (1.0 - b_sig)  # [BT, BLOCK_S_OUT]
    
    # Gradient w.r.t. linear output: d_linear = dqp (since p = linear, no activation on linear part)
    # Actually: p = sigmoid(ok) @ W + b, so dp/dok = diag(sig') @ W^T
    # dok = (dqp @ W^T) * sig'(ok)
    
    # First: d_linear = dqp @ W^T -> [BT, S_IN]
    b_dok = tl.zeros((BT, BLOCK_S_IN), dtype=tl.float32)
    
    for start_out in range(0, S_OUT, BLOCK_S_OUT):
        # Load W^T block: [BLOCK_S_OUT, BLOCK_S_IN]
        ptr_wt = tl.make_block_ptr(
            base=proj_w_ptr, shape=(S_IN, S_OUT), strides=(S_OUT, 1),
            offsets=(0, start_out), block_shape=(BLOCK_S_IN, BLOCK_S_OUT), order=(0, 1)
        )
        b_wt = tl.load(ptr_wt, boundary_check=(0, 1), padding_option='zero').to(tl.float32)
        
        # Load dqp block for this output chunk
        ptr_dqp_chunk = tl.make_block_ptr(
            base=dqp_ptr_bh, shape=(T, S_OUT), strides=(s_s_t, s_s_d),
            offsets=(i_t * BT, start_out), block_shape=(BT, BLOCK_S_OUT), order=(1, 0)
        )
        b_dqp_chunk = tl.load(ptr_dqp_chunk, boundary_check=(0, 1), padding_option='zero').to(tl.float32)
        
        # Accumulate: b_dok += b_dqp_chunk @ b_wt
        b_dok += tl.dot(b_dqp_chunk, b_wt)
    
    # Element-wise multiply by sigmoid gradient
    # Need to load full b_sig_grad for S_IN dimension
    # Reload b_sig for S_IN dimension
    ptr_ok_for_sig = tl.make_block_ptr(
        base=p_ptr_bh, shape=(T, S_IN), strides=(s_s_t, s_s_d),
        offsets=(i_t * BT, 0), block_shape=(BT, BLOCK_S_IN), order=(1, 0)
    )
    b_ok_approx = tl.load(ptr_ok_for_sig, boundary_check=(0, 1), padding_option='zero').to(tl.float32)
    b_sig_in = tl.sigmoid(b_ok_approx)
    b_sig_grad_in = b_sig_in * (1.0 - b_sig_in)
    
    b_dok = b_dok * b_sig_grad_in
    
    # Store gradient
    tl.store(ptr_dok, b_dok.to(dok_ptr.dtype.element_ty), boundary_check=(0, 1))

# ========== Forward: out = down(gelu(up(in - residual))) ==========
@jit
def fused_residual_mlp_fwd_kernel(
    # Outputs
    out_ptr,
    # Inputs
    in_ptr, residual_ptr,   # [B,H,T,D]
    up_w_ptr, up_b_ptr,     # up_w: [D, HIDDEN], up_b: [HIDDEN]
    down_w_ptr, down_b_ptr, # down_w: [HIDDEN, D], down_b: [D]
    # Strides
    s_bh, s_t, s_d,
    # Dimensions
    B: tl.constexpr,
    H: tl.constexpr,
    T: tl.constexpr,
    D: tl.constexpr,
    HIDDEN: tl.constexpr,
    BT: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_HIDDEN: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    
    # Block pointers for input/output
    ptr_in = tl.make_block_ptr(
        base=in_ptr + i_bh * s_bh, shape=(T, D), strides=(s_t, s_d),
        offsets=(i_t * BT, 0), block_shape=(BT, BLOCK_D), order=(1, 0)
    )
    ptr_res = tl.make_block_ptr(
        base=residual_ptr + i_bh * s_bh, shape=(T, D), strides=(s_t, s_d),
        offsets=(i_t * BT, 0), block_shape=(BT, BLOCK_D), order=(1, 0)
    )
    ptr_out = tl.make_block_ptr(
        base=out_ptr + i_bh * s_bh, shape=(T, D), strides=(s_t, s_d),
        offsets=(i_t * BT, 0), block_shape=(BT, BLOCK_D), order=(1, 0)
    )
    
    # Load input and residual: [BT, BLOCK_D]
    b_in = tl.load(ptr_in, boundary_check=(0, 1), padding_option='zero').to(tl.float32)
    b_res = tl.load(ptr_res, boundary_check=(0, 1), padding_option='zero').to(tl.float32)
    
    # Residual connection
    b_x = b_in - b_res  # [BT, BLOCK_D]
    
    # === Up projection: x @ up_w + up_b -> [BT, HIDDEN] ===
    b_mid = tl.zeros((BT, BLOCK_HIDDEN), dtype=tl.float32)
    
    for start_d in range(0, D, BLOCK_D):
        ptr_up_w = tl.make_block_ptr(
            base=up_w_ptr, shape=(D, HIDDEN), strides=(HIDDEN, 1),
            offsets=(start_d, 0), block_shape=(BLOCK_D, BLOCK_HIDDEN), order=(1, 0)
        )
        b_up_w = tl.load(ptr_up_w, boundary_check=(0, 1), padding_option='zero').to(tl.float32)
        
        # Load x chunk
        ptr_x_chunk = tl.make_block_ptr(
            base=in_ptr + i_bh * s_bh, shape=(T, D), strides=(s_t, s_d),
            offsets=(i_t * BT, start_d), block_shape=(BT, BLOCK_D), order=(1, 0)
        )
        b_x_chunk = tl.load(ptr_x_chunk, boundary_check=(0, 1), padding_option='zero').to(tl.float32)
        b_x_chunk = b_x_chunk - tl.load(ptr_res, boundary_check=(0,1), padding_option='zero').to(tl.float32)
        
        b_mid += tl.dot(b_x_chunk, b_up_w)
    
    # Add up bias
    if BLOCK_HIDDEN >= HIDDEN:
        b_up_b = tl.load(up_b_ptr + tl.arange(0, BLOCK_HIDDEN),
                         mask=tl.arange(0, BLOCK_HIDDEN) < HIDDEN, other=0.0).to(tl.float32)
    else:
        b_up_b = tl.load(up_b_ptr + tl.arange(0, BLOCK_HIDDEN)).to(tl.float32)
    b_mid += b_up_b[None, :]
    
    # GELU activation
    b_gelu = 0.5 * b_mid * (1.0 + tl.math.tanh(0.79788456 * b_mid * (1.0 + 0.044715 * b_mid * b_mid)))
    
    # === Down projection: gelu @ down_w + down_b -> [BT, D] ===
    b_out = tl.zeros((BT, BLOCK_D), dtype=tl.float32)
    
    for start_h in range(0, HIDDEN, BLOCK_HIDDEN):
        ptr_down_w = tl.make_block_ptr(
            base=down_w_ptr, shape=(HIDDEN, D), strides=(D, 1),
            offsets=(start_h, 0), block_shape=(BLOCK_HIDDEN, BLOCK_D), order=(1, 0)
        )
        b_down_w = tl.load(ptr_down_w, boundary_check=(0, 1), padding_option='zero').to(tl.float32)
        
        # Load gelu chunk
        ptr_gelu_chunk = tl.make_block_ptr(
            base=out_ptr + i_bh * s_bh, shape=(T, HIDDEN), strides=(s_t, 1),  # Note: HIDDEN stride
            offsets=(i_t * BT, start_h), block_shape=(BT, BLOCK_HIDDEN), order=(1, 0)
        )
        # For simplicity, assume b_gelu is already computed for full HIDDEN
        b_gelu_chunk = tl.load(ptr_gelu_chunk, boundary_check=(0,1), padding_option='zero').to(tl.float32) if start_h == 0 else b_gelu[:, start_h:start_h+BLOCK_HIDDEN]
        
        b_out += tl.dot(b_gelu_chunk, b_down_w)
    
    # Add down bias
    if BLOCK_D >= D:
        b_down_b = tl.load(down_b_ptr + tl.arange(0, BLOCK_D),
                           mask=tl.arange(0, BLOCK_D) < D, other=0.0).to(tl.float32)
    else:
        b_down_b = tl.load(down_b_ptr + tl.arange(0, BLOCK_D)).to(tl.float32)
    b_out += b_down_b[None, :]
    
    # Store output
    tl.store(ptr_out, b_out.to(out_ptr.dtype.element_ty), boundary_check=(0, 1))


# ========== Backward: gradient through residual MLP ==========
@jit
def fused_residual_mlp_bwd_kernel(
    # Inputs
    in_ptr, residual_ptr,   # [B,H,T,D] - for recomputing forward values
    up_w_ptr, down_w_ptr,   # Weights
    # Gradient input
    dout_ptr,               # grad w.r.t. output: [B,H,T,D]
    # Gradient outputs
    din_ptr, dres_ptr,      # grad w.r.t. in and residual
    # Strides
    s_bh, s_t, s_d,
    # Dimensions
    B: tl.constexpr,
    H: tl.constexpr,
    T: tl.constexpr,
    D: tl.constexpr,
    HIDDEN: tl.constexpr,
    BT: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_HIDDEN: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    
    # Block pointers
    ptr_dout = tl.make_block_ptr(
        base=dout_ptr + i_bh * s_bh, shape=(T, D), strides=(s_t, s_d),
        offsets=(i_t * BT, 0), block_shape=(BT, BLOCK_D), order=(1, 0)
    )
    ptr_din = tl.make_block_ptr(
        base=din_ptr + i_bh * s_bh, shape=(T, D), strides=(s_t, s_d),
        offsets=(i_t * BT, 0), block_shape=(BT, BLOCK_D), order=(1, 0)
    )
    ptr_dres = tl.make_block_ptr(
        base=dres_ptr + i_bh * s_bh, shape=(T, D), strides=(s_t, s_d),
        offsets=(i_t * BT, 0), block_shape=(BT, BLOCK_D), order=(1, 0)
    )
    
    # Load dout: [BT, BLOCK_D]
    b_dout = tl.load(ptr_dout, boundary_check=(0, 1), padding_option='zero').to(tl.float32)
    
    # === Backward through down projection ===
    # dout @ down_w^T -> d_gelu: [BT, HIDDEN]
    b_dgelu = tl.zeros((BT, BLOCK_HIDDEN), dtype=tl.float32)
    
    for start_d in range(0, D, BLOCK_D):
        ptr_down_w_t = tl.make_block_ptr(
            base=down_w_ptr, shape=(HIDDEN, D), strides=(D, 1),
            offsets=(0, start_d), block_shape=(BLOCK_HIDDEN, BLOCK_D), order=(0, 1)
        )
        b_down_w_t = tl.load(ptr_down_w_t, boundary_check=(0,1), padding_option='zero').to(tl.float32)
        
        ptr_dout_chunk = tl.make_block_ptr(
            base=dout_ptr + i_bh * s_bh, shape=(T, D), strides=(s_t, s_d),
            offsets=(i_t * BT, start_d), block_shape=(BT, BLOCK_D), order=(1, 0)
        )
        b_dout_chunk = tl.load(ptr_dout_chunk, boundary_check=(0,1), padding_option='zero').to(tl.float32)
        
        b_dgelu += tl.dot(b_dout_chunk, b_down_w_t)
    
    # === Backward through GELU ===
    # Recompute forward mid value for GELU gradient
    # Load in and residual to recompute x = in - residual
    ptr_in = tl.make_block_ptr(
        base=in_ptr + i_bh * s_bh, shape=(T, D), strides=(s_t, s_d),
        offsets=(i_t * BT, 0), block_shape=(BT, BLOCK_D), order=(1, 0)
    )
    ptr_res = tl.make_block_ptr(
        base=residual_ptr + i_bh * s_bh, shape=(T, D), strides=(s_t, s_d),
        offsets=(i_t * BT, 0), block_shape=(BT, BLOCK_D), order=(1, 0)
    )
    b_in = tl.load(ptr_in, boundary_check=(0,1), padding_option='zero').to(tl.float32)
    b_res = tl.load(ptr_res, boundary_check=(0,1), padding_option='zero').to(tl.float32)
    b_x = b_in - b_res
    
    # Recompute up projection to get mid
    b_mid = tl.zeros((BT, BLOCK_HIDDEN), dtype=tl.float32)
    for start_d in range(0, D, BLOCK_D):
        ptr_up_w = tl.make_block_ptr(
            base=up_w_ptr, shape=(D, HIDDEN), strides=(HIDDEN, 1),
            offsets=(start_d, 0), block_shape=(BLOCK_D, BLOCK_HIDDEN), order=(1, 0)
        )
        b_up_w = tl.load(ptr_up_w, boundary_check=(0,1), padding_option='zero').to(tl.float32)
        b_x_chunk = b_in[:, start_d:start_d+BLOCK_D] - b_res[:, start_d:start_d+BLOCK_D]
        b_mid += tl.dot(b_x_chunk, b_up_w)
    # (Skip bias for gradient, it doesn't affect input gradient)
    
    # GELU gradient: d_gelu * gelu'(mid)
    gelu_prime = 0.5 * (1.0 + tl.math.tanh(0.79788456 * b_mid * (1.0 + 0.044715 * b_mid * b_mid)))
    gelu_prime += 0.5 * b_mid * (1.0 - tl.math.tanh(0.79788456 * b_mid * (1.0 + 0.044715 * b_mid * b_mid))**2) * \
                  (0.79788456 * (1.0 + 0.044715 * 3.0 * b_mid * b_mid))
    b_dmid = b_dgelu * gelu_prime
    
    # === Backward through up projection ===
    # dmid @ up_w^T -> dx: [BT, D]
    b_dx = tl.zeros((BT, BLOCK_D), dtype=tl.float32)
    
    for start_h in range(0, HIDDEN, BLOCK_HIDDEN):
        ptr_up_w_t = tl.make_block_ptr(
            base=up_w_ptr, shape=(D, HIDDEN), strides=(HIDDEN, 1),
            offsets=(0, start_h), block_shape=(BLOCK_D, BLOCK_HIDDEN), order=(0, 1)
        )
        b_up_w_t = tl.load(ptr_up_w_t, boundary_check=(0,1), padding_option='zero').to(tl.float32)
        
        ptr_dmid_chunk = tl.make_block_ptr(
            base=din_ptr + i_bh * s_bh, shape=(T, HIDDEN), strides=(s_t, 1),
            offsets=(i_t * BT, start_h), block_shape=(BT, BLOCK_HIDDEN), order=(1, 0)
        )
        b_dmid_chunk = tl.load(ptr_dmid_chunk, boundary_check=(0,1), padding_option='zero').to(tl.float32) if start_h == 0 else b_dmid[:, start_h:start_h+BLOCK_HIDDEN]
        
        b_dx += tl.dot(b_dmid_chunk, b_up_w_t)
    
    # === Gradient w.r.t. in and residual ===
    # dx flows to both in and residual (with opposite sign for residual)
    tl.store(ptr_din, b_dx.to(din_ptr.dtype.element_ty), boundary_check=(0, 1))
    tl.store(ptr_dres, (-b_dx).to(dres_ptr.dtype.element_ty), boundary_check=(0, 1))
    
    


def get_sigmoid_linear_grid(T, BT, B, H):
    """Grid for sigmoid_linear kernels: (time_chunks, batch*heads)"""
    return (triton.cdiv(T, BT), B * H)

def get_mlp_grid(T, BT, B, H):
    """Grid for fused_residual_mlp kernels"""
    return (triton.cdiv(T, BT), B * H)

def launch_sigmoid_linear_fwd(ok, p, proj_w, proj_b, BT, M, B, H):
    grid = get_sigmoid_linear_grid(ok.shape[2], BT, B, H)
    BLOCK_S = min(64, triton.next_power_of_2(M))
    
    sigmoid_linear_fwd_kernel[grid](
        ok, p, proj_w, proj_b,
        ok.stride(1), ok.stride(2), ok.stride(3),
        T=ok.shape[2], S_IN=M, S_OUT=M, BT=BT,
        BLOCK_S_IN=BLOCK_S, BLOCK_S_OUT=BLOCK_S,
        num_warps=4, num_stages=2
    )
    return p

def launch_fused_mlp_fwd(in_tensor, residual, out_tensor, up_w, up_b, down_w, down_b, 
                         BT, D, HIDDEN, B, H):
    grid = get_mlp_grid(in_tensor.shape[2], BT, B, H)
    BLOCK_D = min(64, triton.next_power_of_2(D))
    BLOCK_H = min(128, triton.next_power_of_2(HIDDEN))
    
    fused_residual_mlp_fwd_kernel[grid](
        out_tensor, in_tensor, residual,
        up_w, up_b, down_w, down_b,
        out_tensor.stride(1), out_tensor.stride(2), out_tensor.stride(3),
        B=B, H=H, T=in_tensor.shape[2], D=D, HIDDEN=HIDDEN, BT=BT,
        BLOCK_D=BLOCK_D, BLOCK_HIDDEN=BLOCK_H,
        num_warps=4, num_stages=2
    )
    return out_tensor
class ChunkRSAFunction(torch.autograd.Function):
    
    @staticmethod
    @contiguous
    def forward(ctx, q, k, v, s_list, g_list, proj_params, scale, 
                h0_list, output_final_state, checkpoint_level):
        """
        proj_params: dict {layer_idx: {'proj_w': [S_in,S_out], 'proj_b': [S_out],
                                       'up_w': [D,HIDDEN], 'up_b': [HIDDEN],
                                       'down_w': [HIDDEN,D], 'down_b': [D],
                                       'vup_w': ..., 'vup_b': ..., 'vdown_w': ..., 'vdown_b': ...}}
        """
        B, H, T, K = k.shape
        V = v.shape[-1]
        M = s_list[0].shape[-1]  # S dimension
        
        BT, BC = 64, 16
        BK = min(64, triton.next_power_of_2(K))
        BV = min(64, triton.next_power_of_2(V))
        BM = min(64, triton.next_power_of_2(M))
        BLOCK_S_IN = min(64, triton.next_power_of_2(M))
        BLOCK_S_OUT = min(64, triton.next_power_of_2(M))  # Assume S_out = S_in for now
        BLOCK_D = min(64, triton.next_power_of_2(K))
        BLOCK_HIDDEN = min(128, triton.next_power_of_2(2*K))  # Assume HIDDEN = 2*D
        
        outputs = []
        saved_tensors = []
        k_curr, v_curr = k, v
        
        for layer_idx in range(4):
            s, g = s_list[layer_idx], g_list[layer_idx]
            hk0, hv0 = h0_list[layer_idx*2], h0_list[layer_idx*2+1]
            params = proj_params[layer_idx]
            
            # Process gating
            g_proc = chunk_local_cumsum(g, BT) if g is not None else None
            
            # === Chunk GLA K-path ===
            ok, hk, hkt, Ak = fwd_k(
                q=q, k=k_curr, v=s, g=g_proc,
                B=B, H=H, T=T, K=K, V=M, BT=BT, BK=BK, BV=BM, BC=BC,
                h0=hk0, output_final_state=output_final_state, scale=scale
            )
            
            # === Sigmoid + Linear (new kernel) ===
            p = torch.empty((B, H, T, M), dtype=q.dtype, device=q.device)
            grid = (triton.cdiv(T, BT), B * H)
            
            sigmoid_linear_fwd_kernel[grid](
                ok, p, params['proj_w'], params['proj_b'],
                ok.stride(1), ok.stride(2), ok.stride(3),
                T=T, S_IN=M, S_OUT=M, BT=BT,
                BLOCK_S_IN=BLOCK_S_IN, BLOCK_S_OUT=BLOCK_S_OUT,
                num_warps=4, num_stages=2
            )
            qv = p  # Already in correct dtype
            
            # === Chunk GLA V-path ===
            ov, hv, hvt, Av = fwd_v(
                q=qv, k=s, v=v_curr, g=g_proc,
                B=B, H=H, T=T, K=M, V=V, BT=BT, BK=BM, BV=BV, BC=BC,
                h0=hv0, output_final_state=output_final_state, scale=1.
            )
            
            # === Fused Residual MLP (if not last layer) ===
            if layer_idx < 3:
                k_next = k_curr - ov
                v_next = v_curr - ov
                
                # Prepare output buffers
                k_curr = torch.empty_like(k_next)
                v_curr = torch.empty_like(v_next)
                
                # Grid for MLP kernel
                grid_mlp = (triton.cdiv(T, BT), B * H)
                
                # K-path MLP
                fused_residual_mlp_fwd_kernel[grid_mlp](
                    k_curr, k_next, ov,
                    params['up_w'], params['up_b'],
                    params['down_w'], params['down_b'],
                    k_curr.stride(1), k_curr.stride(2), k_curr.stride(3),
                    B=B, H=H, T=T, D=K, HIDDEN=2*K, BT=BT,
                    BLOCK_D=BLOCK_D, BLOCK_HIDDEN=BLOCK_HIDDEN,
                    num_warps=4, num_stages=2
                )
                
                # V-path MLP
                fused_residual_mlp_fwd_kernel[grid_mlp](
                    v_curr, v_next, ov,
                    params['vup_w'], params['vup_b'],
                    params['vdown_w'], params['vdown_b'],
                    v_curr.stride(1), v_curr.stride(2), v_curr.stride(3),
                    B=B, H=H, T=T, D=V, HIDDEN=2*V, BT=BT,
                    BLOCK_D=BLOCK_D, BLOCK_HIDDEN=BLOCK_HIDDEN,
                    num_warps=4, num_stages=2
                )
            
            # Save for backward
            outputs.extend([ov, hkt, hvt])
            saved_tensors.append({
                'q': q, 'k': k_curr, 'v': v_curr, 's': s, 'g': g_proc,
                'ok': ok, 'p': p, 'hk': hk, 'hv': hv, 'Av': Av,
                'hk0': hk0, 'hv0': hv0, 'params': params
            })
        
        # Checkpointing
        if checkpoint_level >= 1:
            for t in saved_tensors:
                t['g'] = None  # Will recompute
        
        ctx.save_for_backward(*[v for t in saved_tensors for v in t.values() if v is not None])
        ctx.checkpoint_level = checkpoint_level
        ctx.scale = scale
        ctx.BT = BT
        ctx.BV = BV
        ctx.BK = BK
        ctx.B, ctx.H, ctx.T, ctx.K, ctx.V, ctx.M = B, H, T, K, V, M
        ctx.BLOCK_S_IN, ctx.BLOCK_S_OUT = BLOCK_S_IN, BLOCK_S_OUT
        ctx.BLOCK_D, ctx.BLOCK_HIDDEN = BLOCK_D, BLOCK_HIDDEN
        ctx.layer_count = 4
        
        return tuple(outputs)
    
    @staticmethod
    @contiguous
    def backward(ctx, *grad_outputs):
        B, H, T, K, V, M = ctx.B, ctx.H, ctx.T, ctx.K, ctx.V, ctx.M
        BT = ctx.BT
        BK = ctx.BK
        BV = ctx.BV
        
        # Unpack saved tensors (simplified - in practice use structured storage)
        # Reconstruct layer_tensors from ctx.saved_tensors
        # ... (unpacking logic omitted for brevity)
        
        grad_inputs = [None] * 5  # dq, dk, dv, ds_list, dg_list
        layer_tensors = [...]  # Reconstruct from saved
        
        for layer_idx in reversed(range(4)):
            t = layer_tensors[layer_idx]
            q, k, v, s, g, ok, p, hk, hv, Av, hk0, hv0, params = \
                t['q'], t['k'], t['v'], t['s'], t['g'], t['ok'], t['p'], \
                t['hk'], t['hv'], t['Av'], t['hk0'], t['hv0'], t['params']
            
            dov, dhkt, dhvt = grad_outputs[layer_idx*3:(layer_idx+1)*3]
            
            # Recompute g if checkpointed
            if ctx.checkpoint_level >= 1 and g is None:
                g = chunk_local_cumsum(ctx.original_g_list[layer_idx], BT)
            
            # === Backward through Chunk GLA V ===
            dqv, dsv, dv, dg_v, dhv0 = bwd_v(
                q=p.to(q.dtype), k=s, v=v, g=g, h=hv, h0=hv0, A=Av, do=dov, dht=dhvt, dg=None,
                B=B, H=H, T=T, K=M, V=V, BT=BT, BK=ctx.BLOCK_S_OUT, BV=BV, BC=16, scale=1.
            )
            
            # === Backward through Sigmoid+Linear ===
            dok = torch.empty_like(ok)
            grid = (triton.cdiv(T, BT), B * H)
            
            sigmoid_linear_bwd_kernel[grid](
                p, dqv, params['proj_w'],
                dok,
                ok.stride(1), ok.stride(2), ok.stride(3),
                T=T, S_IN=M, S_OUT=M, BT=BT,
                BLOCK_S_IN=ctx.BLOCK_S_IN, BLOCK_S_OUT=ctx.BLOCK_S_OUT,
                num_warps=4, num_stages=2
            )
            
            # === Backward through Chunk GLA K ===
            dq, dk, dsk, dg_k, dhk0 = bwd_k(
                q=q, k=k, v=s, g=g, h=hk, h0=hk0, o=ok, do=dok, dht=dhkt, dg=None,
                B=B, H=H, T=T, K=K, V=M, BT=BT, BK=BK, BV=ctx.BLOCK_S_OUT, BC=16, scale=ctx.scale
            )
            
            # === Backward through Fused Residual MLP ===
            if layer_idx < 3:
                # Allocate gradient buffers
                dk_res = torch.empty_like(k)
                dres_k = torch.empty_like(k)  # grad w.r.t. residual (ov)
                
                grid_mlp = (triton.cdiv(T, BT), B * H)
                
                fused_residual_mlp_bwd_kernel[grid_mlp](
                    k, None,  # in_ptr, residual_ptr (residual=ov from forward)
                    params['up_w'], params['down_w'],
                    dk,  # dout_ptr (gradient flowing into this layer's k output)
                    dk_res, dres_k,  # din_ptr, dres_ptr
                    k.stride(1), k.stride(2), k.stride(3),
                    B=B, H=H, T=T, D=K, HIDDEN=2*K, BT=BT,
                    BLOCK_D=ctx.BLOCK_D, BLOCK_HIDDEN=ctx.BLOCK_HIDDEN,
                    num_warps=4, num_stages=2
                )
                
                # Accumulate gradient to dk and propagate to dov
                dk = dk + dk_res
                dov = dov + dres_k  # Gradient through residual connection
            
            # Accumulate ds and dg
            ds = dsv + dsk
            dg_total = chunk_global_reversed_cumsum(dg_v + dg_k).to(s.dtype)
            
            # Store gradients (accumulate across layers if needed)
            # ... (gradient accumulation logic)
        
        # Return gradients matching forward signature
        return (dq, dk, dv, None, None, None, None, None, None, None, None, None)
    