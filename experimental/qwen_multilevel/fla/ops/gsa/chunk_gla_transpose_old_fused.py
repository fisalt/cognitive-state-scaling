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
# from sigmoid_linear import sigmoid_linear_fwd_kernel,sigmoid_linear_bwd_kernel,sigmoid_linear_fwd,sigmoid_linear_bwd
# from mlpgelu import fused_residual_mlp_bwd_kernel,fused_residual_mlp_fwd_kernel,fused_residual_mlp_fwd,fused_residual_mlp_bwd
# from ckgated_logsigmoid import center_att_fwd,center_att_bwd
# from qok_cumprod import linear_gelu_fwd,linear_gelu_bwd,gelu_linear_fwd,gelu_linear_bwd

from fla.ops.gsa.sigmoid_linear import sigmoid_linear_fwd_kernel,sigmoid_linear_bwd_kernel,sigmoid_linear_fwd,sigmoid_linear_bwd
from fla.ops.gsa.mlpgelu import fused_residual_mlp_bwd_kernel,fused_residual_mlp_fwd_kernel,fused_residual_mlp_fwd,fused_residual_mlp_bwd
from fla.ops.gsa.ckgated_logsigmoid import center_att_fwd,center_att_bwd
from fla.ops.gsa.qok_cumprod import linear_gelu_fwd,linear_gelu_bwd,gelu_linear_fwd,gelu_linear_bwd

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

# from fla.ops.gla.chunk import chunk_gla_bwd, chunk_gla_fwd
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
class ChunkRSAFunction2(torch.autograd.Function):
    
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


import torch
from typing import Optional, Tuple, List, Dict

def chunk_rsa_z_4layer(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    # Center 列表 (4层)
    centers: List[torch.Tensor],
    # 投影参数 (4层)，每层包含 proj_w, proj_b, up_w, up_b, down_w, down_b 等
    proj_params_list: List[Dict[str, torch.Tensor]],
    # 初始状态 (每层 2 个，共 8 个)
    h0_list: Optional[List[torch.Tensor]] = None,
    scale: Optional[float] = None,
    decay_scale: float = 1.0,
    output_final_state: bool = False,
    checkpoint_level: int = 2
) -> Tuple[torch.Tensor, ...]:
    r"""
    封装 ChunkRSAFunctionz 的高层接口，处理 4 层堆叠的 RSA 逻辑。
    
    Args:
        q (torch.Tensor): 查询张量 (B, HQ, T, K)
        k (torch.Tensor): 键张量 (B, H, T, K)
        v (torch.Tensor): 值张量 (B, H, T, V)
        centers (List[torch.Tensor]): 包含 4 个 center 张量的列表
        proj_params_list (List[Dict]): 包含 4 层投影参数字典的列表
        h0_list (List[torch.Tensor], optional): 初始状态 [hk0, hv0, hk1, hv1, ...]
        scale (float, optional): 缩放因子，默认为 1/sqrt(K)
        decay_scale (float): 衰减缩放系数
        output_final_state (bool): 是否输出最终状态
        checkpoint_level (int): 检查点等级 (0, 1, 2)
    """
    
    # 1. 参数校验与预处理
    assert len(centers) == 4, "Must provide 4 center tensors for 4 layers."
    assert len(proj_params_list) == 4, "Must provide 4 sets of projection parameters."
    
    if scale is None:
        scale = q.shape[-1] ** -0.5
        
    # 2. 初始状态处理
    # 如果未提供 h0，初始化为 None 列表以匹配 forward 的解包逻辑
    if h0_list is None:
        # 每层 2 个 (hk, hv)，共 4 层
        h0_list = [None] * 8
    else:
        assert len(h0_list) == 8, "h0_list must contain 8 tensors (2 per layer)."

    # 3. 调用 Autograd Function
    # 注意：ChunkRSAFunctionz.apply 的输入顺序需与 forward 定义一致
    results = ChunkRSAFunctionz.apply(
        q, 
        k, 
        v, 
        centers, 
        proj_params_list, 
        scale, 
        decay_scale, 
        h0_list, 
        output_final_state, 
        checkpoint_level
    )

    # 4. 返回结果
    # 结果包含 (ov0, hkt0, hvt0, ov1, hkt1, hvt1, ...) 共 12 个张量
    return results


import torch
import torch.utils._pytree as pytree
import triton
import triton.language as tl

# 假设这些算子已经定义
# from your_kernels import * 
from typing import List, Tuple, Optional
import torch
import torch.nn as nn

def flatten_proj_params(proj_params: List[dict]) -> Tuple[List[torch.Tensor], dict]:
    """
    将 proj_params (List[dict]) 展平为 Tensor 列表，并保存结构信息
    """
    flat_tensors = []
    tensor_info = []  # 记录每个 tensor 的 (layer_idx, key)
    
    for layer_idx, params in enumerate(proj_params):
        # 固定顺序展平
        fixed_keys = [
            'proj_w', 'proj_b',
            'up_w', 'up_b', 'down_w', 'down_b',
            'vup_w', 'vup_b', 'vdown_w', 'vdown_b',
        ]
        for key in fixed_keys:
            flat_tensors.append(params[key])
            tensor_info.append((layer_idx, key))
        
        # qokr 参数 (按 j 顺序)
        j = 0
        while f'qokr_w_{j}' in params:
            flat_tensors.append(params[f'qokr_w_{j}'])
            flat_tensors.append(params[f'qokr_b_{j}'])
            tensor_info.append((layer_idx, f'qokr_w_{j}'))
            tensor_info.append((layer_idx, f'qokr_b_{j}'))
            j += 1
    
    return flat_tensors, {'tensor_info': tensor_info, 'num_layers': len(proj_params)}

def unflatten_proj_params(flat_tensors: List[torch.Tensor], tensor_info: dict) -> List[dict]:
    """
    将展平的 Tensor 列表重建为 proj_params (List[dict])
    """
    num_layers = tensor_info['num_layers']
    info = tensor_info['tensor_info']
    
    proj_params = [{} for _ in range(num_layers)]
    for tensor, (layer_idx, key) in zip(flat_tensors, info):
        proj_params[layer_idx][key] = tensor
    
    return proj_params

def flatten_center_list(center_list: List[torch.Tensor]) -> List[torch.Tensor]:
    """Center list 本身就是 List[Tensor]，直接返回"""
    return center_list

import torch.utils._pytree as pytree

class ChunkRSAFunctionz3(torch.autograd.Function):
    
    @staticmethod
    @contiguous
    def forward(ctx,
                # === Activations (3) ===
                q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                # === Centers (4) ===
                center0, center1, center2, center3,
                # === Layer 0 Params (10 base + 8 qokr) ===
                l0_proj_w, l0_proj_b,
                l0_up_w, l0_up_b, l0_down_w, l0_down_b,
                l0_vup_w, l0_vup_b, l0_vdown_w, l0_vdown_b,
                l0_qokr_w_0, l0_qokr_b_0,
                l0_qokr_w_1, l0_qokr_b_1,
                l0_qokr_w_2, l0_qokr_b_2,
                l0_qokr_w_3, l0_qokr_b_3,
                # === Layer 1 Params ===
                l1_proj_w, l1_proj_b,
                l1_up_w, l1_up_b, l1_down_w, l1_down_b,
                l1_vup_w, l1_vup_b, l1_vdown_w, l1_vdown_b,
                l1_qokr_w_0, l1_qokr_b_0,
                l1_qokr_w_1, l1_qokr_b_1,
                l1_qokr_w_2, l1_qokr_b_2,
                l1_qokr_w_3, l1_qokr_b_3,
                # === Layer 2 Params ===
                l2_proj_w, l2_proj_b,
                l2_up_w, l2_up_b, l2_down_w, l2_down_b,
                l2_vup_w, l2_vup_b, l2_vdown_w, l2_vdown_b,
                l2_qokr_w_0, l2_qokr_b_0,
                l2_qokr_w_1, l2_qokr_b_1,
                l2_qokr_w_2, l2_qokr_b_2,
                l2_qokr_w_3, l2_qokr_b_3,
                # === Layer 3 Params ===
                l3_proj_w, l3_proj_b,
                l3_up_w, l3_up_b, l3_down_w, l3_down_b,
                l3_vup_w, l3_vup_b, l3_vdown_w, l3_vdown_b,
                l3_qokr_w_0, l3_qokr_b_0,
                l3_qokr_w_1, l3_qokr_b_1,
                l3_qokr_w_2, l3_qokr_b_2,
                l3_qokr_w_3, l3_qokr_b_3,
                # === Constants (2) ===
                scale: float, decay_scale: float,
                # === Initial States (8) ===
                hk0, hv0, hk1, hv1, hk2, hv2, hk3, hv3,
                # === Flags (2) ===
                output_final_state: bool, checkpoint_level: int):
        
        # 重组为方便使用的结构
        center_list = [center0, center1, center2, center3]
        
        proj_params = []
        for layer_idx in range(4):
            prefix = f'l{layer_idx}_'
            params = {
                'proj_w': locals()[f'{prefix}proj_w'],
                'proj_b': locals()[f'{prefix}proj_b'],
                'up_w': locals()[f'{prefix}up_w'],
                'up_b': locals()[f'{prefix}up_b'],
                'down_w': locals()[f'{prefix}down_w'],
                'down_b': locals()[f'{prefix}down_b'],
                'vup_w': locals()[f'{prefix}vup_w'],
                'vup_b': locals()[f'{prefix}vup_b'],
                'vdown_w': locals()[f'{prefix}vdown_w'],
                'vdown_b': locals()[f'{prefix}vdown_b'],
            }
            for j in range(4):
                params[f'qokr_w_{j}'] = locals()[f'{prefix}qokr_w_{j}']
                params[f'qokr_b_{j}'] = locals()[f'{prefix}qokr_b_{j}']
            proj_params.append(params)
        
        h0_list = [hk0, hv0, hk1, hv1, hk2, hv2, hk3, hv3]
        
        # === 原有前向逻辑 (保持不变) ===
        B, H, T, K = k.shape
        V = v.shape[-1]
        M = center_list[0].shape[-2]
        
        BT, BC = 64, 16
        BK = min(64, triton.next_power_of_2(K))
        BV = min(64, triton.next_power_of_2(V))
        BM = min(64, triton.next_power_of_2(M))
        BLOCK_S_OUT = min(64, triton.next_power_of_2(M))
        
        outputs = []
        saved_tensors_list = []
        k_curr, v_curr = k, v
        qok = []
        
        for layer_idx in range(4):
            hk0_l, hv0_l = h0_list[layer_idx*2], h0_list[layer_idx*2+1]
            params = proj_params[layer_idx]
            center = center_list[layer_idx]
            
            s_curr, g_curr = center_att_fwd(
                k_curr, center, decay_scale,
                B, H, T, K, BK=BK, BN=BK, BD=BK
            )
            
            g_org, g_proc = g_curr, chunk_local_cumsum(g_curr, BT)
            
            ok, hk, hkt, Ak = fwd_k(
                q=q, k=k_curr, v=s_curr, g=g_proc,
                B=B, H=H, T=T, K=K, V=M, BT=BT, BK=BK, BV=BM, BC=BC,
                h0=hk0_l, output_final_state=output_final_state, scale=scale
            )
            
            p = sigmoid_linear_fwd(
                ok, params['proj_w'], params['proj_b'],
                B, H, T, BT, BLOCK_S_OUT,
            )
            
            # pg = gelu_linear_fwd(p, params[f'qokr_w_{layer_idx}'], params[f'qokr_b_{layer_idx}'])
            pg = gelu_linear_fwd(p, params[f'qokr_w_{layer_idx}'], params[f'qokr_b_{layer_idx}'])
            for i in range(0, layer_idx):
                qokr_w = params[f'qokr_w_{i}']
                qokr_b = params[f'qokr_b_{i}']
                pg *= linear_gelu_fwd(qok[i], qokr_w, qokr_b)
            qv = pg
            qok.append(qv)
            
            ov, hv, hvt, Av = fwd_v(
                q=qv, k=s_curr, v=v_curr, g=g_proc,
                B=B, H=H, T=T, K=M, V=V, BT=BT, BK=BM, BV=BV, BC=BC,
                h0=hv0_l, output_final_state=output_final_state, scale=1.
            )
            
            if layer_idx < 3:
                k_curr = fused_residual_mlp_fwd(
                    k_curr, ov, 
                    params['up_w'], params['up_b'],
                    params['down_w'], params['down_b'],
                    B, H, T, K, BT, BK,
                )
                v_curr = fused_residual_mlp_fwd(
                    v_curr, ov, 
                    params['vup_w'], params['vup_b'],
                    params['vdown_w'], params['vdown_b'],
                    B, H, T, V, BT, BV,
                )
            
            outputs.extend([ov, hkt, hvt])
            
            saved_tensors_list.append({
                'q': q, 'k': k_curr, 'v': v_curr, 's': s_curr, 'g': g_proc,
                'ok': ok, 'p': p, 'ov': ov, 'hk': hk, 'hv': hv, 'Av': Av,
                'hk0': hk0_l, 'hv0': hv0_l, 'params': params, 'center': center,
            })
        
        # === 保存中间变量和 qok 列表 ===
        flat_saved, saved_spec = pytree.tree_flatten(saved_tensors_list)
        flat_qok, qok_spec = pytree.tree_flatten(qok)
        
        ctx.save_for_backward(*flat_saved, *flat_qok)
        ctx.saved_spec = saved_spec
        ctx.qok_spec = qok_spec
        ctx.saved_count = len(flat_saved)
        
        # 元数据
        ctx.checkpoint_level = checkpoint_level
        ctx.scale = scale
        ctx.decay_scale = decay_scale
        ctx.BT, ctx.BV, ctx.BK = BT, BV, BK
        ctx.B, ctx.H, ctx.T, ctx.K, ctx.V, ctx.M = B, H, T, K, V, M
        ctx.BLOCK_S_OUT = BLOCK_S_OUT
        ctx.layer_count = 4
        
        return tuple(outputs)

    @staticmethod
    @contiguous
    def backward(ctx, *grad_outputs):
        B, H, T, K, V, M = ctx.B, ctx.H, ctx.T, ctx.K, ctx.V, ctx.M
        BT, BK, BV = ctx.BT, ctx.BK, ctx.BV
        
        # 恢复保存的张量
        all_saved = list(ctx.saved_tensors)
        flat_saved = all_saved[:ctx.saved_count]
        flat_qok = all_saved[ctx.saved_count:]
        
        saved_tensors_list = pytree.tree_unflatten(flat_saved, ctx.saved_spec)
        qok_list = pytree.tree_unflatten(flat_qok, ctx.qok_spec)
        
        # 重算 qok 中间状态 (A_list, B_vals_list)
        A_list = []
        B_vals_list = []
        for layer_idx in range(4):
            t = saved_tensors_list[layer_idx]
            p, params = t['p'], t['params']
            
            # A = gelu_linear_fwd(p, params[f'qokr_w_{layer_idx}'], params[f'qokr_b_{layer_idx}'])
            A = gelu_linear_fwd(p, params[f'qokr_w_{layer_idx}'], params[f'qokr_b_{layer_idx}'])
            A_list.append(A)
            
            B_vals = []
            pg = A.clone()
            for i in range(layer_idx):
                B_val = linear_gelu_fwd(qok_list[i], params[f'qokr_w_{i}'], params[f'qokr_b_{i}'])
                B_vals.append(B_val)
                pg = pg * B_val
            B_vals_list.append(B_vals)
        
        # 初始化梯度
        dq_total = torch.zeros((B, H, T, K), device=grad_outputs[0].device, dtype=torch.float32)
        dk_running = torch.zeros((B, H, T, K), device=grad_outputs[0].device, dtype=torch.float32)
        dv_running = torch.zeros((B, H, T, V), device=grad_outputs[0].device, dtype=torch.float32)
        dqok_running = [torch.zeros_like(qok_list[i]) for i in range(4)]
        
        grad_h0_list = [None] * 8
        
        # 参数梯度收集 (按 forward 签名顺序)
        grad_centers = [None, None, None, None]
        grad_params = {}
        
        for layer_idx in reversed(range(4)):
            t = saved_tensors_list[layer_idx]
            q, k, v, s, g, ok, p, ov, hk, hv, Av, hk0, hv0, params, center = \
                t['q'], t['k'], t['v'], t['s'], t['g'], t['ok'], t['p'], t['ov'], \
                t['hk'], t['hv'], t['Av'], t['hk0'], t['hv0'], t['params'], t['center']
            
            dov = grad_outputs[layer_idx*3]
            dhkt = grad_outputs[layer_idx*3 + 1]
            dhvt = grad_outputs[layer_idx*3 + 2]
            
            dov = dov + dqok_running[layer_idx]
            
            d_params_mlp = {}
            if layer_idx < 3:
                dv_running, dov_from_v_mlp, d_vup_w, d_vup_b, d_vdown_w, d_vdown_b = fused_residual_mlp_bwd(
                    dv_running, v, ov, params['vup_w'], params['vup_b'], params['vdown_w'], params['vdown_b'],
                    B, H, T, V, BT, BV
                )
                dk_running, dov_from_k_mlp, d_kup_w, d_kup_b, d_kdown_w, d_kdown_b = fused_residual_mlp_bwd(
                    dk_running, k, ov, params['up_w'], params['up_b'], params['down_w'], params['down_b'],
                    B, H, T, K, BT, BK
                )
                dov = dov + dov_from_v_mlp + dov_from_k_mlp
                d_params_mlp = {
                    'vup_w': d_vup_w, 'vup_b': d_vup_b, 'vdown_w': d_vdown_w, 'vdown_b': d_vdown_b,
                    'up_w': d_kup_w, 'up_b': d_kup_b, 'down_w': d_kdown_w, 'down_b': d_kdown_b
                }
            
            dqv_from_v, dsv, dv_from_v, dg_v, dhv0 = bwd_v(
                q=qok_list[layer_idx].to(q.dtype), k=s, v=v, g=g, h=hv, h0=hv0, A=Av,
                do=dov, dht=dhvt, dg=None,
                B=B, H=H, T=T, K=M, V=V, BT=BT, BK=ctx.BLOCK_S_OUT, BV=BV, BC=16, scale=1.
            )
            dv_running += dv_from_v
            
            dqv_total = dqv_from_v + dqok_running[layer_idx]
            
            # Cross-Layer Gating Backward
            A = A_list[layer_idx]
            B_vals = B_vals_list[layer_idx]
            d_params_qokr = {}
            
            dA = dqv_total.clone()
            for i in range(layer_idx):
                dA = dA * B_vals[i]
            
            for i in range(layer_idx):
                dB_i = dqv_total * A
                for j in range(layer_idx):
                    if i != j:
                        dB_i = dB_i * B_vals[j]
                
                dqok_i, dw_i, db_i = linear_gelu_bwd(
                    qok_list[i], dB_i, params[f'qokr_w_{i}'], params[f'qokr_b_{i}'],
                    B, H, T, BT=BT, BN=ctx.BLOCK_S_OUT
                )
                dqok_running[i] += dqok_i
                d_params_qokr[f'qokr_w_{i}'] = dw_i
                d_params_qokr[f'qokr_b_{i}'] = db_i
            
            dp, dw_L, db_L = gelu_linear_bwd(
                p, dA, params[f'qokr_w_{layer_idx}'], params[f'qokr_b_{layer_idx}'],
                B, H, T, BT=BT, BN=ctx.BLOCK_S_OUT
            )
            d_params_qokr[f'qokr_w_{layer_idx}'] = dw_L
            d_params_qokr[f'qokr_b_{layer_idx}'] = db_L
            
            dok, d_pw, d_pb = sigmoid_linear_bwd(
                ok, dp, params['proj_w'], params['proj_b'],
                B, H, T, BT=BT, BN=ctx.BLOCK_S_OUT,
            )
            
            dq, dk, dsk, dg_k, dhk0 = bwd_k(
                q=q, k=k, v=s, g=g, h=hk, h0=hk0, o=ok,
                do=dok, dht=dhkt, dg=None,
                B=B, H=H, T=T, K=K, V=M, BT=BT, BK=BK, BV=ctx.BLOCK_S_OUT, BC=16, scale=ctx.scale
            )
            dq_total += dq
            dk_running += dk
            
            dg_total = chunk_global_reversed_cumsum(dg_v + dg_k).to(s.dtype)
            ds_total = dsv + dsk
            
            dk_from_center, d_center, _ = center_att_bwd(
                ds_total, dg_total, k, center, ctx.decay_scale,
                B, H, T, K, BK=BK, BN=ctx.BLOCK_S_OUT, BD=BK
            )
            dk_running += dk_from_center
            
            grad_centers[layer_idx] = d_center
            grad_h0_list[layer_idx*2] = dhk0
            grad_h0_list[layer_idx*2+1] = dhv0
            
            layer_grad_dict = {
                'proj_w': d_pw, 'proj_b': d_pb,
                **d_params_mlp,
                **d_params_qokr
            }
            
            # 存储到 grad_params (按层索引)
            for key, grad in layer_grad_dict.items():
                grad_params[f'l{layer_idx}_{key}'] = grad
        
        # === 构建返回元组 (必须与 forward 签名严格一致) ===
        return (
            # Activations (3)
            dq_total, dk_running, dv_running,
            # Centers (4)
            grad_centers[0], grad_centers[1], grad_centers[2], grad_centers[3],
            # Layer 0 Params (18)
            grad_params.get('l0_proj_w', None), grad_params.get('l0_proj_b', None),
            grad_params.get('l0_up_w', None), grad_params.get('l0_up_b', None),
            grad_params.get('l0_down_w', None), grad_params.get('l0_down_b', None),
            grad_params.get('l0_vup_w', None), grad_params.get('l0_vup_b', None),
            grad_params.get('l0_vdown_w', None), grad_params.get('l0_vdown_b', None),
            grad_params.get('l0_qokr_w_0', None), grad_params.get('l0_qokr_b_0', None),
            grad_params.get('l0_qokr_w_1', None), grad_params.get('l0_qokr_b_1', None),
            grad_params.get('l0_qokr_w_2', None), grad_params.get('l0_qokr_b_2', None),
            grad_params.get('l0_qokr_w_3', None), grad_params.get('l0_qokr_b_3', None),
            # Layer 1 Params (18)
            grad_params.get('l1_proj_w', None), grad_params.get('l1_proj_b', None),
            grad_params.get('l1_up_w', None), grad_params.get('l1_up_b', None),
            grad_params.get('l1_down_w', None), grad_params.get('l1_down_b', None),
            grad_params.get('l1_vup_w', None), grad_params.get('l1_vup_b', None),
            grad_params.get('l1_vdown_w', None), grad_params.get('l1_vdown_b', None),
            grad_params.get('l1_qokr_w_0', None), grad_params.get('l1_qokr_b_0', None),
            grad_params.get('l1_qokr_w_1', None), grad_params.get('l1_qokr_b_1', None),
            grad_params.get('l1_qokr_w_2', None), grad_params.get('l1_qokr_b_2', None),
            grad_params.get('l1_qokr_w_3', None), grad_params.get('l1_qokr_b_3', None),
            # Layer 2 Params (18)
            grad_params.get('l2_proj_w', None), grad_params.get('l2_proj_b', None),
            grad_params.get('l2_up_w', None), grad_params.get('l2_up_b', None),
            grad_params.get('l2_down_w', None), grad_params.get('l2_down_b', None),
            grad_params.get('l2_vup_w', None), grad_params.get('l2_vup_b', None),
            grad_params.get('l2_vdown_w', None), grad_params.get('l2_vdown_b', None),
            grad_params.get('l2_qokr_w_0', None), grad_params.get('l2_qokr_b_0', None),
            grad_params.get('l2_qokr_w_1', None), grad_params.get('l2_qokr_b_1', None),
            grad_params.get('l2_qokr_w_2', None), grad_params.get('l2_qokr_b_2', None),
            grad_params.get('l2_qokr_w_3', None), grad_params.get('l2_qokr_b_3', None),
            # Layer 3 Params (18)
            grad_params.get('l3_proj_w', None), grad_params.get('l3_proj_b', None),
            grad_params.get('l3_up_w', None), grad_params.get('l3_up_b', None),
            grad_params.get('l3_down_w', None), grad_params.get('l3_down_b', None),
            grad_params.get('l3_vup_w', None), grad_params.get('l3_vup_b', None),
            grad_params.get('l3_vdown_w', None), grad_params.get('l3_vdown_b', None),
            grad_params.get('l3_qokr_w_0', None), grad_params.get('l3_qokr_b_0', None),
            grad_params.get('l3_qokr_w_1', None), grad_params.get('l3_qokr_b_1', None),
            grad_params.get('l3_qokr_w_2', None), grad_params.get('l3_qokr_b_2', None),
            grad_params.get('l3_qokr_w_3', None), grad_params.get('l3_qokr_b_3', None),
            # Constants (2)
            None, None,
            # Initial States (8)
            grad_h0_list[0], grad_h0_list[1],
            grad_h0_list[2], grad_h0_list[3],
            grad_h0_list[4], grad_h0_list[5],
            grad_h0_list[6], grad_h0_list[7],
            # Flags (2)
            None, None,
        )

class ChunkRSAFunctionzs(torch.autograd.Function):
    
    @staticmethod
    @contiguous
    def forward(ctx,
                # === Activations (3) ===
                q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                # === Centers (4) ===
                center0, center1, center2, center3,
                # === Layer 0 Params (18) ===
                l0_proj_w, l0_proj_b,
                l0_up_w, l0_up_b, l0_down_w, l0_down_b,
                l0_vup_w, l0_vup_b, l0_vdown_w, l0_vdown_b,
                l0_qokr_w_0, l0_qokr_b_0,
                l0_qokr_w_1, l0_qokr_b_1,
                l0_qokr_w_2, l0_qokr_b_2,
                l0_qokr_w_3, l0_qokr_b_3,
                # === Layer 1 Params (18) ===
                l1_proj_w, l1_proj_b,
                l1_up_w, l1_up_b, l1_down_w, l1_down_b,
                l1_vup_w, l1_vup_b, l1_vdown_w, l1_vdown_b,
                l1_qokr_w_0, l1_qokr_b_0,
                l1_qokr_w_1, l1_qokr_b_1,
                l1_qokr_w_2, l1_qokr_b_2,
                l1_qokr_w_3, l1_qokr_b_3,
                # === Layer 2 Params (18) ===
                l2_proj_w, l2_proj_b,
                l2_up_w, l2_up_b, l2_down_w, l2_down_b,
                l2_vup_w, l2_vup_b, l2_vdown_w, l2_vdown_b,
                l2_qokr_w_0, l2_qokr_b_0,
                l2_qokr_w_1, l2_qokr_b_1,
                l2_qokr_w_2, l2_qokr_b_2,
                l2_qokr_w_3, l2_qokr_b_3,
                # === Layer 3 Params (18) ===
                l3_proj_w, l3_proj_b,
                l3_up_w, l3_up_b, l3_down_w, l3_down_b,
                l3_vup_w, l3_vup_b, l3_vdown_w, l3_vdown_b,
                l3_qokr_w_0, l3_qokr_b_0,
                l3_qokr_w_1, l3_qokr_b_1,
                l3_qokr_w_2, l3_qokr_b_2,
                l3_qokr_w_3, l3_qokr_b_3,
                # === Constants (2) ===
                scale: float, decay_scale: float,
                # === Initial States (8) ===
                hk0, hv0, hk1, hv1, hk2, hv2, hk3, hv3,
                # === Flags (2) ===
                output_final_state: bool, checkpoint_level: int):
        
        # 重组为结构
        center_list = [center0, center1, center2, center3]
        
        proj_params = []
        for layer_idx in range(4):
            prefix = f'l{layer_idx}_'
            params = {
                'proj_w': locals()[f'{prefix}proj_w'],
                'proj_b': locals()[f'{prefix}proj_b'],
                'up_w': locals()[f'{prefix}up_w'],
                'up_b': locals()[f'{prefix}up_b'],
                'down_w': locals()[f'{prefix}down_w'],
                'down_b': locals()[f'{prefix}down_b'],
                'vup_w': locals()[f'{prefix}vup_w'],
                'vup_b': locals()[f'{prefix}vup_b'],
                'vdown_w': locals()[f'{prefix}vdown_w'],
                'vdown_b': locals()[f'{prefix}vdown_b'],
            }
            for j in range(4):
                params[f'qokr_w_{j}'] = locals()[f'{prefix}qokr_w_{j}']
                params[f'qokr_b_{j}'] = locals()[f'{prefix}qokr_b_{j}']
            proj_params.append(params)
        
        h0_list = [hk0, hv0, hk1, hv1, hk2, hv2, hk3, hv3]
        
        # === 前向计算 ===
        B, H, T, K = k.shape
        V = v.shape[-1]
        M = center_list[0].shape[-2]
        
        BT, BC = 64, 32
        BK = min(64, triton.next_power_of_2(K))
        BV = min(64, triton.next_power_of_2(V))
        BM = min(64, triton.next_power_of_2(M))
        BLOCK_S_OUT = min(64, triton.next_power_of_2(M))
        
        outputs = []
        saved_tensors_list = []
        k_curr, v_curr = k, v
        qok = []
        
        for layer_idx in range(4):
            hk0_l, hv0_l = h0_list[layer_idx*2], h0_list[layer_idx*2+1]
            params = proj_params[layer_idx]
            center = center_list[layer_idx]
            
            s_curr, g_curr = center_att_fwd(
                k_curr, center, decay_scale,
                B, H, T, K, BK=BK, BN=BK, BD=BK
            )
            
            g_org, g_proc = g_curr, chunk_local_cumsum(g_curr, BT)
            
            ok, hk, hkt, Ak = fwd_k(
                q=q, k=k_curr, v=s_curr, g=g_proc,
                B=B, H=H, T=T, K=K, V=M, BT=BT, BK=BK, BV=BM, BC=BC,
                h0=hk0_l, output_final_state=output_final_state, scale=scale
            )
            
            p = sigmoid_linear_fwd(
                ok, params['proj_w'], params['proj_b'],
                B, H, T, BT, BLOCK_S_OUT,
            )
            
            pg = gelu_linear_fwd(p, params[f'qokr_w_{layer_idx}'], params[f'qokr_b_{layer_idx}'])
            for i in range(0, layer_idx):
                qokr_w = params[f'qokr_w_{i}']
                qokr_b = params[f'qokr_b_{i}']
                pg *= linear_gelu_fwd(qok[i], qokr_w, qokr_b)
            qv = pg
            qok.append(qv)
            
            ov, hv, hvt, Av = fwd_v(
                q=qv, k=s_curr, v=v_curr, g=g_proc,
                B=B, H=H, T=T, K=M, V=V, BT=BT, BK=BM, BV=BV, BC=BC,
                h0=hv0_l, output_final_state=output_final_state, scale=1.
            )
            
            # === 关键修复：保存 MLP 输入，而不是输出 ===
            k_input = k_curr
            v_input = v_curr
            
            if layer_idx < 3:
                k_curr = fused_residual_mlp_fwd(
                    k_curr, ov, 
                    params['up_w'], params['up_b'],
                    params['down_w'], params['down_b'],
                    B, H, T, K, BT, BK,
                )
                v_curr = fused_residual_mlp_fwd(
                    v_curr, ov, 
                    params['vup_w'], params['vup_b'],
                    params['vdown_w'], params['vdown_b'],
                    B, H, T, V, BT, BV,
                )
            
            outputs.extend([ov, hkt, hvt])
            
            # 保存 MLP 输入 k_input, v_input
            saved_tensors_list.append({
                'q': q, 'k': k_input, 'v': v_input, 's': s_curr, 'g_org': g_org, 'g_proc': g_proc,
                'ok': ok, 'p': p, 'ov': ov, 'hk': hk, 'hv': hv, 'Av': Av,
                'hk0': hk0_l, 'hv0': hv0_l, 'params': params, 'center': center,
            })
        
        # === 保存中间变量和 qok 列表 ===
        flat_saved, saved_spec = pytree.tree_flatten(saved_tensors_list)
        flat_qok, qok_spec = pytree.tree_flatten(qok)
        
        ctx.save_for_backward(*flat_saved, *flat_qok)
        ctx.saved_spec = saved_spec
        ctx.qok_spec = qok_spec
        ctx.saved_count = len(flat_saved)
        
        # 元数据
        ctx.checkpoint_level = checkpoint_level
        ctx.scale = scale
        ctx.decay_scale = decay_scale
        ctx.BT, ctx.BV, ctx.BK = BT, BV, BK
        ctx.B, ctx.H, ctx.T, ctx.K, ctx.V, ctx.M = B, H, T, K, V, M
        ctx.BLOCK_S_OUT = BLOCK_S_OUT
        ctx.layer_count = 4
        
        return tuple(outputs)

    @staticmethod
    @contiguous
    def backward(ctx, *grad_outputs):
        B, H, T, K, V, M = ctx.B, ctx.H, ctx.T, ctx.K, ctx.V, ctx.M
        BT, BK, BV = ctx.BT, ctx.BK, ctx.BV
        
        # 恢复保存的张量
        all_saved = list(ctx.saved_tensors)
        flat_saved = all_saved[:ctx.saved_count]
        flat_qok = all_saved[ctx.saved_count:]
        
        saved_tensors_list = pytree.tree_unflatten(flat_saved, ctx.saved_spec)
        qok_list = pytree.tree_unflatten(flat_qok, ctx.qok_spec)
        
        # 重算 qok 中间状态 (A_list, B_vals_list)
        A_list = []
        B_vals_list = []
        for layer_idx in range(4):
            t = saved_tensors_list[layer_idx]
            p, params = t['p'], t['params']
            
            A = gelu_linear_fwd(p, params[f'qokr_w_{layer_idx}'], params[f'qokr_b_{layer_idx}'])
            A_list.append(A)
            
            B_vals = []
            pg = A.clone()
            for i in range(layer_idx):
                B_val = linear_gelu_fwd(qok_list[i], params[f'qokr_w_{i}'], params[f'qokr_b_{i}'])
                B_vals.append(B_val)
                pg = pg * B_val
            B_vals_list.append(B_vals)
        
        # 初始化梯度
        dq_total = torch.zeros((B, H, T, K), device=grad_outputs[0].device, dtype=torch.float32)
        dk_running = torch.zeros((B, H, T, K), device=grad_outputs[0].device, dtype=torch.float32)
        dv_running = torch.zeros((B, H, T, V), device=grad_outputs[0].device, dtype=torch.float32)
        dqok_running = [torch.zeros_like(qok_list[i]) for i in range(4)]
        
        grad_h0_list = [None] * 8
        grad_centers = [None, None, None, None]
        grad_params = {}
        
        # === 从最后一层向第一层反向 ===
        for layer_idx in reversed(range(4)):
            t = saved_tensors_list[layer_idx]
            q, k, v, s, g_org, g_proc, ok, p, ov, hk, hv, Av, hk0, hv0, params, center = \
                t['q'], t['k'], t['v'], t['s'], t['g_org'], t['g_proc'], t['ok'], t['p'], t['ov'], \
                t['hk'], t['hv'], t['Av'], t['hk0'], t['hv0'], t['params'], t['center']
            
            dov = grad_outputs[layer_idx*3].contiguous()
            dhkt = grad_outputs[layer_idx*3 + 1]
            dhvt = grad_outputs[layer_idx*3 + 2]
            
            # === 关键修复：先加上从后续层传来的 qok 梯度 ===
            dov = dov + dqok_running[layer_idx]
            
            d_params_mlp = {}
            if layer_idx < 3:
                # MLP Backward - k 和 v 现在是 MLP 输入（已修复）
                dv_running, dov_from_v_mlp, d_vup_w, d_vup_b, d_vdown_w, d_vdown_b = fused_residual_mlp_bwd(
                    dv_running, v, ov, params['vup_w'], params['vup_b'], params['vdown_w'], params['vdown_b'],
                    B, H, T, V, BT, BV
                )
                dk_running, dov_from_k_mlp, d_kup_w, d_kup_b, d_kdown_w, d_kdown_b = fused_residual_mlp_bwd(
                    dk_running, k, ov, params['up_w'], params['up_b'], params['down_w'], params['down_b'],
                    B, H, T, K, BT, BK
                )
                dov = dov + dov_from_v_mlp + dov_from_k_mlp
                d_params_mlp = {
                    'vup_w': d_vup_w, 'vup_b': d_vup_b, 'vdown_w': d_vdown_w, 'vdown_b': d_vdown_b,
                    'up_w': d_kup_w, 'up_b': d_kup_b, 'down_w': d_kdown_w, 'down_b': d_kdown_b
                }
            
            # V-path Backward
            dqv_from_v, dsv, dv_from_v, dg_v, dhv0 = bwd_v(
                q=qok_list[layer_idx].to(q.dtype), k=s, v=v, g=g_proc, h=hv, h0=hv0, A=Av,
                do=dov, dht=dhvt, dg=None,
                B=B, H=H, T=T, K=M, V=V, BT=BT, BK=ctx.BLOCK_S_OUT, BV=BV, BC=16, scale=1.
            )
            dv_running += dv_from_v
            
            # === 关键修复：dqv_total 用于计算 qok 交叉梯度 ===
            dqv_total = dqv_from_v  # 不需要再加 dqok_running，因为 dov 已经加了
            
            # Cross-Layer Gating Backward
            A = A_list[layer_idx]
            B_vals = B_vals_list[layer_idx]
            d_params_qokr = {}
            
            # 计算 dA (当前层 gelu_linear 输出的梯度)
            dA = dqv_total.clone()
            for i in range(layer_idx):
                dA = dA * B_vals[i]
            
            # 计算每个之前层的 dB_i，并回传梯度
            for i in range(layer_idx):
                # 乘积法则：dB_i = dqv * A * prod(B_j for j != i)
                dB_i = dqv_total * A
                for j in range(layer_idx):
                    if i != j:
                        dB_i = dB_i * B_vals[j]
                
                # 对第 i 层的 linear_gelu 反向
                dqok_i, dw_i, db_i = linear_gelu_bwd(
                    qok_list[i], dB_i, params[f'qokr_w_{i}'], params[f'qokr_b_{i}'],
                    B, H, T, BT=BT, BN=ctx.BLOCK_S_OUT
                )
                
                # === 关键修复：累积到 dqok_running[i] ===
                dqok_running[i] = dqok_running[i] + dqok_i
                d_params_qokr[f'qokr_w_{i}'] = dw_i
                d_params_qokr[f'qokr_b_{i}'] = db_i
            
            # 当前层 gelu_linear 反向
            dp, dw_L, db_L = gelu_linear_bwd(
                p, dA, params[f'qokr_w_{layer_idx}'], params[f'qokr_b_{layer_idx}'],
                B, H, T, BT=BT, BN=ctx.BLOCK_S_OUT
            )
            d_params_qokr[f'qokr_w_{layer_idx}'] = dw_L
            d_params_qokr[f'qokr_b_{layer_idx}'] = db_L
            
            # Sigmoid + Linear Backward
            dok, d_pw, d_pb = sigmoid_linear_bwd(
                ok, dp, params['proj_w'], params['proj_b'],
                B, H, T, BT=BT, BN=ctx.BLOCK_S_OUT,
            )
            
            # K-path Backward
            dq, dk, dsk, dg_k, dhk0 = bwd_k(
                q=q, k=k, v=s, g=g_proc, h=hk, h0=hk0, o=ok,
                do=dok, dht=dhkt, dg=None,
                B=B, H=H, T=T, K=K, V=M, BT=BT, BK=BK, BV=ctx.BLOCK_S_OUT, BC=16, scale=ctx.scale
            )
            dq_total = dq_total + dq
            dk_running = dk_running + dk
            
            # Gating & Center Attention Backward
            dg_total = chunk_global_reversed_cumsum(dg_v + dg_k).to(s.dtype)
            ds_total = dsv + dsk
            
            # === 修复：匹配 center_att_bwd 实际返回值 ===
            dk_from_center, d_center, _ = center_att_bwd(
                ds_total, dg_total, k, center, ctx.decay_scale,
                B, H, T, K, BK=BK, BN=ctx.BLOCK_S_OUT, BD=BK
            )
            dk_running = dk_running + dk_from_center
            
            grad_centers[layer_idx] = d_center
            grad_h0_list[layer_idx*2] = dhk0
            grad_h0_list[layer_idx*2+1] = dhv0
            
            layer_grad_dict = {
                'proj_w': d_pw, 'proj_b': d_pb,
                **d_params_mlp,
                **d_params_qokr
            }
            
            for key, grad in layer_grad_dict.items():
                grad_params[f'l{layer_idx}_{key}'] = grad
        
        # === 构建返回元组 ===
        return (
            # Activations (3)
            dq_total, dk_running, dv_running,
            # Centers (4)
            grad_centers[0], grad_centers[1], grad_centers[2], grad_centers[3],
            # Layer 0 Params (18)
            grad_params.get('l0_proj_w', None), grad_params.get('l0_proj_b', None),
            grad_params.get('l0_up_w', None), grad_params.get('l0_up_b', None),
            grad_params.get('l0_down_w', None), grad_params.get('l0_down_b', None),
            grad_params.get('l0_vup_w', None), grad_params.get('l0_vup_b', None),
            grad_params.get('l0_vdown_w', None), grad_params.get('l0_vdown_b', None),
            grad_params.get('l0_qokr_w_0', None), grad_params.get('l0_qokr_b_0', None),
            grad_params.get('l0_qokr_w_1', None), grad_params.get('l0_qokr_b_1', None),
            grad_params.get('l0_qokr_w_2', None), grad_params.get('l0_qokr_b_2', None),
            grad_params.get('l0_qokr_w_3', None), grad_params.get('l0_qokr_b_3', None),
            # Layer 1 Params (18)
            grad_params.get('l1_proj_w', None), grad_params.get('l1_proj_b', None),
            grad_params.get('l1_up_w', None), grad_params.get('l1_up_b', None),
            grad_params.get('l1_down_w', None), grad_params.get('l1_down_b', None),
            grad_params.get('l1_vup_w', None), grad_params.get('l1_vup_b', None),
            grad_params.get('l1_vdown_w', None), grad_params.get('l1_vdown_b', None),
            grad_params.get('l1_qokr_w_0', None), grad_params.get('l1_qokr_b_0', None),
            grad_params.get('l1_qokr_w_1', None), grad_params.get('l1_qokr_b_1', None),
            grad_params.get('l1_qokr_w_2', None), grad_params.get('l1_qokr_b_2', None),
            grad_params.get('l1_qokr_w_3', None), grad_params.get('l1_qokr_b_3', None),
            # Layer 2 Params (18)
            grad_params.get('l2_proj_w', None), grad_params.get('l2_proj_b', None),
            grad_params.get('l2_up_w', None), grad_params.get('l2_up_b', None),
            grad_params.get('l2_down_w', None), grad_params.get('l2_down_b', None),
            grad_params.get('l2_vup_w', None), grad_params.get('l2_vup_b', None),
            grad_params.get('l2_vdown_w', None), grad_params.get('l2_vdown_b', None),
            grad_params.get('l2_qokr_w_0', None), grad_params.get('l2_qokr_b_0', None),
            grad_params.get('l2_qokr_w_1', None), grad_params.get('l2_qokr_b_1', None),
            grad_params.get('l2_qokr_w_2', None), grad_params.get('l2_qokr_b_2', None),
            grad_params.get('l2_qokr_w_3', None), grad_params.get('l2_qokr_b_3', None),
            # Layer 3 Params (18)
            grad_params.get('l3_proj_w', None), grad_params.get('l3_proj_b', None),
            grad_params.get('l3_up_w', None), grad_params.get('l3_up_b', None),
            grad_params.get('l3_down_w', None), grad_params.get('l3_down_b', None),
            grad_params.get('l3_vup_w', None), grad_params.get('l3_vup_b', None),
            grad_params.get('l3_vdown_w', None), grad_params.get('l3_vdown_b', None),
            grad_params.get('l3_qokr_w_0', None), grad_params.get('l3_qokr_b_0', None),
            grad_params.get('l3_qokr_w_1', None), grad_params.get('l3_qokr_b_1', None),
            grad_params.get('l3_qokr_w_2', None), grad_params.get('l3_qokr_b_2', None),
            grad_params.get('l3_qokr_w_3', None), grad_params.get('l3_qokr_b_3', None),
            # Constants (2)
            None, None,
            # Initial States (8)
            grad_h0_list[0], grad_h0_list[1],
            grad_h0_list[2], grad_h0_list[3],
            grad_h0_list[4], grad_h0_list[5],
            grad_h0_list[6], grad_h0_list[7],
            # Flags (2)
            None, None,
        )


class ChunkRSAFunctionzx(torch.autograd.Function):
    
    @staticmethod
    @contiguous
    def forward(ctx,
                # === Activations (3) ===
                q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                # === Centers (4) ===
                center0, center1, center2, center3,
                # === Layer 0 Params (18) ===
                l0_proj_w, l0_proj_b,
                l0_up_w, l0_up_b, l0_down_w, l0_down_b,
                l0_vup_w, l0_vup_b, l0_vdown_w, l0_vdown_b,
                l0_qokr_w_0, l0_qokr_b_0,
                l0_qokr_w_1, l0_qokr_b_1,
                l0_qokr_w_2, l0_qokr_b_2,
                l0_qokr_w_3, l0_qokr_b_3,
                # === Layer 1 Params (18) ===
                l1_proj_w, l1_proj_b,
                l1_up_w, l1_up_b, l1_down_w, l1_down_b,
                l1_vup_w, l1_vup_b, l1_vdown_w, l1_vdown_b,
                l1_qokr_w_0, l1_qokr_b_0,
                l1_qokr_w_1, l1_qokr_b_1,
                l1_qokr_w_2, l1_qokr_b_2,
                l1_qokr_w_3, l1_qokr_b_3,
                # === Layer 2 Params (18) ===
                l2_proj_w, l2_proj_b,
                l2_up_w, l2_up_b, l2_down_w, l2_down_b,
                l2_vup_w, l2_vup_b, l2_vdown_w, l2_vdown_b,
                l2_qokr_w_0, l2_qokr_b_0,
                l2_qokr_w_1, l2_qokr_b_1,
                l2_qokr_w_2, l2_qokr_b_2,
                l2_qokr_w_3, l2_qokr_b_3,
                # === Layer 3 Params (18) ===
                l3_proj_w, l3_proj_b,
                l3_up_w, l3_up_b, l3_down_w, l3_down_b,
                l3_vup_w, l3_vup_b, l3_vdown_w, l3_vdown_b,
                l3_qokr_w_0, l3_qokr_b_0,
                l3_qokr_w_1, l3_qokr_b_1,
                l3_qokr_w_2, l3_qokr_b_2,
                l3_qokr_w_3, l3_qokr_b_3,
                # === Constants (2) ===
                scale: float, decay_scale: float,
                # === Initial States (8) ===
                hk0, hv0, hk1, hv1, hk2, hv2, hk3, hv3,
                # === Flags (2) ===
                output_final_state: bool, checkpoint_level: int):
        
        # 重组为结构
        center_list = [center0, center1, center2, center3]
        
        proj_params = []
        for layer_idx in range(4):
            prefix = f'l{layer_idx}_'
            params = {
                'proj_w': locals()[f'{prefix}proj_w'],
                'proj_b': locals()[f'{prefix}proj_b'],
                'up_w': locals()[f'{prefix}up_w'],
                'up_b': locals()[f'{prefix}up_b'],
                'down_w': locals()[f'{prefix}down_w'],
                'down_b': locals()[f'{prefix}down_b'],
                'vup_w': locals()[f'{prefix}vup_w'],
                'vup_b': locals()[f'{prefix}vup_b'],
                'vdown_w': locals()[f'{prefix}vdown_w'],
                'vdown_b': locals()[f'{prefix}vdown_b'],
            }
            for j in range(4):
                params[f'qokr_w_{j}'] = locals()[f'{prefix}qokr_w_{j}']
                params[f'qokr_b_{j}'] = locals()[f'{prefix}qokr_b_{j}']
            proj_params.append(params)
        
        h0_list = [hk0, hv0, hk1, hv1, hk2, hv2, hk3, hv3]
        
        # === 前向计算 ===
        B, H, T, K = k.shape
        
        V = v.shape[-1]
        M = center_list[0].shape[-2]
        
        BT, BC = 64, 32
        BK = min(64, triton.next_power_of_2(K))
        BV = min(64, triton.next_power_of_2(V))
        BM = min(64, triton.next_power_of_2(M))
        BLOCK_S_OUT = min(64, triton.next_power_of_2(M))
        
        outputs = []
        saved_tensors_list = []
        k_curr, v_curr = k, v
        qok = []
        
        for layer_idx in range(4):
            hk0_l, hv0_l = h0_list[layer_idx*2], h0_list[layer_idx*2+1]
            params = proj_params[layer_idx]
            center = center_list[layer_idx]
            
            s_curr, g_curr = center_att_fwd(
                k_curr, center, decay_scale,
                B, H, T, K, BK=BK, BN=BK, BD=BK
            )
            
            g_org, g_proc = g_curr, chunk_local_cumsum(g_curr, BT)
            
            ok, hk, hkt, Ak = fwd_k(
                q=q, k=k_curr, v=s_curr, g=g_proc,
                B=B, H=H, T=T, K=K, V=M, BT=BT, BK=BK, BV=BM, BC=BC,
                h0=hk0_l, output_final_state=output_final_state, scale=scale
            )
            
            p = sigmoid_linear_fwd(
                ok, params['proj_w'], params['proj_b'],
                B, H, T, BT, BLOCK_S_OUT,
            )
            
            pg = gelu_linear_fwd(p, params[f'qokr_w_{layer_idx}'], params[f'qokr_b_{layer_idx}'])
            for i in range(0, layer_idx):
                qokr_w = params[f'qokr_w_{i}']
                qokr_b = params[f'qokr_b_{i}']
                pg *= linear_gelu_fwd(qok[i], qokr_w, qokr_b)
            qv = pg
            qok.append(qv)
            
            ov, hv, hvt, Av = fwd_v(
                q=qv, k=s_curr, v=v_curr, g=g_proc,
                B=B, H=H, T=T, K=M, V=V, BT=BT, BK=BM, BV=BV, BC=BC,
                h0=hv0_l, output_final_state=output_final_state, scale=1.
            )
            
            # 保存 MLP 输入
            k_input = k_curr
            v_input = v_curr
            
            if layer_idx < 3:
                k_curr = fused_residual_mlp_fwd(
                    k_curr, ov, 
                    params['up_w'], params['up_b'],
                    params['down_w'], params['down_b'],
                    B, H, T, K, BT, BK,
                )
                v_curr = fused_residual_mlp_fwd(
                    v_curr, ov, 
                    params['vup_w'], params['vup_b'],
                    params['vdown_w'], params['vdown_b'],
                    B, H, T, V, BT, BV,
                )
            
            outputs.extend([ov, hkt, hvt])
            
            saved_tensors_list.append({
                'q': q, 'k': k_input, 'v': v_input, 's': s_curr, 'g_org': g_org, 'g_proc': g_proc,
                'ok': ok, 'p': p, 'ov': ov, 'qv': qv, 'hk': hk, 'hv': hv, 'Av': Av,
                'hk0': hk0_l, 'hv0': hv0_l, 'params': params, 'center': center,
            })
        
        # === 保存中间变量和 qok 列表 ===
        flat_saved, saved_spec = pytree.tree_flatten(saved_tensors_list)
        flat_qok, qok_spec = pytree.tree_flatten(qok)
        
        ctx.save_for_backward(*flat_saved, *flat_qok)
        ctx.saved_spec = saved_spec
        ctx.qok_spec = qok_spec
        ctx.saved_count = len(flat_saved)
        
        # 元数据
        ctx.checkpoint_level = checkpoint_level
        ctx.scale = scale
        ctx.decay_scale = decay_scale
        ctx.BT, ctx.BV, ctx.BK = BT, BV, BK
        ctx.B, ctx.H, ctx.T, ctx.K, ctx.V, ctx.M = B, H, T, K, V, M
        ctx.BLOCK_S_OUT = BLOCK_S_OUT
        ctx.layer_count = 4
        
        return tuple(outputs)

    @staticmethod
    @contiguous
    def backward(ctx, *grad_outputs):
        B, H, T, K, V, M = ctx.B, ctx.H, ctx.T, ctx.K, ctx.V, ctx.M
        BT, BK, BV = ctx.BT, ctx.BK, ctx.BV
        
        # 恢复保存的张量
        all_saved = list(ctx.saved_tensors)
        flat_saved = all_saved[:ctx.saved_count]
        flat_qok = all_saved[ctx.saved_count:]
        
        saved_tensors_list = pytree.tree_unflatten(flat_saved, ctx.saved_spec)
        qok_list = pytree.tree_unflatten(flat_qok, ctx.qok_spec)  # 这就是 qv_list
        
        # === 关键修复：统一使用 qok_list，不要混用 qv_list ===
        # qok_list[i] 就是 forward 中第 i 层的 qv
        
        # 重算 A_list 和 B_vals_list (必须与 forward 完全一致)
        A_list = []
        B_vals_list = []
        for layer_idx in range(4):
            t = saved_tensors_list[layer_idx]
            p, params = t['p'], t['params']
            
            # A = gelu_linear(p)
            A = gelu_linear_fwd(p, params[f'qokr_w_{layer_idx}'], params[f'qokr_b_{layer_idx}'])
            A_list.append(A)
            
            # B_i = linear_gelu(qok[i]) for i < layer_idx
            B_vals = []
            for i in range(layer_idx):
                # === 关键：使用 qok_list[i] 而不是 qv_list[i] ===
                B_val = linear_gelu_fwd(qok_list[i], params[f'qokr_w_{i}'], params[f'qokr_b_{i}'])
                B_vals.append(B_val)
            B_vals_list.append(B_vals)
        
        # 初始化梯度
        dq_total = torch.zeros((B, H, T, K), device=grad_outputs[0].device, dtype=torch.float32)
        dk_running = torch.zeros((B, H, T, K), device=grad_outputs[0].device, dtype=torch.float32)
        dv_running = torch.zeros((B, H, T, V), device=grad_outputs[0].device, dtype=torch.float32)
        dqok_running = [torch.zeros((B, H, T, M), device=grad_outputs[0].device, dtype=torch.float32) for _ in range(4)]
        
        grad_h0_list = [None] * 8
        grad_centers = [None, None, None, None]
        grad_params = {}
        
        # === 从最后一层向第一层反向 ===
        for layer_idx in reversed(range(4)):
            t = saved_tensors_list[layer_idx]
            q, k, v, s, g_org, g_proc, ok, p, ov, qv, hk, hv, Av, hk0, hv0, params, center = \
                t['q'], t['k'], t['v'], t['s'], t['g_org'], t['g_proc'], t['ok'], t['p'], t['ov'], \
                t['qv'], t['hk'], t['hv'], t['Av'], t['hk0'], t['hv0'], t['params'], t['center']
            
            dov = grad_outputs[layer_idx*3].contiguous()
            dhkt = grad_outputs[layer_idx*3 + 1]
            dhvt = grad_outputs[layer_idx*3 + 2]
            
            d_params_mlp = {}
            if layer_idx < 3:
                dv_running, dov_from_v_mlp, d_vup_w, d_vup_b, d_vdown_w, d_vdown_b = fused_residual_mlp_bwd(
                    dv_running, v, ov, params['vup_w'], params['vup_b'], params['vdown_w'], params['vdown_b'],
                    B, H, T, V, BT, BV
                )
                dk_running, dov_from_k_mlp, d_kup_w, d_kup_b, d_kdown_w, d_kdown_b = fused_residual_mlp_bwd(
                    dk_running, k, ov, params['up_w'], params['up_b'], params['down_w'], params['down_b'],
                    B, H, T, K, BT, BK
                )
                dov = dov + dov_from_v_mlp + dov_from_k_mlp
                d_params_mlp = {
                    'vup_w': d_vup_w, 'vup_b': d_vup_b, 'vdown_w': d_vdown_w, 'vdown_b': d_vdown_b,
                    'up_w': d_kup_w, 'up_b': d_kup_b, 'down_w': d_kdown_w, 'down_b': d_kdown_b
                }
            
            # === 关键修复：bwd_v 的 q 参数必须用保存的 qv ===
            dqv_from_v, dsv, dv_from_v, dg_v, dhv0 = bwd_v(
                q=qv.to(q.dtype),  # 使用保存的 qv，不是 qok_list[layer_idx]
                k=s, v=v, g=g_proc, h=hv, h0=hv0, A=Av,
                do=dov, dht=dhvt, dg=None,
                B=B, H=H, T=T, K=M, V=V, BT=BT, BK=ctx.BLOCK_S_OUT, BV=BV, BC=16, scale=1.
            )
            dv_running = dv_running + dv_from_v
            
            # dqv_total = dqv_from_v + dqok_running[layer_idx]
            dqv_total = dqv_from_v + dqok_running[layer_idx]
            
            # Cross-Layer Gating Backward
            A = A_list[layer_idx]
            B_vals = B_vals_list[layer_idx]
            d_params_qokr = {}
            
            # 计算 dA (当前层 gelu_linear 输出的梯度)
            dA = dqv_total.clone()
            for i in range(layer_idx):
                dA = dA * B_vals[i]
            
            # 计算每个之前层的 dB_i，并回传梯度
            for i in range(layer_idx):
                # 乘积法则：dB_i = dqv * A * prod(B_j for j != i)
                dB_i = dqv_total * A
                for j in range(layer_idx):
                    if i != j:
                        dB_i = dB_i * B_vals[j]
                
                # === 关键修复：使用 qok_list[i] 作为 linear_gelu_bwd 的输入 ===
                dqok_i, dw_i, db_i = linear_gelu_bwd(
                    qok_list[i],  # 使用 qok_list[i]，与 forward 一致
                    dB_i, params[f'qokr_w_{i}'], params[f'qokr_b_{i}'],
                    B, H, T, BT=BT, BN=ctx.BLOCK_S_OUT
                )
                
                # 累积到 dqok_running[i]
                dqok_running[i] = dqok_running[i] + dqok_i
                d_params_qokr[f'qokr_w_{i}'] = dw_i
                d_params_qokr[f'qokr_b_{i}'] = db_i
            
            # 当前层 gelu_linear 反向
            dp, dw_L, db_L = gelu_linear_bwd(
                p, dA, params[f'qokr_w_{layer_idx}'], params[f'qokr_b_{layer_idx}'],
                B, H, T, BT=BT, BN=ctx.BLOCK_S_OUT
            )
            d_params_qokr[f'qokr_w_{layer_idx}'] = dw_L
            d_params_qokr[f'qokr_b_{layer_idx}'] = db_L
            
            # Sigmoid + Linear Backward
            dok, d_pw, d_pb = sigmoid_linear_bwd(
                ok, dp, params['proj_w'], params['proj_b'],
                B, H, T, BT=BT, BN=ctx.BLOCK_S_OUT,
            )
            
            # K-path Backward
            dq, dk, dsk, dg_k, dhk0 = bwd_k(
                q=q, k=k, v=s, g=g_proc, h=hk, h0=hk0, o=ok,
                do=dok, dht=dhkt, dg=None,
                B=B, H=H, T=T, K=K, V=M, BT=BT, BK=BK, BV=ctx.BLOCK_S_OUT, BC=16, scale=ctx.scale
            )
            dq_total = dq_total + dq
            dk_running = dk_running + dk
            
            # Gating & Center Attention Backward
            dg_total = chunk_global_reversed_cumsum(dg_v + dg_k).to(s.dtype)
            ds_total = dsv + dsk
            
            # center_att_bwd 反向 (返回 2 个值)
            dk_from_center, d_center, _ = center_att_bwd(
                ds_total, dg_total, k, center, ctx.decay_scale,
                B, H, T, K, BK=BK, BN=ctx.BLOCK_S_OUT, BD=BK
            )
            dk_running = dk_running + dk_from_center
            
            grad_centers[layer_idx] = d_center
            grad_h0_list[layer_idx*2] = dhk0
            grad_h0_list[layer_idx*2+1] = dhv0
            
            layer_grad_dict = {
                'proj_w': d_pw, 'proj_b': d_pb,
                **d_params_mlp,
                **d_params_qokr
            }
            
            for key, grad in layer_grad_dict.items():
                grad_params[f'l{layer_idx}_{key}'] = grad
        
        # === 构建返回元组 ===
        return (
            # Activations (3)
            dq_total, dk_running, dv_running,
            # Centers (4)
            grad_centers[0], grad_centers[1], grad_centers[2], grad_centers[3],
            # Layer 0 Params (18)
            grad_params.get('l0_proj_w', None), grad_params.get('l0_proj_b', None),
            grad_params.get('l0_up_w', None), grad_params.get('l0_up_b', None),
            grad_params.get('l0_down_w', None), grad_params.get('l0_down_b', None),
            grad_params.get('l0_vup_w', None), grad_params.get('l0_vup_b', None),
            grad_params.get('l0_vdown_w', None), grad_params.get('l0_vdown_b', None),
            grad_params.get('l0_qokr_w_0', None), grad_params.get('l0_qokr_b_0', None),
            grad_params.get('l0_qokr_w_1', None), grad_params.get('l0_qokr_b_1', None),
            grad_params.get('l0_qokr_w_2', None), grad_params.get('l0_qokr_b_2', None),
            grad_params.get('l0_qokr_w_3', None), grad_params.get('l0_qokr_b_3', None),
            # Layer 1 Params (18)
            grad_params.get('l1_proj_w', None), grad_params.get('l1_proj_b', None),
            grad_params.get('l1_up_w', None), grad_params.get('l1_up_b', None),
            grad_params.get('l1_down_w', None), grad_params.get('l1_down_b', None),
            grad_params.get('l1_vup_w', None), grad_params.get('l1_vup_b', None),
            grad_params.get('l1_vdown_w', None), grad_params.get('l1_vdown_b', None),
            grad_params.get('l1_qokr_w_0', None), grad_params.get('l1_qokr_b_0', None),
            grad_params.get('l1_qokr_w_1', None), grad_params.get('l1_qokr_b_1', None),
            grad_params.get('l1_qokr_w_2', None), grad_params.get('l1_qokr_b_2', None),
            grad_params.get('l1_qokr_w_3', None), grad_params.get('l1_qokr_b_3', None),
            # Layer 2 Params (18)
            grad_params.get('l2_proj_w', None), grad_params.get('l2_proj_b', None),
            grad_params.get('l2_up_w', None), grad_params.get('l2_up_b', None),
            grad_params.get('l2_down_w', None), grad_params.get('l2_down_b', None),
            grad_params.get('l2_vup_w', None), grad_params.get('l2_vup_b', None),
            grad_params.get('l2_vdown_w', None), grad_params.get('l2_vdown_b', None),
            grad_params.get('l2_qokr_w_0', None), grad_params.get('l2_qokr_b_0', None),
            grad_params.get('l2_qokr_w_1', None), grad_params.get('l2_qokr_b_1', None),
            grad_params.get('l2_qokr_w_2', None), grad_params.get('l2_qokr_b_2', None),
            grad_params.get('l2_qokr_w_3', None), grad_params.get('l2_qokr_b_3', None),
            # Layer 3 Params (18)
            grad_params.get('l3_proj_w', None), grad_params.get('l3_proj_b', None),
            grad_params.get('l3_up_w', None), grad_params.get('l3_up_b', None),
            grad_params.get('l3_down_w', None), grad_params.get('l3_down_b', None),
            grad_params.get('l3_vup_w', None), grad_params.get('l3_vup_b', None),
            grad_params.get('l3_vdown_w', None), grad_params.get('l3_vdown_b', None),
            grad_params.get('l3_qokr_w_0', None), grad_params.get('l3_qokr_b_0', None),
            grad_params.get('l3_qokr_w_1', None), grad_params.get('l3_qokr_b_1', None),
            grad_params.get('l3_qokr_w_2', None), grad_params.get('l3_qokr_b_2', None),
            grad_params.get('l3_qokr_w_3', None), grad_params.get('l3_qokr_b_3', None),
            # Constants (2)
            None, None,
            # Initial States (8)
            grad_h0_list[0], grad_h0_list[1],
            grad_h0_list[2], grad_h0_list[3],
            grad_h0_list[4], grad_h0_list[5],
            grad_h0_list[6], grad_h0_list[7],
            # Flags (2)
            None, None,
        )


import torch
from torch.cuda.amp import custom_fwd, custom_bwd

# Assuming triton, contiguous, center_att_fwd, fwd_k, etc., are imported in your actual environment.

class ChunkRSAFunctionz(torch.autograd.Function):
    
    @staticmethod
    @contiguous
    def forward(ctx,
                # === Activations (3) ===
                q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                # === Centers (4) ===
                center0, center1, center2, center3,
                # === Layer 0 Params (18) ===
                l0_proj_w, l0_proj_b,
                l0_up_w, l0_up_b, l0_down_w, l0_down_b,
                l0_vup_w, l0_vup_b, l0_vdown_w, l0_vdown_b,
                l0_qokr_w_0, l0_qokr_b_0,
                l0_qokr_w_1, l0_qokr_b_1,
                l0_qokr_w_2, l0_qokr_b_2,
                l0_qokr_w_3, l0_qokr_b_3,
                # === Layer 1 Params (18) ===
                l1_proj_w, l1_proj_b,
                l1_up_w, l1_up_b, l1_down_w, l1_down_b,
                l1_vup_w, l1_vup_b, l1_vdown_w, l1_vdown_b,
                l1_qokr_w_0, l1_qokr_b_0,
                l1_qokr_w_1, l1_qokr_b_1,
                l1_qokr_w_2, l1_qokr_b_2,
                l1_qokr_w_3, l1_qokr_b_3,
                # === Layer 2 Params (18) ===
                l2_proj_w, l2_proj_b,
                l2_up_w, l2_up_b, l2_down_w, l2_down_b,
                l2_vup_w, l2_vup_b, l2_vdown_w, l2_vdown_b,
                l2_qokr_w_0, l2_qokr_b_0,
                l2_qokr_w_1, l2_qokr_b_1,
                l2_qokr_w_2, l2_qokr_b_2,
                l2_qokr_w_3, l2_qokr_b_3,
                # === Layer 3 Params (18) ===
                l3_proj_w, l3_proj_b,
                l3_up_w, l3_up_b, l3_down_w, l3_down_b,
                l3_vup_w, l3_vup_b, l3_vdown_w, l3_vdown_b,
                l3_qokr_w_0, l3_qokr_b_0,
                l3_qokr_w_1, l3_qokr_b_1,
                l3_qokr_w_2, l3_qokr_b_2,
                l3_qokr_w_3, l3_qokr_b_3,
                # === Constants (2) ===
                scale: float, decay_scale: float,
                # === Initial States (8) ===
                hk0, hv0, hk1, hv1, hk2, hv2, hk3, hv3,
                # === Flags (2) ===
                output_final_state: bool, checkpoint_level: int):
        
        # 重组为结构
        center_list = [center0, center1, center2, center3]
        h0_list = [hk0, hv0, hk1, hv1, hk2, hv2, hk3, hv3]
        
        # 重组参数为列表
        proj_params = []
        for layer_idx in range(4):
            prefix = f'l{layer_idx}_'
            params = {
                'proj_w': locals()[f'{prefix}proj_w'],
                'proj_b': locals()[f'{prefix}proj_b'],
                'up_w': locals()[f'{prefix}up_w'],
                'up_b': locals()[f'{prefix}up_b'],
                'down_w': locals()[f'{prefix}down_w'],
                'down_b': locals()[f'{prefix}down_b'],
                'vup_w': locals()[f'{prefix}vup_w'],
                'vup_b': locals()[f'{prefix}vup_b'],
                'vdown_w': locals()[f'{prefix}vdown_w'],
                'vdown_b': locals()[f'{prefix}vdown_b'],
            }
            for j in range(4):
                params[f'qokr_w_{j}'] = locals()[f'{prefix}qokr_w_{j}']
                params[f'qokr_b_{j}'] = locals()[f'{prefix}qokr_b_{j}']
            proj_params.append(params)
        
        # === 前向计算 ===
        B, H, T, K = k.shape
        V = v.shape[-1]
        M = center_list[0].shape[-2]
        
        BT, BC = 64, 32
        BK = min(64, triton.next_power_of_2(K))
        BV = min(64, triton.next_power_of_2(V))
        BM = min(64, triton.next_power_of_2(M))
        BLOCK_S_OUT = min(64, triton.next_power_of_2(M))
        
        outputs = []
        k_curr, v_curr = k, v
        qok_list = []
        
        # === 关键修复：正确计算总大小 ===
        # 4 层 × (15 中间 + 18 参数) + 4 centers + 4 qok = 132 + 4 + 4 = 140
        num_per_layer = 33  # 15 中间 + 18 参数
        total_size = 4 * num_per_layer + 4 + 4  # layers + centers + qok
        saved_tensors = [None] * total_size
        
        idx = 0
        for layer_idx in range(4):
            hk0_l, hv0_l = h0_list[layer_idx*2], h0_list[layer_idx*2+1]
            params = proj_params[layer_idx]
            center = center_list[layer_idx]
            
            s_curr, g_curr = center_att_fwd(
                k_curr, center, decay_scale,
                B, H, T, K, BK=BK, BN=BK, BD=BK
            )
            
            g_org, g_proc = g_curr, chunk_local_cumsum(g_curr, BT)
            
            ok, hk, hkt, Ak = fwd_k(
                q=q, k=k_curr, v=s_curr, g=g_proc,
                B=B, H=H, T=T, K=K, V=M, BT=BT, BK=BK, BV=BM, BC=BC,
                h0=hk0_l, output_final_state=output_final_state, scale=scale
            )
            
            p = sigmoid_linear_fwd(
                ok, params['proj_w'], params['proj_b'],
                B, H, T, BT, BLOCK_S_OUT,
            )
            
            pg = gelu_linear_fwd(p, params[f'qokr_w_{layer_idx}'], params[f'qokr_b_{layer_idx}'])
            for i in range(0, layer_idx):
                qokr_w = params[f'qokr_w_{i}']
                qokr_b = params[f'qokr_b_{i}']
                pg *= linear_gelu_fwd(qok_list[i], qokr_w, qokr_b)
            qv = pg
            qok_list.append(qv)
            
            ov, hv, hvt, Av = fwd_v(
                q=qv, k=s_curr, v=v_curr, g=g_proc,
                B=B, H=H, T=T, K=M, V=V, BT=BT, BK=BM, BV=BV, BC=BC,
                h0=hv0_l, output_final_state=output_final_state, scale=1.
            )
            
            k_input = k_curr
            v_input = v_curr
            
            if layer_idx < 3:
                k_curr = fused_residual_mlp_fwd(
                    k_curr, ov, 
                    params['up_w'], params['up_b'],
                    params['down_w'], params['down_b'],
                    B, H, T, K, BT, BK,
                )
                v_curr = fused_residual_mlp_fwd(
                    v_curr, ov, 
                    params['vup_w'], params['vup_b'],
                    params['vdown_w'], params['vdown_b'],
                    B, H, T, V, BT, BV,
                )
            
            outputs.extend([ov, hkt, hvt])
            
            # === 保存 15 个中间变量 ===
            saved_tensors[idx] = q
            saved_tensors[idx+1] = k_input
            saved_tensors[idx+2] = v_input
            saved_tensors[idx+3] = s_curr
            saved_tensors[idx+4] = g_org
            saved_tensors[idx+5] = g_proc
            saved_tensors[idx+6] = ok
            saved_tensors[idx+7] = p
            saved_tensors[idx+8] = ov
            saved_tensors[idx+9] = qv
            saved_tensors[idx+10] = hk
            saved_tensors[idx+11] = hv
            saved_tensors[idx+12] = Av
            saved_tensors[idx+13] = hk0_l
            saved_tensors[idx+14] = hv0_l
            
            # === 保存 18 个参数 ===
            saved_tensors[idx+15] = params['proj_w']
            saved_tensors[idx+16] = params['proj_b']
            saved_tensors[idx+17] = params['up_w']
            saved_tensors[idx+18] = params['up_b']
            saved_tensors[idx+19] = params['down_w']
            saved_tensors[idx+20] = params['down_b']
            saved_tensors[idx+21] = params['vup_w']
            saved_tensors[idx+22] = params['vup_b']
            saved_tensors[idx+23] = params['vdown_w']
            saved_tensors[idx+24] = params['vdown_b']
            saved_tensors[idx+25] = params['qokr_w_0']
            saved_tensors[idx+26] = params['qokr_b_0']
            saved_tensors[idx+27] = params['qokr_w_1']
            saved_tensors[idx+28] = params['qokr_b_1']
            saved_tensors[idx+29] = params['qokr_w_2']
            saved_tensors[idx+30] = params['qokr_b_2']
            saved_tensors[idx+31] = params['qokr_w_3']
            saved_tensors[idx+32] = params['qokr_b_3']
            
            idx += num_per_layer
        
        # === 关键修复：centers 从正确位置开始 ===
        center_start = 4 * num_per_layer  # idx = 132
        saved_tensors[center_start] = center0
        saved_tensors[center_start+1] = center1
        saved_tensors[center_start+2] = center2
        saved_tensors[center_start+3] = center3
        
        # === qok_list 从 centers 之后开始 ===
        qok_start = center_start + 4  # idx = 136
        for i, qok in enumerate(qok_list):
            saved_tensors[qok_start + i] = qok
        
        ctx.save_for_backward(*saved_tensors)
        
        # 元数据
        ctx.checkpoint_level = checkpoint_level
        ctx.scale = scale
        ctx.decay_scale = decay_scale
        ctx.BT, ctx.BV, ctx.BK = BT, BV, BK
        ctx.B, ctx.H, ctx.T, ctx.K, ctx.V, ctx.M = B, H, T, K, V, M
        ctx.BLOCK_S_OUT = BLOCK_S_OUT
        ctx.layer_count = 4
        ctx.num_per_layer = num_per_layer
        ctx.num_centers = 4
        ctx.num_qok = 4
        
        return tuple(outputs)

    @staticmethod
    @contiguous
    def backward(ctx, *grad_outputs):
        B, H, T, K, V, M = ctx.B, ctx.H, ctx.T, ctx.K, ctx.V, ctx.M
        BT, BK, BV = ctx.BT, ctx.BK, ctx.BV
        num_per_layer = ctx.num_per_layer
        
        # 恢复保存的张量
        all_saved = ctx.saved_tensors
        
        # === 计算各部分起始位置 ===
        layers_end = 4 * num_per_layer  # 132
        centers_end = layers_end + ctx.num_centers  # 136
        # qok_list: 136-140
        
        # 分离数据
        saved_data = all_saved[:layers_end]
        centers = all_saved[layers_end:centers_end]
        qok_list = all_saved[centers_end:]
        
        # 初始化梯度
        dq_total = torch.zeros((B, H, T, K), device=grad_outputs[0].device, dtype=torch.float32)
        dk_running = torch.zeros((B, H, T, K), device=grad_outputs[0].device, dtype=torch.float32)
        dv_running = torch.zeros((B, H, T, V), device=grad_outputs[0].device, dtype=torch.float32)
        dqok_running = [torch.zeros((B, H, T, M), device=grad_outputs[0].device, dtype=torch.float32) for _ in range(4)]
        
        grad_h0_list = [None] * 8
        grad_centers = [None, None, None, None]
        grad_params = {}
        
        # === 从最后一层向第一层反向 ===
        for layer_idx in reversed(range(4)):
            base_idx = layer_idx * num_per_layer
            
            # 15 个中间变量
            q = saved_data[base_idx]
            k = saved_data[base_idx + 1]
            v = saved_data[base_idx + 2]
            s = saved_data[base_idx + 3]
            g_org = saved_data[base_idx + 4]
            g_proc = saved_data[base_idx + 5]
            ok = saved_data[base_idx + 6]
            p = saved_data[base_idx + 7]
            ov = saved_data[base_idx + 8]
            qv = saved_data[base_idx + 9]
            hk = saved_data[base_idx + 10]
            hv = saved_data[base_idx + 11]
            Av = saved_data[base_idx + 12]
            hk0 = saved_data[base_idx + 13]
            hv0 = saved_data[base_idx + 14]
            
            # 18 个参数 (重建 params 字典)
            params = {
                'proj_w': saved_data[base_idx + 15],
                'proj_b': saved_data[base_idx + 16],
                'up_w': saved_data[base_idx + 17],
                'up_b': saved_data[base_idx + 18],
                'down_w': saved_data[base_idx + 19],
                'down_b': saved_data[base_idx + 20],
                'vup_w': saved_data[base_idx + 21],
                'vup_b': saved_data[base_idx + 22],
                'vdown_w': saved_data[base_idx + 23],
                'vdown_b': saved_data[base_idx + 24],
                'qokr_w_0': saved_data[base_idx + 25],
                'qokr_b_0': saved_data[base_idx + 26],
                'qokr_w_1': saved_data[base_idx + 27],
                'qokr_b_1': saved_data[base_idx + 28],
                'qokr_w_2': saved_data[base_idx + 29],
                'qokr_b_2': saved_data[base_idx + 30],
                'qokr_w_3': saved_data[base_idx + 31],
                'qokr_b_3': saved_data[base_idx + 32],
            }
            
            center = centers[layer_idx]
            
            dov = grad_outputs[layer_idx*3].contiguous()
            dhkt = grad_outputs[layer_idx*3 + 1]
            dhvt = grad_outputs[layer_idx*3 + 2]
            
            # NaN 检查
            if torch.isnan(dov).any():
                dov = torch.nan_to_num(dov, nan=0.0, posinf=1e6, neginf=-1e6)
            
            d_params_mlp = {}
            if layer_idx < 3:
                dv_running, dov_from_v_mlp, d_vup_w, d_vup_b, d_vdown_w, d_vdown_b = fused_residual_mlp_bwd(
                    dv_running, v, ov, params['vup_w'], params['vup_b'], params['vdown_w'], params['vdown_b'],
                    B, H, T, V, BT, BV
                )
                dk_running, dov_from_k_mlp, d_kup_w, d_kup_b, d_kdown_w, d_kdown_b = fused_residual_mlp_bwd(
                    dk_running, k, ov, params['up_w'], params['up_b'], params['down_w'], params['down_b'],
                    B, H, T, K, BT, BK
                )
                dov = dov + dov_from_v_mlp + dov_from_k_mlp
                d_params_mlp = {
                    'vup_w': d_vup_w, 'vup_b': d_vup_b, 'vdown_w': d_vdown_w, 'vdown_b': d_vdown_b,
                    'up_w': d_kup_w, 'up_b': d_kup_b, 'down_w': d_kdown_w, 'down_b': d_kdown_b
                }
            
            # V-path Backward
            dqv_from_v, dsv, dv_from_v, dg_v, dhv0 = bwd_v(
                q=qv.to(q.dtype), k=s, v=v, g=g_proc, h=hv, h0=hv0, A=Av,
                do=dov, dht=dhvt, dg=None,
                B=B, H=H, T=T, K=M, V=V, BT=BT, BK=ctx.BLOCK_S_OUT, BV=BV, BC=16, scale=1.
            )
            
            # NaN 检查
            if torch.isnan(dv_from_v).any():
                dv_from_v = torch.nan_to_num(dv_from_v, nan=0.0, posinf=1e6, neginf=-1e6)
            if torch.isnan(dqv_from_v).any():
                dqv_from_v = torch.nan_to_num(dqv_from_v, nan=0.0, posinf=1e6, neginf=-1e6)
            
            dv_running = dv_running + dv_from_v
            
            dqv_total = dqv_from_v + dqok_running[layer_idx]
            
            # 重算 A 和 B_vals
            A = gelu_linear_fwd(p, params[f'qokr_w_{layer_idx}'], params[f'qokr_b_{layer_idx}'])
            
            B_vals = []
            for i in range(layer_idx):
                B_val = linear_gelu_fwd(qok_list[i], params[f'qokr_w_{i}'], params[f'qokr_b_{i}'])
                B_vals.append(B_val)
            
            d_params_qokr = {}
            
            # 计算 dA
            dA = dqv_total.clone()
            for i in range(layer_idx):
                dA = dA * B_vals[i]
            
            # 计算 dB_i
            for i in range(layer_idx):
                dB_i = dqv_total * A
                for j in range(layer_idx):
                    if i != j:
                        dB_i = dB_i * B_vals[j]
                
                dqok_i, dw_i, db_i = linear_gelu_bwd(
                    qok_list[i], dB_i, params[f'qokr_w_{i}'], params[f'qokr_b_{i}'],
                    B, H, T, BT=BT, BN=ctx.BLOCK_S_OUT
                )
                
                if torch.isnan(dqok_i).any():
                    dqok_i = torch.nan_to_num(dqok_i, nan=0.0, posinf=1e6, neginf=-1e6)
                
                dqok_running[i] = dqok_running[i] + dqok_i
                d_params_qokr[f'qokr_w_{i}'] = dw_i
                d_params_qokr[f'qokr_b_{i}'] = db_i
            
            # 当前层 gelu_linear 反向
            dp, dw_L, db_L = gelu_linear_bwd(
                p, dA, params[f'qokr_w_{layer_idx}'], params[f'qokr_b_{layer_idx}'],
                B, H, T, BT=BT, BN=ctx.BLOCK_S_OUT
            )
            d_params_qokr[f'qokr_w_{layer_idx}'] = dw_L
            d_params_qokr[f'qokr_b_{layer_idx}'] = db_L
            
            # Sigmoid + Linear Backward
            dok, d_pw, d_pb = sigmoid_linear_bwd(
                ok, dp, params['proj_w'], params['proj_b'],
                B, H, T, BT=BT, BN=ctx.BLOCK_S_OUT,
            )
            
            # K-path Backward
            dq, dk, dsk, dg_k, dhk0 = bwd_k(
                q=q, k=k, v=s, g=g_proc, h=hk, h0=hk0, o=ok,
                do=dok, dht=dhkt, dg=None,
                B=B, H=H, T=T, K=K, V=M, BT=BT, BK=BK, BV=ctx.BLOCK_S_OUT, BC=16, scale=ctx.scale
            )
            dq_total = dq_total + dq
            dk_running = dk_running + dk
            
            # Gating & Center Attention Backward
            dg_total = chunk_global_reversed_cumsum(dg_v + dg_k).to(s.dtype)
            ds_total = dsv + dsk
            
            dk_from_center, d_center, _ = center_att_bwd(
                ds_total, dg_total, k, center, ctx.decay_scale,
                B, H, T, K, BK=BK, BN=ctx.BLOCK_S_OUT, BD=BK
            )
            dk_running = dk_running + dk_from_center
            
            grad_centers[layer_idx] = d_center
            grad_h0_list[layer_idx*2] = dhk0
            grad_h0_list[layer_idx*2+1] = dhv0
            
            layer_grad_dict = {
                'proj_w': d_pw, 'proj_b': d_pb,
                **d_params_mlp,
                **d_params_qokr
            }
            
            for key, grad in layer_grad_dict.items():
                grad_params[f'l{layer_idx}_{key}'] = grad
        
        # # 最终 NaN 检查
        # if torch.isnan(dq_total).any():
        #     dq_total = torch.nan_to_num(dq_total, nan=0.0, posinf=1e6, neginf=-1e6)
        #     print("Warning: NaN detected in dq_total, replaced with zeros.")
        # if torch.isnan(dk_running).any():
        #     dk_running = torch.nan_to_num(dk_running, nan=0.0, posinf=1e6, neginf=-1e6)
        #     print("Warning: NaN detected in dk_running, replaced with zeros.")
        # if torch.isnan(dv_running).any():
        #     dv_running = torch.nan_to_num(dv_running, nan=0.0, posinf=1e6, neginf=-1e6)
        #     print("Warning: NaN detected in dv_running, replaced with zeros.")
        
        # === 构建返回元组 ===
        return (
            dq_total, dk_running, dv_running,
            grad_centers[0], grad_centers[1], grad_centers[2], grad_centers[3],
            grad_params.get('l0_proj_w', None), grad_params.get('l0_proj_b', None),
            grad_params.get('l0_up_w', None), grad_params.get('l0_up_b', None),
            grad_params.get('l0_down_w', None), grad_params.get('l0_down_b', None),
            grad_params.get('l0_vup_w', None), grad_params.get('l0_vup_b', None),
            grad_params.get('l0_vdown_w', None), grad_params.get('l0_vdown_b', None),
            grad_params.get('l0_qokr_w_0', None), grad_params.get('l0_qokr_b_0', None),
            grad_params.get('l0_qokr_w_1', None), grad_params.get('l0_qokr_b_1', None),
            grad_params.get('l0_qokr_w_2', None), grad_params.get('l0_qokr_b_2', None),
            grad_params.get('l0_qokr_w_3', None), grad_params.get('l0_qokr_b_3', None),
            grad_params.get('l1_proj_w', None), grad_params.get('l1_proj_b', None),
            grad_params.get('l1_up_w', None), grad_params.get('l1_up_b', None),
            grad_params.get('l1_down_w', None), grad_params.get('l1_down_b', None),
            grad_params.get('l1_vup_w', None), grad_params.get('l1_vup_b', None),
            grad_params.get('l1_vdown_w', None), grad_params.get('l1_vdown_b', None),
            grad_params.get('l1_qokr_w_0', None), grad_params.get('l1_qokr_b_0', None),
            grad_params.get('l1_qokr_w_1', None), grad_params.get('l1_qokr_b_1', None),
            grad_params.get('l1_qokr_w_2', None), grad_params.get('l1_qokr_b_2', None),
            grad_params.get('l1_qokr_w_3', None), grad_params.get('l1_qokr_b_3', None),
            grad_params.get('l2_proj_w', None), grad_params.get('l2_proj_b', None),
            grad_params.get('l2_up_w', None), grad_params.get('l2_up_b', None),
            grad_params.get('l2_down_w', None), grad_params.get('l2_down_b', None),
            grad_params.get('l2_vup_w', None), grad_params.get('l2_vup_b', None),
            grad_params.get('l2_vdown_w', None), grad_params.get('l2_vdown_b', None),
            grad_params.get('l2_qokr_w_0', None), grad_params.get('l2_qokr_b_0', None),
            grad_params.get('l2_qokr_w_1', None), grad_params.get('l2_qokr_b_1', None),
            grad_params.get('l2_qokr_w_2', None), grad_params.get('l2_qokr_b_2', None),
            grad_params.get('l2_qokr_w_3', None), grad_params.get('l2_qokr_b_3', None),
            grad_params.get('l3_proj_w', None), grad_params.get('l3_proj_b', None),
            grad_params.get('l3_up_w', None), grad_params.get('l3_up_b', None),
            grad_params.get('l3_down_w', None), grad_params.get('l3_down_b', None),
            grad_params.get('l3_vup_w', None), grad_params.get('l3_vup_b', None),
            grad_params.get('l3_vdown_w', None), grad_params.get('l3_vdown_b', None),
            grad_params.get('l3_qokr_w_0', None), grad_params.get('l3_qokr_b_0', None),
            grad_params.get('l3_qokr_w_1', None), grad_params.get('l3_qokr_b_1', None),
            grad_params.get('l3_qokr_w_2', None), grad_params.get('l3_qokr_b_2', None),
            grad_params.get('l3_qokr_w_3', None), grad_params.get('l3_qokr_b_3', None),
            None, None,
            grad_h0_list[0], grad_h0_list[1],
            grad_h0_list[2], grad_h0_list[3],
            grad_h0_list[4], grad_h0_list[5],
            grad_h0_list[6], grad_h0_list[7],
            None, None,
        )


class ChunkRSAFunctionznofor(torch.autograd.Function):
    
    @staticmethod
    @contiguous
    def forward(ctx,
                # === Activations (3) ===
                q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                # === Centers (4) ===
                center0, center1, center2, center3,
                # === Layer 0 Params (18) ===
                l0_proj_w, l0_proj_b,
                l0_up_w, l0_up_b, l0_down_w, l0_down_b,
                l0_vup_w, l0_vup_b, l0_vdown_w, l0_vdown_b,
                l0_qokr_w_0, l0_qokr_b_0,
                l0_qokr_w_1, l0_qokr_b_1,
                l0_qokr_w_2, l0_qokr_b_2,
                l0_qokr_w_3, l0_qokr_b_3,
                # === Layer 1 Params (18) ===
                l1_proj_w, l1_proj_b,
                l1_up_w, l1_up_b, l1_down_w, l1_down_b,
                l1_vup_w, l1_vup_b, l1_vdown_w, l1_vdown_b,
                l1_qokr_w_0, l1_qokr_b_0,
                l1_qokr_w_1, l1_qokr_b_1,
                l1_qokr_w_2, l1_qokr_b_2,
                l1_qokr_w_3, l1_qokr_b_3,
                # === Layer 2 Params (18) ===
                l2_proj_w, l2_proj_b,
                l2_up_w, l2_up_b, l2_down_w, l2_down_b,
                l2_vup_w, l2_vup_b, l2_vdown_w, l2_vdown_b,
                l2_qokr_w_0, l2_qokr_b_0,
                l2_qokr_w_1, l2_qokr_b_1,
                l2_qokr_w_2, l2_qokr_b_2,
                l2_qokr_w_3, l2_qokr_b_3,
                # === Layer 3 Params (18) ===
                l3_proj_w, l3_proj_b,
                l3_up_w, l3_up_b, l3_down_w, l3_down_b,
                l3_vup_w, l3_vup_b, l3_vdown_w, l3_vdown_b,
                l3_qokr_w_0, l3_qokr_b_0,
                l3_qokr_w_1, l3_qokr_b_1,
                l3_qokr_w_2, l3_qokr_b_2,
                l3_qokr_w_3, l3_qokr_b_3,
                # === Constants (2) ===
                scale: float, decay_scale: float,
                # === Initial States (8) ===
                hk0, hv0, hk1, hv1, hk2, hv2, hk3, hv3,
                # === Flags (2) ===
                output_final_state: bool, checkpoint_level: int):
        
        # === 维度计算 ===
        B, H, T, K = k.shape
        V = v.shape[-1]
        M = center0.shape[-2]
        
        BT, BC = 64, 32
        BK = min(64, triton.next_power_of_2(K))
        BV = min(64, triton.next_power_of_2(V))
        BM = min(64, triton.next_power_of_2(M))
        BLOCK_S_OUT = min(64, triton.next_power_of_2(M))
        
        # === 预分配输出缓冲区 ===
        outputs = [None] * 12  # 4层 * 3输出
        
        # === 预分配保存张量缓冲区 (固定大小，避免动态扩容) ===
        # 每层 33 个张量 (15 中间 + 18 参数)
        # 总计: 132 + 4 centers + 4 qok = 140
        saved_tensors = [None] * 140
        
        # ============ LAYER 0 ============
        k0_input = k
        v0_input = v
        
        s0, g0_org = center_att_fwd(k0_input, center0, decay_scale, B, H, T, K, BK=BK, BN=BK, BD=BK)
        g0_proc = chunk_local_cumsum(g0_org, BT)
        
        ok0, hk0, hkt0, Ak0 = fwd_k(
            q=q, k=k0_input, v=s0, g=g0_proc,
            B=B, H=H, T=T, K=K, V=M, BT=BT, BK=BK, BV=BM, BC=BC,
            h0=hk0, output_final_state=output_final_state, scale=scale
        )
        
        p0 = sigmoid_linear_fwd(ok0, l0_proj_w, l0_proj_b, B, H, T, BT, BLOCK_S_OUT)
        pg0 = gelu_linear_fwd(p0, l0_qokr_w_0, l0_qokr_b_0)
        qv0 = pg0  # 第0层无历史层相乘
        
        ov0, hv0, hvt0, Av0 = fwd_v(
            q=qv0, k=s0, v=v0_input, g=g0_proc,
            B=B, H=H, T=T, K=M, V=V, BT=BT, BK=BM, BV=BV, BC=BC,
            h0=hv0, output_final_state=output_final_state, scale=1.
        )
        
        # MLP 更新 (layer 0 -> 1)
        k1_input = fused_residual_mlp_fwd(k0_input, ov0, l0_up_w, l0_up_b, l0_down_w, l0_down_b, B, H, T, K, BT, BK)
        v1_input = fused_residual_mlp_fwd(v0_input, ov0, l0_vup_w, l0_vup_b, l0_vdown_w, l0_vdown_b, B, H, T, V, BT, BV)
        
        outputs[0], outputs[1], outputs[2] = ov0, hkt0, hvt0
        
        # 保存 Layer 0 (idx 0-32)
        saved_tensors[0:15] = [q, k0_input, v0_input, s0, g0_org, g0_proc, ok0, p0, ov0, qv0, hk0, hv0, Av0, hk0, hv0]
        saved_tensors[15:33] = [l0_proj_w, l0_proj_b, l0_up_w, l0_up_b, l0_down_w, l0_down_b,
                                  l0_vup_w, l0_vup_b, l0_vdown_w, l0_vdown_b,
                                  l0_qokr_w_0, l0_qokr_b_0, l0_qokr_w_1, l0_qokr_b_1,
                                  l0_qokr_w_2, l0_qokr_b_2, l0_qokr_w_3, l0_qokr_b_3]
        
        # ============ LAYER 1 ============
        s1, g1_org = center_att_fwd(k1_input, center1, decay_scale, B, H, T, K, BK=BK, BN=BK, BD=BK)
        g1_proc = chunk_local_cumsum(g1_org, BT)
        
        ok1, hk1, hkt1, Ak1 = fwd_k(
            q=q, k=k1_input, v=s1, g=g1_proc,
            B=B, H=H, T=T, K=K, V=M, BT=BT, BK=BK, BV=BM, BC=BC,
            h0=hk1, output_final_state=output_final_state, scale=scale
        )
        
        p1 = sigmoid_linear_fwd(ok1, l1_proj_w, l1_proj_b, B, H, T, BT, BLOCK_S_OUT)
        pg1 = gelu_linear_fwd(p1, l1_qokr_w_1, l1_qokr_b_1)
        B0_val = linear_gelu_fwd(qv0, l1_qokr_w_0, l1_qokr_b_0)
        qv1 = pg1 * B0_val
        
        ov1, hv1, hvt1, Av1 = fwd_v(
            q=qv1, k=s1, v=v1_input, g=g1_proc,
            B=B, H=H, T=T, K=M, V=V, BT=BT, BK=BM, BV=BV, BC=BC,
            h0=hv1, output_final_state=output_final_state, scale=1.
        )
        
        k2_input = fused_residual_mlp_fwd(k1_input, ov1, l1_up_w, l1_up_b, l1_down_w, l1_down_b, B, H, T, K, BT, BK)
        v2_input = fused_residual_mlp_fwd(v1_input, ov1, l1_vup_w, l1_vup_b, l1_vdown_w, l1_vdown_b, B, H, T, V, BT, BV)
        
        outputs[3], outputs[4], outputs[5] = ov1, hkt1, hvt1
        
        # 保存 Layer 1 (idx 33-65)
        saved_tensors[33:48] = [q, k1_input, v1_input, s1, g1_org, g1_proc, ok1, p1, ov1, qv1, hk1, hv1, Av1, hk1, hv1]
        saved_tensors[48:66] = [l1_proj_w, l1_proj_b, l1_up_w, l1_up_b, l1_down_w, l1_down_b,
                                l1_vup_w, l1_vup_b, l1_vdown_w, l1_vdown_b,
                                l1_qokr_w_0, l1_qokr_b_0, l1_qokr_w_1, l1_qokr_b_1,
                                l1_qokr_w_2, l1_qokr_b_2, l1_qokr_w_3, l1_qokr_b_3]
        
        # ============ LAYER 2 ============
        s2, g2_org = center_att_fwd(k2_input, center2, decay_scale, B, H, T, K, BK=BK, BN=BK, BD=BK)
        g2_proc = chunk_local_cumsum(g2_org, BT)
        
        ok2, hk2, hkt2, Ak2 = fwd_k(
            q=q, k=k2_input, v=s2, g=g2_proc,
            B=B, H=H, T=T, K=K, V=M, BT=BT, BK=BK, BV=BM, BC=BC,
            h0=hk2, output_final_state=output_final_state, scale=scale
        )
        
        p2 = sigmoid_linear_fwd(ok2, l2_proj_w, l2_proj_b, B, H, T, BT, BLOCK_S_OUT)
        pg2 = gelu_linear_fwd(p2, l2_qokr_w_2, l2_qokr_b_2)
        B0_val = linear_gelu_fwd(qv0, l2_qokr_w_0, l2_qokr_b_0)
        B1_val = linear_gelu_fwd(qv1, l2_qokr_w_1, l2_qokr_b_1)
        qv2 = pg2 * B0_val * B1_val
        
        ov2, hv2, hvt2, Av2 = fwd_v(
            q=qv2, k=s2, v=v2_input, g=g2_proc,
            B=B, H=H, T=T, K=M, V=V, BT=BT, BK=BM, BV=BV, BC=BC,
            h0=hv2, output_final_state=output_final_state, scale=1.
        )
        
        k3_input = fused_residual_mlp_fwd(k2_input, ov2, l2_up_w, l2_up_b, l2_down_w, l2_down_b, B, H, T, K, BT, BK)
        v3_input = fused_residual_mlp_fwd(v2_input, ov2, l2_vup_w, l2_vup_b, l2_vdown_w, l2_vdown_b, B, H, T, V, BT, BV)
        
        outputs[6], outputs[7], outputs[8] = ov2, hkt2, hvt2
        
        # 保存 Layer 2 (idx 66-98)
        saved_tensors[66:81] = [q, k2_input, v2_input, s2, g2_org, g2_proc, ok2, p2, ov2, qv2, hk2, hv2, Av2, hk2, hv2]
        saved_tensors[81:99] = [l2_proj_w, l2_proj_b, l2_up_w, l2_up_b, l2_down_w, l2_down_b,
                                l2_vup_w, l2_vup_b, l2_vdown_w, l2_vdown_b,
                                l2_qokr_w_0, l2_qokr_b_0, l2_qokr_w_1, l2_qokr_b_1,
                                l2_qokr_w_2, l2_qokr_b_2, l2_qokr_w_3, l2_qokr_b_3]
        
        # ============ LAYER 3 ============
        s3, g3_org = center_att_fwd(k3_input, center3, decay_scale, B, H, T, K, BK=BK, BN=BK, BD=BK)
        g3_proc = chunk_local_cumsum(g3_org, BT)
        
        ok3, hk3, hkt3, Ak3 = fwd_k(
            q=q, k=k3_input, v=s3, g=g3_proc,
            B=B, H=H, T=T, K=K, V=M, BT=BT, BK=BK, BV=BM, BC=BC,
            h0=hk3, output_final_state=output_final_state, scale=scale
        )
        
        p3 = sigmoid_linear_fwd(ok3, l3_proj_w, l3_proj_b, B, H, T, BT, BLOCK_S_OUT)
        pg3 = gelu_linear_fwd(p3, l3_qokr_w_3, l3_qokr_b_3)
        B0_val = linear_gelu_fwd(qv0, l3_qokr_w_0, l3_qokr_b_0)
        B1_val = linear_gelu_fwd(qv1, l3_qokr_w_1, l3_qokr_b_1)
        B2_val = linear_gelu_fwd(qv2, l3_qokr_w_2, l3_qokr_b_2)
        qv3 = pg3 * B0_val * B1_val * B2_val
        
        ov3, hv3, hvt3, Av3 = fwd_v(
            q=qv3, k=s3, v=v3_input, g=g3_proc,
            B=B, H=H, T=T, K=M, V=V, BT=BT, BK=BM, BV=BV, BC=BC,
            h0=hv3, output_final_state=output_final_state, scale=1.
        )
        
        # Layer 3 无 MLP 更新
        outputs[9], outputs[10], outputs[11] = ov3, hkt3, hvt3
        
        # 保存 Layer 3 (idx 99-131)
        saved_tensors[99:114] = [q, k3_input, v3_input, s3, g3_org, g3_proc, ok3, p3, ov3, qv3, hk3, hv3, Av3, hk3, hv3]
        saved_tensors[114:132] = [l3_proj_w, l3_proj_b, l3_up_w, l3_up_b, l3_down_w, l3_down_b,
                                  l3_vup_w, l3_vup_b, l3_vdown_w, l3_vdown_b,
                                  l3_qokr_w_0, l3_qokr_b_0, l3_qokr_w_1, l3_qokr_b_1,
                                  l3_qokr_w_2, l3_qokr_b_2, l3_qokr_w_3, l3_qokr_b_3]
        
        # 保存 centers (idx 132-135)
        saved_tensors[132], saved_tensors[133], saved_tensors[134], saved_tensors[135] = center0, center1, center2, center3
        
        # 保存 qok_list (idx 136-139)
        saved_tensors[136], saved_tensors[137], saved_tensors[138], saved_tensors[139] = qv0, qv1, qv2, qv3
        
        # 保存元数据
        ctx.save_for_backward(*saved_tensors)
        ctx.B, ctx.H, ctx.T, ctx.K, ctx.V, ctx.M = B, H, T, K, V, M
        ctx.BT, ctx.BK, ctx.BV, ctx.BLOCK_S_OUT = BT, BK, BV, BLOCK_S_OUT
        ctx.scale, ctx.decay_scale = scale, decay_scale
        
        return tuple(outputs)

    @staticmethod
    @contiguous
    def backward(ctx, *grad_outputs):
        B, H, T, K, V, M = ctx.B, ctx.H, ctx.T, ctx.K, ctx.V, ctx.M
        BT, BK, BV, BLOCK_S_OUT = ctx.BT, ctx.BK, ctx.BV, ctx.BLOCK_S_OUT
        scale, decay_scale = ctx.scale, ctx.decay_scale
        
        # 恢复保存的张量 (固定索引，无动态查找)
        st = ctx.saved_tensors  # alias for speed
        
        # ============ 预提取所有层数据 (避免重复索引) ============
        # Layer 0 data (0-32)
        q0, k0, v0, s0, g0_org, g0_proc = st[0], st[1], st[2], st[3], st[4], st[5]
        ok0, p0, ov0, qv0 = st[6], st[7], st[8], st[9]
        hk0, hv0, Av0, hk0_0, hv0_0 = st[10], st[11], st[12], st[13], st[14]
        l0_proj_w, l0_proj_b = st[15], st[16]
        l0_up_w, l0_up_b, l0_down_w, l0_down_b = st[17], st[18], st[19], st[20]
        l0_vup_w, l0_vup_b, l0_vdown_w, l0_vdown_b = st[21], st[22], st[23], st[24]
        l0_qokr_w_0, l0_qokr_b_0 = st[25], st[26]
        l0_qokr_w_1, l0_qokr_b_1 = st[27], st[28]
        l0_qokr_w_2, l0_qokr_b_2 = st[29], st[30]
        l0_qokr_w_3, l0_qokr_b_3 = st[31], st[32]
        
        # Layer 1 data (33-65)
        q1, k1, v1, s1, g1_org, g1_proc = st[33], st[34], st[35], st[36], st[37], st[38]
        ok1, p1, ov1, qv1 = st[39], st[40], st[41], st[42]
        hk1, hv1, Av1, hk1_0, hv1_0 = st[43], st[44], st[45], st[46], st[47]
        l1_proj_w, l1_proj_b = st[48], st[49]
        l1_up_w, l1_up_b, l1_down_w, l1_down_b = st[50], st[51], st[52], st[53]
        l1_vup_w, l1_vup_b, l1_vdown_w, l1_vdown_b = st[54], st[55], st[56], st[57]
        l1_qokr_w_0, l1_qokr_b_0 = st[58], st[59]
        l1_qokr_w_1, l1_qokr_b_1 = st[60], st[61]
        l1_qokr_w_2, l1_qokr_b_2 = st[62], st[63]
        l1_qokr_w_3, l1_qokr_b_3 = st[64], st[65]
        
        # Layer 2 data (66-98)
        q2, k2, v2, s2, g2_org, g2_proc = st[66], st[67], st[68], st[69], st[70], st[71]
        ok2, p2, ov2, qv2 = st[72], st[73], st[74], st[75]
        hk2, hv2, Av2, hk2_0, hv2_0 = st[76], st[77], st[78], st[79], st[80]
        l2_proj_w, l2_proj_b = st[81], st[82]
        l2_up_w, l2_up_b, l2_down_w, l2_down_b = st[83], st[84], st[85], st[86]
        l2_vup_w, l2_vup_b, l2_vdown_w, l2_vdown_b = st[87], st[88], st[89], st[90]
        l2_qokr_w_0, l2_qokr_b_0 = st[91], st[92]
        l2_qokr_w_1, l2_qokr_b_1 = st[93], st[94]
        l2_qokr_w_2, l2_qokr_b_2 = st[95], st[96]
        l2_qokr_w_3, l2_qokr_b_3 = st[97], st[98]
        
        # Layer 3 data (99-131)
        q3, k3, v3, s3, g3_org, g3_proc = st[99], st[100], st[101], st[102], st[103], st[104]
        ok3, p3, ov3, qv3 = st[105], st[106], st[107], st[108]
        hk3, hv3, Av3, hk3_0, hv3_0 = st[109], st[110], st[111], st[112], st[113]
        l3_proj_w, l3_proj_b = st[114], st[115]
        l3_up_w, l3_up_b, l3_down_w, l3_down_b = st[116], st[117], st[118], st[119]
        l3_vup_w, l3_vup_b, l3_vdown_w, l3_vdown_b = st[120], st[121], st[122], st[123]
        l3_qokr_w_0, l3_qokr_b_0 = st[124], st[125]
        l3_qokr_w_1, l3_qokr_b_1 = st[126], st[127]
        l3_qokr_w_2, l3_qokr_b_2 = st[128], st[129]
        l3_qokr_w_3, l3_qokr_b_3 = st[130], st[131]
        
        # Centers (132-135)
        center0, center1, center2, center3 = st[132], st[133], st[134], st[135]
        
        # qok_list (136-139)
        qv0_saved, qv1_saved, qv2_saved, qv3_saved = st[136], st[137], st[138], st[139]
        
        # ============ 预计算 A_list 和 B_vals (与 forward 一致) ============
        A0 = gelu_linear_fwd(p0, l0_qokr_w_0, l0_qokr_b_0)
        A1 = gelu_linear_fwd(p1, l1_qokr_w_1, l1_qokr_b_1)
        A2 = gelu_linear_fwd(p2, l2_qokr_w_2, l2_qokr_b_2)
        A3 = gelu_linear_fwd(p3, l3_qokr_w_3, l3_qokr_b_3)
        
        B0_1 = linear_gelu_fwd(qv0_saved, l1_qokr_w_0, l1_qokr_b_0)
        B0_2 = linear_gelu_fwd(qv0_saved, l2_qokr_w_0, l2_qokr_b_0)
        B1_2 = linear_gelu_fwd(qv1_saved, l2_qokr_w_1, l2_qokr_b_1)
        B0_3 = linear_gelu_fwd(qv0_saved, l3_qokr_w_0, l3_qokr_b_0)
        B1_3 = linear_gelu_fwd(qv1_saved, l3_qokr_w_1, l3_qokr_b_1)
        B2_3 = linear_gelu_fwd(qv2_saved, l3_qokr_w_2, l3_qokr_b_2)
        
        # ============ 初始化梯度 ============
        dq_total = torch.zeros((B, H, T, K), device=grad_outputs[0].device, dtype=torch.float32)
        dk_running = torch.zeros((B, H, T, K), device=grad_outputs[0].device, dtype=torch.float32)
        dv_running = torch.zeros((B, H, T, V), device=grad_outputs[0].device, dtype=torch.float32)
        dqok0 = torch.zeros((B, H, T, M), device=grad_outputs[0].device, dtype=torch.float32)
        dqok1 = torch.zeros((B, H, T, M), device=grad_outputs[0].device, dtype=torch.float32)
        dqok2 = torch.zeros((B, H, T, M), device=grad_outputs[0].device, dtype=torch.float32)
        dqok3 = torch.zeros((B, H, T, M), device=grad_outputs[0].device, dtype=torch.float32)
        
        grad_h0_list = [None] * 8
        grad_centers = [None, None, None, None]
        
        # ============ LAYER 3 BACKWARD ============
        dov3 = grad_outputs[9].contiguous()
        dhkt3 = grad_outputs[10]
        dhvt3 = grad_outputs[11]
        
        # Layer 3 无 MLP
        
        # V-path backward
        dqv3_from_v, dsv3, dv3_from_v, dg_v3, dhv0_3 = bwd_v(
            q=qv3, k=s3, v=v3, g=g3_proc, h=hv3, h0=hv3_0, A=Av3,
            do=dov3, dht=dhvt3, dg=None,
            B=B, H=H, T=T, K=M, V=V, BT=BT, BK=BLOCK_S_OUT, BV=BV, BC=16, scale=1.
        )
        dv_running = dv_running + dv3_from_v
        
        # Gating backward: qv3 = A3 * B0_3 * B1_3 * B2_3
        dqv3_total = dqv3_from_v + dqok3  # dqok3 is zeros for layer 3
        
        # dA3 = dqv3_total * B0_3 * B1_3 * B2_3
        dA3 = dqv3_total * B0_3 * B1_3 * B2_3
        
        # dB0_3 = dqv3_total * A3 * B1_3 * B2_3
        dB0_3 = dqv3_total * A3 * B1_3 * B2_3
        dqok0_3, dw_l3_qokr_w_0, db_l3_qokr_b_0 = linear_gelu_bwd(
            qv0_saved, dB0_3, l3_qokr_w_0, l3_qokr_b_0, B, H, T, BT=BT, BN=BLOCK_S_OUT
        )
        dqok0 = dqok0 + dqok0_3
        
        # dB1_3 = dqv3_total * A3 * B0_3 * B2_3
        dB1_3 = dqv3_total * A3 * B0_3 * B2_3
        dqok1_3, dw_l3_qokr_w_1, db_l3_qokr_b_1 = linear_gelu_bwd(
            qv1_saved, dB1_3, l3_qokr_w_1, l3_qokr_b_1, B, H, T, BT=BT, BN=BLOCK_S_OUT
        )
        dqok1 = dqok1 + dqok1_3
        
        # dB2_3 = dqv3_total * A3 * B0_3 * B1_3
        dB2_3 = dqv3_total * A3 * B0_3 * B1_3
        dqok2_3, dw_l3_qokr_w_2, db_l3_qokr_b_2 = linear_gelu_bwd(
            qv2_saved, dB2_3, l3_qokr_w_2, l3_qokr_b_2, B, H, T, BT=BT, BN=BLOCK_S_OUT
        )
        dqok2 = dqok2 + dqok2_3
        
        # Current layer gelu_linear backward
        dp3, dw_l3_qokr_w_3, db_l3_qokr_b_3 = gelu_linear_bwd(
            p3, dA3, l3_qokr_w_3, l3_qokr_b_3, B, H, T, BT=BT, BN=BLOCK_S_OUT
        )
        
        # Sigmoid + Linear backward
        dok3, d_l3_proj_w, d_l3_proj_b = sigmoid_linear_bwd(
            ok3, dp3, l3_proj_w, l3_proj_b, B, H, T, BT=BT, BN=BLOCK_S_OUT,
        )
        
        # K-path backward
        dq3, dk3, dsk3, dg_k3, dhk0_3 = bwd_k(
            q=q3, k=k3, v=s3, g=g3_proc, h=hk3, h0=hk3_0, o=ok3,
            do=dok3, dht=dhkt3, dg=None,
            B=B, H=H, T=T, K=K, V=M, BT=BT, BK=BK, BV=BLOCK_S_OUT, BC=16, scale=scale
        )
        dq_total = dq_total + dq3
        dk_running = dk_running + dk3
        
        # Center attention backward
        dg_total3 = chunk_global_reversed_cumsum(dg_v3 + dg_k3).to(s3.dtype)
        ds_total3 = dsv3 + dsk3
        
        dk3_from_center, d_center3 = center_att_bwd(
            ds_total3, dg_total3, k3, center3, decay_scale,
            B, H, T, K, BK=BK, BN=BLOCK_S_OUT, BD=BK
        )
        dk_running = dk_running + dk3_from_center
        
        grad_centers[3] = d_center3
        grad_h0_list[6], grad_h0_list[7] = dhk0_3, dhv0_3
        
        # ============ LAYER 2 BACKWARD ============
        dov2 = grad_outputs[6].contiguous()
        dhkt2 = grad_outputs[7]
        dhvt2 = grad_outputs[8]
        
        # MLP backward (k3, v3 来自 layer 2 MLP)
        dv_running, dov_from_v2, d_l2_vup_w, d_l2_vup_b, d_l2_vdown_w, d_l2_vdown_b = fused_residual_mlp_bwd(
            dv_running, v2, ov2, l2_vup_w, l2_vup_b, l2_vdown_w, l2_vdown_b,
            B, H, T, V, BT, BV
        )
        dk_running, dov_from_k2, d_l2_up_w, d_l2_up_b, d_l2_down_w, d_l2_down_b = fused_residual_mlp_bwd(
            dk_running, k2, ov2, l2_up_w, l2_up_b, l2_down_w, l2_down_b,
            B, H, T, K, BT, BK
        )
        dov2 = dov2 + dov_from_v2 + dov_from_k2
        
        # V-path backward
        dqv2_from_v, dsv2, dv2_from_v, dg_v2, dhv0_2 = bwd_v(
            q=qv2, k=s2, v=v2, g=g2_proc, h=hv2, h0=hv2_0, A=Av2,
            do=dov2, dht=dhvt2, dg=None,
            B=B, H=H, T=T, K=M, V=V, BT=BT, BK=BLOCK_S_OUT, BV=BV, BC=16, scale=1.
        )
        dv_running = dv_running + dv2_from_v
        
        # Gating backward: qv2 = A2 * B0_2 * B1_2
        dqv2_total = dqv2_from_v + dqok2  # 包含来自 layer 3 的梯度
        
        # dA2 = dqv2_total * B0_2 * B1_2
        dA2 = dqv2_total * B0_2 * B1_2
        
        # dB0_2 = dqv2_total * A2 * B1_2
        dB0_2 = dqv2_total * A2 * B1_2
        dqok0_2, dw_l2_qokr_w_0, db_l2_qokr_b_0 = linear_gelu_bwd(
            qv0_saved, dB0_2, l2_qokr_w_0, l2_qokr_b_0, B, H, T, BT=BT, BN=BLOCK_S_OUT
        )
        dqok0 = dqok0 + dqok0_2
        
        # dB1_2 = dqv2_total * A2 * B0_2
        dB1_2 = dqv2_total * A2 * B0_2
        dqok1_2, dw_l2_qokr_w_1, db_l2_qokr_b_1 = linear_gelu_bwd(
            qv1_saved, dB1_2, l2_qokr_w_1, l2_qokr_b_1, B, H, T, BT=BT, BN=BLOCK_S_OUT
        )
        dqok1 = dqok1 + dqok1_2
        
        # Current layer gelu_linear backward
        dp2, dw_l2_qokr_w_2, db_l2_qokr_b_2 = gelu_linear_bwd(
            p2, dA2, l2_qokr_w_2, l2_qokr_b_2, B, H, T, BT=BT, BN=BLOCK_S_OUT
        )
        
        # Sigmoid + Linear backward
        dok2, d_l2_proj_w, d_l2_proj_b = sigmoid_linear_bwd(
            ok2, dp2, l2_proj_w, l2_proj_b, B, H, T, BT=BT, BN=BLOCK_S_OUT,
        )
        
        # K-path backward
        dq2, dk2, dsk2, dg_k2, dhk0_2 = bwd_k(
            q=q2, k=k2, v=s2, g=g2_proc, h=hk2, h0=hk2_0, o=ok2,
            do=dok2, dht=dhkt2, dg=None,
            B=B, H=H, T=T, K=K, V=M, BT=BT, BK=BK, BV=BLOCK_S_OUT, BC=16, scale=scale
        )
        dq_total = dq_total + dq2
        dk_running = dk_running + dk2
        
        # Center attention backward
        dg_total2 = chunk_global_reversed_cumsum(dg_v2 + dg_k2).to(s2.dtype)
        ds_total2 = dsv2 + dsk2
        
        dk2_from_center, d_center2 = center_att_bwd(
            ds_total2, dg_total2, k2, center2, decay_scale,
            B, H, T, K, BK=BK, BN=BLOCK_S_OUT, BD=BK
        )
        dk_running = dk_running + dk2_from_center
        
        grad_centers[2] = d_center2
        grad_h0_list[4], grad_h0_list[5] = dhk0_2, dhv0_2
        
        # ============ LAYER 1 BACKWARD ============
        dov1 = grad_outputs[3].contiguous()
        dhkt1 = grad_outputs[4]
        dhvt1 = grad_outputs[5]
        
        # MLP backward
        dv_running, dov_from_v1, d_l1_vup_w, d_l1_vup_b, d_l1_vdown_w, d_l1_vdown_b = fused_residual_mlp_bwd(
            dv_running, v1, ov1, l1_vup_w, l1_vup_b, l1_vdown_w, l1_vdown_b,
            B, H, T, V, BT, BV
        )
        dk_running, dov_from_k1, d_l1_up_w, d_l1_up_b, d_l1_down_w, d_l1_down_b = fused_residual_mlp_bwd(
            dk_running, k1, ov1, l1_up_w, l1_up_b, l1_down_w, l1_down_b,
            B, H, T, K, BT, BK
        )
        dov1 = dov1 + dov_from_v1 + dov_from_k1
        
        # V-path backward
        dqv1_from_v, dsv1, dv1_from_v, dg_v1, dhv0_1 = bwd_v(
            q=qv1, k=s1, v=v1, g=g1_proc, h=hv1, h0=hv1_0, A=Av1,
            do=dov1, dht=dhvt1, dg=None,
            B=B, H=H, T=T, K=M, V=V, BT=BT, BK=BLOCK_S_OUT, BV=BV, BC=16, scale=1.
        )
        dv_running = dv_running + dv1_from_v
        
        # Gating backward: qv1 = A1 * B0_1
        dqv1_total = dqv1_from_v + dqok1  # 包含来自 layer 2,3 的梯度
        
        # dA1 = dqv1_total * B0_1
        dA1 = dqv1_total * B0_1
        
        # dB0_1 = dqv1_total * A1
        dB0_1 = dqv1_total * A1
        dqok0_1, dw_l1_qokr_w_0, db_l1_qokr_b_0 = linear_gelu_bwd(
            qv0_saved, dB0_1, l1_qokr_w_0, l1_qokr_b_0, B, H, T, BT=BT, BN=BLOCK_S_OUT
        )
        dqok0 = dqok0 + dqok0_1
        
        # Current layer gelu_linear backward
        dp1, dw_l1_qokr_w_1, db_l1_qokr_b_1 = gelu_linear_bwd(
            p1, dA1, l1_qokr_w_1, l1_qokr_b_1, B, H, T, BT=BT, BN=BLOCK_S_OUT
        )
        
        # Sigmoid + Linear backward
        dok1, d_l1_proj_w, d_l1_proj_b = sigmoid_linear_bwd(
            ok1, dp1, l1_proj_w, l1_proj_b, B, H, T, BT=BT, BN=BLOCK_S_OUT,
        )
        
        # K-path backward
        dq1, dk1, dsk1, dg_k1, dhk0_1 = bwd_k(
            q=q1, k=k1, v=s1, g=g1_proc, h=hk1, h0=hk1_0, o=ok1,
            do=dok1, dht=dhkt1, dg=None,
            B=B, H=H, T=T, K=K, V=M, BT=BT, BK=BK, BV=BLOCK_S_OUT, BC=16, scale=scale
        )
        dq_total = dq_total + dq1
        dk_running = dk_running + dk1
        
        # Center attention backward
        dg_total1 = chunk_global_reversed_cumsum(dg_v1 + dg_k1).to(s1.dtype)
        ds_total1 = dsv1 + dsk1
        
        dk1_from_center, d_center1 = center_att_bwd(
            ds_total1, dg_total1, k1, center1, decay_scale,
            B, H, T, K, BK=BK, BN=BLOCK_S_OUT, BD=BK
        )
        dk_running = dk_running + dk1_from_center
        
        grad_centers[1] = d_center1
        grad_h0_list[2], grad_h0_list[3] = dhk0_1, dhv0_1
        
        # ============ LAYER 0 BACKWARD ============
        dov0 = grad_outputs[0].contiguous()
        dhkt0 = grad_outputs[1]
        dhvt0 = grad_outputs[2]
        
        # MLP backward
        dv_running, dov_from_v0, d_l0_vup_w, d_l0_vup_b, d_l0_vdown_w, d_l0_vdown_b = fused_residual_mlp_bwd(
            dv_running, v0, ov0, l0_vup_w, l0_vup_b, l0_vdown_w, l0_vdown_b,
            B, H, T, V, BT, BV
        )
        dk_running, dov_from_k0, d_l0_up_w, d_l0_up_b, d_l0_down_w, d_l0_down_b = fused_residual_mlp_bwd(
            dk_running, k0, ov0, l0_up_w, l0_up_b, l0_down_w, l0_down_b,
            B, H, T, K, BT, BK
        )
        dov0 = dov0 + dov_from_v0 + dov_from_k0
        
        # V-path backward
        dqv0_from_v, dsv0, dv0_from_v, dg_v0, dhv0_0 = bwd_v(
            q=qv0, k=s0, v=v0, g=g0_proc, h=hv0, h0=hv0_0, A=Av0,
            do=dov0, dht=dhvt0, dg=None,
            B=B, H=H, T=T, K=M, V=V, BT=BT, BK=BLOCK_S_OUT, BV=BV, BC=16, scale=1.
        )
        dv_running = dv_running + dv0_from_v
        
        # Gating backward: qv0 = A0 (无历史层)
        dqv0_total = dqv0_from_v + dqok0  # 包含来自 layer 1,2,3 的梯度
        
        # dA0 = dqv0_total
        dA0 = dqv0_total
        
        # 无历史层 B 梯度 (layer 0 是第一个层)
        
        # Current layer gelu_linear backward
        dp0, dw_l0_qokr_w_0, db_l0_qokr_b_0 = gelu_linear_bwd(
            p0, dA0, l0_qokr_w_0, l0_qokr_b_0, B, H, T, BT=BT, BN=BLOCK_S_OUT
        )
        
        # Sigmoid + Linear backward
        dok0, d_l0_proj_w, d_l0_proj_b = sigmoid_linear_bwd(
            ok0, dp0, l0_proj_w, l0_proj_b, B, H, T, BT=BT, BN=BLOCK_S_OUT,
        )
        
        # K-path backward
        dq0, dk0, dsk0, dg_k0, dhk0_0 = bwd_k(
            q=q0, k=k0, v=s0, g=g0_proc, h=hk0, h0=hk0_0, o=ok0,
            do=dok0, dht=dhkt0, dg=None,
            B=B, H=H, T=T, K=K, V=M, BT=BT, BK=BK, BV=BLOCK_S_OUT, BC=16, scale=scale
        )
        dq_total = dq_total + dq0
        dk_running = dk_running + dk0
        
        # Center attention backward
        dg_total0 = chunk_global_reversed_cumsum(dg_v0 + dg_k0).to(s0.dtype)
        ds_total0 = dsv0 + dsk0
        
        dk0_from_center, d_center0 = center_att_bwd(
            ds_total0, dg_total0, k0, center0, decay_scale,
            B, H, T, K, BK=BK, BN=BLOCK_S_OUT, BD=BK
        )
        dk_running = dk_running + dk0_from_center
        
        grad_centers[0] = d_center0
        grad_h0_list[0], grad_h0_list[1] = dhk0_0, dhv0_0
        
        grad_h0_list = [None] * 8
        
        # ============ 构建返回元组 (85 个元素) ============
        return (
            # Activations (3)
            dq_total, dk_running, dv_running,
            # Centers (4)
            grad_centers[0], grad_centers[1], grad_centers[2], grad_centers[3],
            # Layer 0 Params (18)
            d_l0_proj_w, d_l0_proj_b,
            d_l0_up_w, d_l0_up_b, d_l0_down_w, d_l0_down_b,
            d_l0_vup_w, d_l0_vup_b, d_l0_vdown_w, d_l0_vdown_b,
            dw_l0_qokr_w_0, db_l0_qokr_b_0,
            dw_l0_qokr_w_0, db_l0_qokr_b_0,
            dw_l0_qokr_w_0, db_l0_qokr_b_0,
            dw_l0_qokr_w_0, db_l0_qokr_b_0,
            # Layer 1 Params (18)
            d_l1_proj_w, d_l1_proj_b,
            d_l1_up_w, d_l1_up_b, d_l1_down_w, d_l1_down_b,
            d_l1_vup_w, d_l1_vup_b, d_l1_vdown_w, d_l1_vdown_b,
            dw_l1_qokr_w_0, db_l1_qokr_b_0,
            dw_l1_qokr_w_1, db_l1_qokr_b_1,
            dw_l1_qokr_w_0, db_l1_qokr_b_0,
            dw_l1_qokr_w_1, db_l1_qokr_b_1,
            # Layer 2 Params (18)
            d_l2_proj_w, d_l2_proj_b,
            d_l2_up_w, d_l2_up_b, d_l2_down_w, d_l2_down_b,
            d_l2_vup_w, d_l2_vup_b, d_l2_vdown_w, d_l2_vdown_b,
            dw_l2_qokr_w_0, db_l2_qokr_b_0,
            dw_l2_qokr_w_1, db_l2_qokr_b_1,
            dw_l2_qokr_w_2, db_l2_qokr_b_2,
            dw_l2_qokr_w_2, db_l2_qokr_b_2,
            # Layer 3 Params (18)
            d_l3_proj_w, d_l3_proj_b,
            d_l2_up_w, d_l2_up_b, d_l2_down_w, d_l2_down_b,
            d_l2_vup_w, d_l2_vup_b, d_l2_vdown_w, d_l2_vdown_b,
            dw_l3_qokr_w_0, db_l3_qokr_b_0,
            dw_l3_qokr_w_1, db_l3_qokr_b_1,
            dw_l3_qokr_w_2, db_l3_qokr_b_2,
            dw_l3_qokr_w_3, db_l3_qokr_b_3,
            # Constants (2)
            None, None,
            # Initial States (8)
            grad_h0_list[0], grad_h0_list[1],
            grad_h0_list[2], grad_h0_list[3],
            grad_h0_list[4], grad_h0_list[5],
            grad_h0_list[6], grad_h0_list[7],
            # Flags (2)
            None, None,
        )

def chunk_rsa_z_nlayer(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    center_list: List[torch.Tensor],
    proj_params: List[dict],
    scale: float,
    decay_scale: float,
    h0_list: Optional[List[torch.Tensor]] = None,
    output_final_state: bool = False,
    checkpoint_level: int = 0
) -> Tuple[torch.Tensor, ...]:
    """
    包装函数：将 List/Dict 参数展平后调用 ChunkRSAFunctionz
    """
    assert len(center_list) == 4, "Currently supports 4 layers"
    assert len(proj_params) == 4, "Currently supports 4 layers"
    
    # 展平参数
    flat_centers = flatten_center_list(center_list)
    flat_params, params_info = flatten_proj_params(proj_params)
    
    if h0_list is None:
        h0_list = [None] * 8
    
    # 调用 (按 forward 签名顺序)
    outputs = ChunkRSAFunctionz.apply(
        # Activations
        q, k, v,
        # Centers
        *flat_centers,
        # Layer 0 Params
        flat_params[0], flat_params[1],   # proj_w, proj_b
        flat_params[2], flat_params[3], flat_params[4], flat_params[5],  # up_w, up_b, down_w, down_b
        flat_params[6], flat_params[7], flat_params[8], flat_params[9],  # vup_w, vup_b, vdown_w, vdown_b
        flat_params[10], flat_params[11],  # qokr_w_0, qokr_b_0
        flat_params[12], flat_params[13],  # qokr_w_1, qokr_b_1
        flat_params[14], flat_params[15],  # qokr_w_2, qokr_b_2
        flat_params[16], flat_params[17],  # qokr_w_3, qokr_b_3
        # Layer 1 Params (18 tensors, index 18-35)
        *flat_params[18:36],
        # Layer 2 Params (18 tensors, index 36-53)
        *flat_params[36:54],
        # Layer 3 Params (18 tensors, index 54-71)
        *flat_params[54:72],
        # Constants
        scale, decay_scale,
        # Initial States
        *h0_list,
        # Flags
        output_final_state, checkpoint_level
    )
    
    return outputs

class ChunkRSAFunctionz2(torch.autograd.Function):
    
    @staticmethod
    @contiguous
    def forward(ctx, q, k, v, center_list, proj_params, scale, decay_scale, 
                h0_list, output_final_state, checkpoint_level):
        """
        注意：center_list 和 proj_params 作为容器传入，不会自动追踪梯度。
        我们需要手动提取其中的 Tensor 并 save_for_backward，以便在 backward 中赋值梯度。
        """
        B, H, T, K = k.shape
        V = v.shape[-1]
        M = center_list[0].shape[-2]
        
        BT, BC = 64, 16
        BK = min(64, triton.next_power_of_2(K))
        BV = min(64, triton.next_power_of_2(V))
        BM = min(64, triton.next_power_of_2(M))
        BLOCK_S_OUT = min(64, triton.next_power_of_2(M))
        
        outputs = []
        saved_tensors_list = []
        k_curr, v_curr = k, v
        qok = []
        
        # === 1. 展平参数以便保存和后续梯度赋值 ===
        # 将 center_list 和 proj_params 展平为纯 Tensor 列表
        flat_centers, centers_spec = pytree.tree_flatten(center_list)
        flat_params, params_spec = pytree.tree_flatten(proj_params)
        
        # 过滤出需要梯度的 Tensor (requires_grad=True)
        # 这一步很重要，只保存需要梯度的参数，避免浪费显存和计算
        centers_requires_grad = [t for t in flat_centers if isinstance(t, torch.Tensor) and t.requires_grad]
        params_requires_grad = [t for t in flat_params if isinstance(t, torch.Tensor) and t.requires_grad]
        
        # 保存结构信息，用于 backward 还原
        ctx.centers_spec = centers_spec
        ctx.params_spec = params_spec
        ctx.num_centers = len(centers_requires_grad)
        ctx.num_params = len(params_requires_grad)

        for layer_idx in range(4):
            hk0, hv0 = h0_list[layer_idx*2], h0_list[layer_idx*2+1]
            params = proj_params[layer_idx]
            center = center_list[layer_idx]
            
            s_curr, g_curr = center_att_fwd(
                k_curr, center, decay_scale,
                B, H, T, K, BK=BK, BN=BK, BD=BK
            )
            
            g_org, g_proc = g_curr, chunk_local_cumsum(g_curr, BT)
            
            # === Chunk GLA K-path ===
            ok, hk, hkt, Ak = fwd_k(
                q=q, k=k_curr, v=s_curr, g=g_proc,
                B=B, H=H, T=T, K=K, V=M, BT=BT, BK=BK, BV=BM, BC=BC,
                h0=hk0, output_final_state=output_final_state, scale=scale
            )
            
            p = sigmoid_linear_fwd(
                ok, params['proj_w'], params['proj_b'],
                B, H, T, BT, BLOCK_S_OUT,
            )
            
            pg = gelu_linear_fwd(p, params[f'qokr_w_{layer_idx}'], params[f'qokr_b_{layer_idx}'])
            for i in range(0, layer_idx):
                qokr_w = params[f'qokr_w_{i}']
                qokr_b = params[f'qokr_b_{i}']
                pg *= linear_gelu_fwd(qok[i], qokr_w, qokr_b)
            qv = pg
            qok.append(qv)
            
            # === Chunk GLA V-path ===
            ov, hv, hvt, Av = fwd_v(
                q=qv, k=s_curr, v=v_curr, g=g_proc,
                B=B, H=H, T=T, K=M, V=V, BT=BT, BK=BM, BV=BV, BC=BC,
                h0=hv0, output_final_state=output_final_state, scale=1.
            )
            
            # === Fused Residual MLP ===
            if layer_idx < 3:
                k_curr = fused_residual_mlp_fwd(
                    k_curr, ov, 
                    params['up_w'], params['up_b'],
                    params['down_w'], params['down_b'],
                    B, H, T, K, BT, BK,
                )
                v_curr = fused_residual_mlp_fwd(
                    v_curr, ov, 
                    params['vup_w'], params['vup_b'],
                    params['vdown_w'], params['vdown_b'],
                    B, H, T, V, BT, BV,
                )
            
            outputs.extend([ov, hkt, hvt])
            
            # 保存每层中间变量
            saved_tensors_list.append({
                'q': q, 'k': k_curr, 'v': v_curr, 's': s_curr, 'g': g_proc,
                'ok': ok, 'p': p, 'ov': ov, 'hk': hk, 'hv': hv, 'Av': Av,
                'hk0': hk0, 'hv0': hv0, 'params': params, 'center': center,
            })

        # === 2. 保存所有需要梯度的 Tensor ===
        # 将中间变量展平
        flat_saved, saved_spec = pytree.tree_flatten(saved_tensors_list)
        
        # 合并所有需要 save_for_backward 的 Tensor
        # 顺序：[saved_intermediates..., centers_requires_grad..., params_requires_grad...]
        all_tensors_to_save = flat_saved + centers_requires_grad + params_requires_grad
        
        ctx.save_for_backward(*all_tensors_to_save)
        
        # 保存元数据
        ctx.checkpoint_level = checkpoint_level
        ctx.scale = scale
        ctx.decay_scale = decay_scale
        ctx.BT, ctx.BV, ctx.BK = BT, BV, BK
        ctx.B, ctx.H, ctx.T, ctx.K, ctx.V, ctx.M = B, H, T, K, V, M
        ctx.BLOCK_S_OUT = BLOCK_S_OUT
        ctx.saved_count = len(flat_saved) # 用于 backward 分割
        
        return tuple(outputs)

    @staticmethod
    @contiguous
    def backward(ctx, *grad_outputs):
        B, H, T, K, V, M = ctx.B, ctx.H, ctx.T, ctx.K, ctx.V, ctx.M
        BT, BK, BV = ctx.BT, ctx.BK, ctx.BV
        
        # === 1. 恢复保存的张量 ===
        all_saved = list(ctx.saved_tensors)
        
        # 分割：中间变量 | Center 参数 | Proj 参数
        saved_intermediates = all_saved[:ctx.saved_count]
        saved_centers = all_saved[ctx.saved_count : ctx.saved_count + ctx.num_centers]
        saved_params = all_saved[ctx.saved_count + ctx.num_centers :]
        
        # 还原中间变量结构 (List[Dict])
        saved_tensors_list = pytree.tree_unflatten(saved_intermediates, ctx.saved_spec)
        
        # 2. 重算 qok 及其前向中间状态 (必须与 forward 一致)
        qok_list = []
        A_list = []
        B_vals_list = [] 
        for layer_idx in range(4):
            t = saved_tensors_list[layer_idx]
            p, params = t['p'], t['params']
            
            A = gelu_linear_fwd(p, params[f'qokr_w_{layer_idx}'], params[f'qokr_b_{layer_idx}'])
            A_list.append(A)
            
            B_vals = []
            pg = A.clone()
            for i in range(layer_idx):
                B_val = linear_gelu_fwd(qok_list[i], params[f'qokr_w_{i}'], params[f'qokr_b_{i}'])
                B_vals.append(B_val)
                pg = pg * B_val
            B_vals_list.append(B_vals)
            qok_list.append(pg)
        
        # 3. 初始化梯度累加器
        dq_total = torch.zeros((B, H, T, K), device=grad_outputs[0].device, dtype=torch.float32)
        dk_running = torch.zeros((B, H, T, K), device=grad_outputs[0].device, dtype=torch.float32)
        dv_running = torch.zeros((B, H, T, V), device=grad_outputs[0].device, dtype=torch.float32)
        dqok_running = [torch.zeros_like(p) for _ in range(4)]
        
        grad_h0_list = [None] * 8 
        
        # 用于收集参数梯度的列表 (顺序必须与 saved_centers/saved_params 一致)
        grad_centers_flat = []
        grad_params_flat = []
        
        # 4. 从最后一层向第一层反向
        for layer_idx in reversed(range(4)):
            t = saved_tensors_list[layer_idx]
            q, k, v, s, g, ok, p, ov, hk, hv, Av, hk0, hv0, params, center = \
                t['q'], t['k'], t['v'], t['s'], t['g'], t['ok'], t['p'], t['ov'], \
                t['hk'], t['hv'], t['Av'], t['hk0'], t['hv0'], t['params'], t['center']
                
            dov = grad_outputs[layer_idx*3]
            dhkt = grad_outputs[layer_idx*3 + 1]
            dhvt = grad_outputs[layer_idx*3 + 2]

            # 4.1 Backward through MLP 
            d_params_mlp = {}
            if layer_idx < 3:
                dv_running, dov_from_v_mlp, d_vup_w, d_vup_b, d_vdown_w, d_vdown_b = fused_residual_mlp_bwd(
                    dv_running, v, ov, params['vup_w'], params['vup_b'], params['vdown_w'], params['vdown_b'],
                    B, H, T, V, BT, BV
                )
                dk_running, dov_from_k_mlp, d_kup_w, d_kup_b, d_kdown_w, d_kdown_b = fused_residual_mlp_bwd(
                    dk_running, k, ov, params['up_w'], params['up_b'], params['down_w'], params['down_b'],
                    B, H, T, K, BT, BK
                )
                dov = dov + dov_from_v_mlp + dov_from_k_mlp
                d_params_mlp = {
                    'vup_w': d_vup_w, 'vup_b': d_vup_b, 'vdown_w': d_vdown_w, 'vdown_b': d_vdown_b,
                    'up_w': d_kup_w, 'up_b': d_kup_b, 'down_w': d_kdown_w, 'down_b': d_kdown_b
                }

            # 4.2 Backward through Chunk GLA V-path
            dqv_from_v, dsv, dv_from_v, dg_v, dhv0 = bwd_v(
                q=qok_list[layer_idx].to(q.dtype), k=s, v=v, g=g, h=hv, h0=hv0, A=Av, 
                do=dov, dht=dhvt, dg=None,
                B=B, H=H, T=T, K=M, V=V, BT=BT, BK=ctx.BLOCK_S_OUT, BV=BV, BC=16, scale=1.
            )
            dv_running += dv_from_v
            
            dqv_total = dqv_from_v + dqok_running[layer_idx]
            
            # 4.3 Backward through Cross-Layer Gating Multiplications
            A = A_list[layer_idx]
            B_vals = B_vals_list[layer_idx]
            d_params_qokr = {}
            
            dA = dqv_total.clone()
            for i in range(layer_idx):
                dA = dA * B_vals[i]
                
            for i in range(layer_idx):
                dB_i = dqv_total * A
                for j in range(layer_idx):
                    if i != j:
                        dB_i = dB_i * B_vals[j]
                
                dqok_i, dw_i, db_i = linear_gelu_bwd(
                    qok_list[i], dB_i, params[f'qokr_w_{i}'], params[f'qokr_b_{i}'],
                    B, H, T, BT=BT, BN=ctx.BLOCK_S_OUT
                )
                dqok_running[i] += dqok_i
                d_params_qokr[f'qokr_w_{i}'] = dw_i
                d_params_qokr[f'qokr_b_{i}'] = db_i
                
            dp, dw_L, db_L = gelu_linear_bwd(
                p, dA, params[f'qokr_w_{layer_idx}'], params[f'qokr_b_{layer_idx}'],
                B, H, T, BT=BT, BN=ctx.BLOCK_S_OUT
            )
            d_params_qokr[f'qokr_w_{layer_idx}'] = dw_L
            d_params_qokr[f'qokr_b_{layer_idx}'] = db_L

            # 4.4 Backward through Sigmoid + Linear
            dok, d_pw, d_pb = sigmoid_linear_bwd(
                ok, dp, params['proj_w'], params['proj_b'],
                B, H, T, BT=BT, BN=ctx.BLOCK_S_OUT,
            )
            
            # 4.5 Backward through Chunk GLA K-path
            dq, dk, dsk, dg_k, dhk0 = bwd_k(
                q=q, k=k, v=s, g=g, h=hk, h0=hk0, o=ok, 
                do=dok, dht=dhkt, dg=None,
                B=B, H=H, T=T, K=K, V=M, BT=BT, BK=BK, BV=ctx.BLOCK_S_OUT, BC=16, scale=ctx.scale
            )
            dq_total += dq
            dk_running += dk
            
            # 4.6 Backward through Gating & Center Attention
            dg_total = chunk_global_reversed_cumsum(dg_v + dg_k).to(s.dtype)
            ds_total = dsv + dsk
            
            dk_from_center, d_center, _ = center_att_bwd(
                ds_total, dg_total, k, center, ctx.decay_scale,
                B, H, T, K, BK=BK, BN=ctx.BLOCK_S_OUT, BD=BK
            )
            dk_running += dk_from_center
            
            # === 5. 收集当前层参数梯度 (扁平化) ===
            # 注意：这里不直接返回，而是收集到 flat 列表中，最后手动赋值
            grad_h0_list[layer_idx*2] = dhk0
            grad_h0_list[layer_idx*2+1] = dhv0
            
            # 构建当前层完整的参数字典梯度
            layer_grad_dict = {
                'proj_w': d_pw, 
                'proj_b': d_pb,
                **d_params_mlp,
                **d_params_qokr
            }
            
            # 将梯度展平，顺序必须与 forward 中的 flat_params 一致
            # 由于 forward 是全局展平 proj_params，我们需要在这里按全局顺序收集
            # 简化处理：我们在循环外统一收集，这里先存到临时列表
            # 为了匹配 saved_params 的顺序，我们需要在循环结束后统一处理
            # 这里采用一种策略：在循环内直接匹配 saved_params 中的 tensor
            pass 
            
            # 临时存储，稍后统一处理
            if not hasattr(ctx, '_layer_grads'):
                ctx._layer_grads = []
            ctx._layer_grads.insert(0, {'center': d_center, 'params': layer_grad_dict})

        # === 6. 将计算好的梯度赋值给 saved_tensors 中的原始参数 ===
        # 这一步替代了 return 梯度，解决了 "not a Variable" 错误
        
        # 6.1 处理 Center 梯度
        # forward 中 saved_centers 是按 tree_flatten(center_list) 顺序保存的
        # 我们需要按相同顺序提取梯度
        all_center_grads = [item['center'] for item in ctx._layer_grads] # [layer3, layer2, layer1, layer0]
        all_center_grads.reverse() # 变成 [layer0, layer1, layer2, layer3] 以匹配 forward
        
        # 展平梯度列表以匹配 saved_centers
        flat_grad_centers, _ = pytree.tree_flatten(all_center_grads)
        
        # 赋值梯度
        for tensor, grad in zip(saved_centers, flat_grad_centers):
            if tensor.requires_grad and grad is not None:
                tensor.grad = grad if tensor.grad is None else tensor.grad + grad

        # 6.2 处理 Proj 参数梯度
        # forward 中 saved_params 是按 tree_flatten(proj_params) 顺序保存的
        # 我们需要重建全局的 proj_params 梯度结构
        all_param_grads = [item['params'] for item in ctx._layer_grads] # [layer0, layer1, layer2, layer3]
        
        # 展平梯度
        flat_grad_params, _ = pytree.tree_flatten(all_param_grads)
        
        # 赋值梯度
        for tensor, grad in zip(saved_params, flat_grad_params):
            if tensor.requires_grad and grad is not None:
                tensor.grad = grad if tensor.grad is None else tensor.grad + grad

        # === 7. 返回梯度元组 ===
        # 关键修复：对于非 Tensor 输入 (List/Dict)，必须返回 None
        # 位置：0=q, 1=k, 2=v, 3=center_list, 4=proj_params, 5=scale, 6=decay_scale, 7=h0_list, 8=..., 9=...
        return (
            dq_total,          # 0: q (Tensor)
            dk_running,        # 1: k (Tensor)
            dv_running,        # 2: v (Tensor)
            None,              # 3: center_list (List -> None, grads assigned manually)
            None,              # 4: proj_params (Dict -> None, grads assigned manually)
            None,              # 5: scale
            None,              # 6: decay_scale
            None,              # 7: h0_list (List -> None, usually states don't need grad or handled similarly)
            None,              # 8: output_final_state
            None               # 9: checkpoint_level
        )



import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Optional, Tuple
# 假设以下算子已按您提供的签名导入
# from sigmoid_linear import sigmoid_linear_fwd, sigmoid_linear_bwd
# from mlpgelu import fused_residual_mlp_fwd, fused_residual_mlp_bwd
# from ckgated_logsigmoid import center_att_fwd, center_att_bwd
# from qok_cumprod import linear_gelu_fwd, linear_gelu_bwd, gelu_linear_fwd, gelu_linear_bwd

class ChunkRSAFunctions(torch.autograd.Function):
    
    @staticmethod
    @contiguous
    def forward(ctx, q, k, v, center_list, proj_params, scale, decay_scale, 
                h0_list, output_final_state, checkpoint_level):
        """
        proj_params: dict {layer_idx: {'proj_w': [S_in,S_out], 'proj_b': [S_out],
                                       'qokr_w_[0...layer_idx]': [S_out_[0...layer_idx],S_out_layer_idx], 'qokr_b': [S_out],
                                       'up_w': [D,HIDDEN], 'up_b': [HIDDEN],
                                       'down_w': [HIDDEN,D], 'down_b': [D],
                                       'vup_w': ..., 'vup_b': ..., 'vdown_w': ..., 'vdown_b': ...}}
        """
        B, H, T, K = k.shape
        V = v.shape[-1]
        M = center_list[0].shape[-2]  # S dimension
        
        BT, BC = 64, 16
        BK = min(64, triton.next_power_of_2(K))
        BV = min(64, triton.next_power_of_2(V))
        BM = min(64, triton.next_power_of_2(M))
        BLOCK_S_IN = min(64, triton.next_power_of_2(M))
        BLOCK_S_OUT = min(64, triton.next_power_of_2(M))  # Assume S_out = S_in for now
        BLOCK_D = min(64, triton.next_power_of_2(K))
        BLOCK_HIDDEN = min(128, triton.next_power_of_2(2*K))  # Assume HIDDEN = 2*D
        
        outputs = []
        out_test = []
        saved_tensors = []
        k_curr, v_curr = k, v
        qok=[]
        for layer_idx in range(4):
            hk0, hv0 = h0_list[layer_idx*2], h0_list[layer_idx*2+1]
            params = proj_params[layer_idx]
            center = center_list[layer_idx]
            s_curr, g_curr = center_att_fwd(
                k_curr, center, decay_scale,
                B, H, T, K,
                # h_c, N,
                BK=BK, BN=BK, BD=BK
            )
            
            # Process gating
            # g_proc = chunk_local_cumsum(g_curr, BT) if g_curr is not None else None
            g_org, g_proc = g_curr, chunk_local_cumsum(g_curr, BT)
            
            # === Chunk GLA K-path ===
            ok, hk, hkt, Ak = fwd_k(
                q=q, k=k_curr, v=s_curr, g=g_proc,
                # q=q, k=k_curr, v=k_curr, g=g_proc,
                B=B, H=H, T=T, K=K, V=M, BT=BT, BK=BK, BV=BM, BC=BC,
                h0=hk0, output_final_state=output_final_state, scale=scale
            )
            # Already in correct dtype
            p = sigmoid_linear_fwd(
                ok, params['proj_w'], params['proj_b'],
                B, H, T,
                # S_IN=M,S_OUT=M,
                BT, BLOCK_S_OUT,
            )
            # qv = p
            pg = gelu_linear_fwd(p, params[f'qokr_w_{layer_idx}'], params[f'qokr_b_{layer_idx}'])
            # pg = linear_gelu_fwd(p, params[f'qok_w'], params[f'qok_b'])
            for i in range(0, layer_idx ):
                qokr_w = params[f'qokr_w_{i}']
                qokr_b = params[f'qokr_b_{i}']
                pg *= linear_gelu_fwd(qok[i], qokr_w, qokr_b)
            qv = pg
            qok.append(qv)
            # === Chunk GLA V-path ===
            ov, hv, hvt, Av = fwd_v(
                q=qv, k=s_curr, v=v_curr, g=g_proc,
                # q=qv, k=k_curr, v=v_curr, g=g_proc,
                B=B, H=H, T=T, K=M, V=V, BT=BT, BK=BM, BV=BV, BC=BC,
                h0=hv0, output_final_state=output_final_state, scale=1.
            )
            
            # === Fused Residual MLP (if not last layer) ===
            if layer_idx < 3:

                # Grid for MLP kernel

                k_curr = fused_residual_mlp_fwd(
                    k_curr, ov, 
                    params['up_w'], params['up_b'],
                    params['down_w'], params['down_b'],
                    B, H, T, K,
                    # HIDDEN,
                    BT, BK,
                )
                
                v_curr = fused_residual_mlp_fwd(
                    v_curr, ov, 
                    params['vup_w'], params['vup_b'],
                    params['vdown_w'], params['vdown_b'],
                    B, H, T, V,
                    # HIDDEN,
                    BT, BV,
                )
            
            # Save for backward
            outputs.extend([ov, hkt, hvt])
            # out_test.append(ov)
            saved_tensors.append({
                'q': q, 'k': k_curr, 'v': v_curr, 's': s_curr, 'g': g_proc,
                'ok': ok, 'p': p, 'ov': ov, 'hk': hk, 'hv': hv, 'Av': Av,
                'hk0': hk0, 'hv0': hv0, 'params': params, 'center': center,
            })
        
        # Checkpointing
        if checkpoint_level >= 1:
            for t in saved_tensors:
                t['g'] = g_org  # Will recompute
        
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
        return tuple(outputs),out_test
    
    @staticmethod
    @contiguous
    def backward(ctx, *grad_outputs):
        B, H, T, K, V, M = ctx.B, ctx.H, ctx.T, ctx.K, ctx.V, ctx.M
        BT, BK, BV = ctx.BT, ctx.BK, ctx.BV
        
        # 1. 恢复保存的张量
        # 这里的恢复逻辑需要与 forward 中的 ctx.save_for_backward 严格对应
        all_saved = list(ctx.saved_tensors)
        layer_tensors = []
        
        # 每个 layer 存储了多个张量，我们需要根据 forward 的存储顺序进行逆序切片
        # 假设每个 layer 存储了 14 个变量 (q, k, v, s, g, ok, p, ov, hk, hv, Av, hk0, hv0, params)
        # 注意：params 内部包含多个 weight/bias，需要特殊处理
        
        # 为了简化演示，假设我们已经重构了 layer_tensors 列表
        # 实际开发中建议在 save_for_backward 时将各层张量打平存储
        # 这里我们手动处理指针回溯
        ptr = len(all_saved)
        
        # 初始化全局输入梯度
        dq_total = torch.zeros((B, H, T, K), device=grad_outputs[0].device, dtype=torch.float32)
        dk_running = torch.zeros((B, H, T, K), device=grad_outputs[0].device, dtype=torch.float32)
        dv_running = torch.zeros((B, H, T, V), device=grad_outputs[0].device, dtype=torch.float32)
        
        # 初始化参数梯度
        grad_center_list = [None] * 4
        grad_proj_params = [] # 存储每层的 grad_dict
        grad_h0_list = [None] * 8 # 每层 2 个 h0

        # 从最后一层向第一层反向
        for layer_idx in reversed(range(4)):
            # --- 弹出当前层的 saved tensors ---
            # (此处逻辑需根据实际 save_for_backward 的顺序补全)
            # 假设我们通过某种方式拿到了当前层的 t 字典
            t = (all_saved[layer_idx]) 
            
            q, k, v, s, g, ok, p, ov, hk, hv, Av, hk0, hv0, params, center = \
                t['q'], t['k'], t['v'], t['s'], t['g'], t['ok'], t['p'], t['ov'], \
                t['hk'], t['hv'], t['Av'], t['hk0'], t['hv0'], t['params'], t['center']
                
            # 取得当前层的输出梯度
            dov = grad_outputs[layer_idx*3]
            dhkt = grad_outputs[layer_idx*3 + 1]
            dhvt = grad_outputs[layer_idx*3 + 2]

            # 2. Backward through MLP (只有前 3 层有 MLP)
            d_params_mlp = {}
            if layer_idx < 3:
                # v-path MLP backward
                dv_running, dov_from_v_mlp, d_vup_w, d_vup_b, d_vdown_w, d_vdown_b = fused_residual_mlp_bwd(
                    dv_running, v, ov, params['vup_w'], params['vup_b'], params['vdown_w'], params['vdown_b'],
                    B, H, T, V, BT, BV
                )
                # k-path MLP backward
                dk_running, dov_from_k_mlp, d_kup_w, d_kup_b, d_kdown_w, d_kdown_b = fused_residual_mlp_bwd(
                    dk_running, k, ov, params['up_w'], params['up_b'], params['down_w'], params['down_b'],
                    B, H, T, K, BT, BK
                )
                dov = dov + dov_from_v_mlp + dov_from_k_mlp
                d_params_mlp = {
                    'vup_w': d_vup_w, 'vup_b': d_vup_b, 'vdown_w': d_vdown_w, 'vdown_b': d_vdown_b,
                    'up_w': d_kup_w, 'up_b': d_kup_b, 'down_w': d_kdown_w, 'down_b': d_kdown_b
                }

            # 3. Backward through Chunk GLA V-path
            # dqv: [B, H, T, M], dsv: [B, H, T, M], dv: [B, H, T, V]
            dqv, dsv, dv, dg_v, dhv0 = bwd_v(
                q=p.to(q.dtype), k=s, v=v, g=g, h=hv, h0=hv0, A=Av, do=dov, dht=dhvt, dg=None,
                B=B, H=H, T=T, K=M, V=V, BT=BT, BK=ctx.BLOCK_S_OUT, BV=BV, BC=16, scale=1.
            )
            dv_running += dv # 累加来自 V-path 的梯度到原输入 v
            
            # 4. Backward through Sigmoid + Linear
            # dok: [B, H, T, M], d_pw: [M, M], d_pb: [M]
            dok, d_pw, d_pb = sigmoid_linear_bwd(
                ok, dqv, params['proj_w'], params['proj_b'],
                B, H, T, BT=BT, BN=ctx.BLOCK_S_OUT,
            )
            
            # 5. Backward through Chunk GLA K-path
            # dq: [B, H, T, K], dk: [B, H, T, K], dsk: [B, H, T, M]
            dq, dk, dsk, dg_k, dhk0 = bwd_k(
                q=q, k=k, v=s, g=g, h=hk, h0=hk0, o=ok, do=dok, dht=dhkt, dg=None,
                B=B, H=H, T=T, K=K, V=M, BT=BT, BK=BK, BV=ctx.BLOCK_S_OUT, BC=16, scale=ctx.scale
            )
            dq_total += dq
            dk_running += dk
            
            # 6. Backward through Gating (Cumulative Sum)
            dg_total = chunk_global_reversed_cumsum(dg_v + dg_k).to(s.dtype)
            
            # 7. Backward through Center Attention
            # 这一步得到对原始 k 的梯度和对 center 的梯度
            ds_total = dsv + dsk
            dk_from_center, d_center = center_att_bwd(
                ds_total, dg_total, k, center, ctx.decay_scale,
                B, H, T, K, BK=BK, BN=BK, BD=BK
            )
            dk_running += dk_from_center
            grad_center_list[layer_idx] = d_center

            # 8. 收集参数梯度
            grad_h0_list[layer_idx*2] = dhk0
            grad_h0_list[layer_idx*2+1] = dhv0
            
            layer_grad_dict = {
                'proj_w': d_pw, 'proj_b': d_pb,
                **d_params_mlp
            }
            grad_proj_params.insert(0, layer_grad_dict)

        # 按照 forward 的输入顺序返回
        # forward: (q, k, v, center_list, proj_params, scale, decay_scale, h0_list, ...)
        return (
            dq_total, dk_running, dv_running, 
            grad_center_list, grad_proj_params, 
            None, None, # scale, decay_scale
            grad_h0_list, 
            None, None # output_final_state, checkpoint_level
        )