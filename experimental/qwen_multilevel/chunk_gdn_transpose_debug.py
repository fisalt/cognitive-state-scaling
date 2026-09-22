"""Chunk-parallel transposed-state and vector-gated DeltaNet operators.

The internal state is H[K,V].  Standard GDN applies a scalar/key-side decay;
this operator applies a vector decay to the V (slot) columns instead:

    Hbar_t = H_{t-1} diag(exp(g_t))
    H_t = Hbar_t + beta_t k_t (v_t - k_t^T Hbar_t)^T
    o_t = scale q_t^T H_t

``chunk_gdn_transpose_g`` deliberately follows this transposed/value-state
path even though its gate is scalar.  It is not an alias of native GDN.

``chunk_gdn_vector`` is the complementary operator whose vector gate follows
the key/state-row axis.  Both operators are exact chunkwise recurrences.
"""

from typing import Optional

import torch

from fla.modules.l2norm import l2norm_bwd, l2norm_fwd
from fla.ops.common.chunk_o import chunk_bwd_dqkwg, chunk_bwd_dv_local, chunk_fwd_o
from fla.ops.delta_rule.wy_fast import (
    prepare_wy_repr_bwd,
    prepare_wy_repr_fwd,
    recompute_w_u_fwd,
)
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from fla.ops.generalized_delta_rule import chunk_dplr_delta_rule
from fla.ops.utils import chunk_local_cumsum
from fla.utils import autocast_custom_bwd, autocast_custom_fwd, input_guard

from chunk_gdn_value_h import (
    chunk_gated_delta_rule_bwd_dhu as chunk_value_gdn_bwd_dhu,
    chunk_gated_delta_rule_fwd_h as chunk_value_gdn_fwd_h,
)


def _torch_smooth_l2norm(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.square().sum(dim=-1, keepdim=True) + 1e-6)


def torch_gdn_transpose_g(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                          g: torch.Tensor, beta: torch.Tensor, *,
                          initial_state: Optional[torch.Tensor] = None,
                          scale: Optional[float] = None,
                          output_final_state: bool = False,
                          use_qk_l2norm: bool = True):
    """Differentiable Torch reference for scalar gate ``g[B,T,H]``."""
    if g.shape != q.shape[:3]:
        raise ValueError("scalar g must have shape [B,T,H]")
    if scale is None:
        scale = k.shape[-1] ** -0.5
    qf = _torch_smooth_l2norm(q) if use_qk_l2norm else q.float()
    kf = _torch_smooth_l2norm(k) if use_qk_l2norm else k.float()
    # Keep the reference in the external RSA layout S[V,K].  Thus the scalar
    # gate is visibly applied to the transposed slot/value state, rather than
    # being hidden in native GDN's internal H[K,V] implementation.
    if initial_state is None:
        s = qf.new_zeros(q.shape[0], q.shape[2], v.shape[-1], q.shape[3])
    else:
        s = initial_state.float().transpose(-1, -2)
    outputs = []
    for t in range(q.shape[1]):
        s_bar = s * g[:, t].float().exp()[..., None, None]
        prediction = torch.einsum("bhvk,bhk->bhv", s_bar, kf[:, t])
        residual = v[:, t].float() - prediction
        s = s_bar + beta[:, t].float()[..., None, None] * torch.einsum(
            "bhv,bhk->bhvk", residual, kf[:, t])
        outputs.append(float(scale) * torch.einsum("bhvk,bhk->bhv", s, qf[:, t]))
    o = torch.stack(outputs, dim=1).to(v.dtype)
    return o, s.transpose(-1, -2) if output_final_state else None


def torch_gdn_transpose(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                        g: torch.Tensor, beta: torch.Tensor, *,
                        initial_state: Optional[torch.Tensor] = None,
                        scale: Optional[float] = None,
                        output_final_state: bool = False,
                        use_qk_l2norm: bool = True):
    """Differentiable Torch reference for value-axis gate ``g[B,T,H,V]``."""
    if g.shape != v.shape:
        raise ValueError("vector g must have the same [B,T,H,V] shape as v")
    if scale is None:
        scale = k.shape[-1] ** -0.5
    qf = _torch_smooth_l2norm(q) if use_qk_l2norm else q.float()
    kf = _torch_smooth_l2norm(k) if use_qk_l2norm else k.float()
    if initial_state is None:
        s = qf.new_zeros(q.shape[0], q.shape[2], v.shape[-1], q.shape[3])
    else:
        s = initial_state.float().transpose(-1, -2)
    outputs = []
    for t in range(q.shape[1]):
        s_bar = s * g[:, t].float().exp().unsqueeze(-1)
        prediction = torch.einsum("bhvk,bhk->bhv", s_bar, kf[:, t])
        residual = v[:, t].float() - prediction
        s = s_bar + beta[:, t].float()[..., None, None] * torch.einsum(
            "bhv,bhk->bhvk", residual, kf[:, t])
        outputs.append(float(scale) * torch.einsum("bhvk,bhk->bhv", s, qf[:, t]))
    o = torch.stack(outputs, dim=1).to(v.dtype)
    return o, s.transpose(-1, -2) if output_final_state else None


def torch_gdn_vector(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                     g: torch.Tensor, beta: torch.Tensor, *,
                     initial_state: Optional[torch.Tensor] = None,
                     scale: Optional[float] = None,
                     output_final_state: bool = False,
                     use_qk_l2norm: bool = True):
    """Torch reference for a key-axis vector gate ``g[B,T,H,K]``."""
    if g.shape != k.shape:
        raise ValueError("key vector g must have the same [B,T,H,K] shape as k")
    if scale is None:
        scale = k.shape[-1] ** -0.5
    qf = _torch_smooth_l2norm(q) if use_qk_l2norm else q.float()
    kf = _torch_smooth_l2norm(k) if use_qk_l2norm else k.float()
    if initial_state is None:
        h = qf.new_zeros(q.shape[0], q.shape[2], q.shape[3], v.shape[-1])
    else:
        h = initial_state.float()
    outputs = []
    for t in range(q.shape[1]):
        h_bar = h * g[:, t].float().exp().unsqueeze(-1)
        prediction = torch.einsum("bhk,bhkv->bhv", kf[:, t], h_bar)
        residual = v[:, t].float() - prediction
        h = h_bar + beta[:, t].float()[..., None, None] * torch.einsum(
            "bhk,bhv->bhkv", kf[:, t], residual)
        outputs.append(float(scale) * torch.einsum("bhk,bhkv->bhv", qf[:, t], h))
    o = torch.stack(outputs, dim=1).to(v.dtype)
    return o, h if output_final_state else None


class ChunkGDNTransposeFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(ctx, q, k, v, g, beta, scale, initial_state,
                output_final_state, use_qk_l2norm_in_kernel=True):
        if use_qk_l2norm_in_kernel:
            q, q_rstd = l2norm_fwd(q)
            k, k_rstd = l2norm_fwd(k)
        else:
            q_rstd = k_rstd = None

        # G is local to each WY chunk.  The transformed state Z=H*exp(-G)
        # follows an ordinary ungated Delta rule inside that chunk.
        G = chunk_local_cumsum(g, chunk_size=64)
        eG = G.exp()
        v_scaled = (v.float() / eG).to(v.dtype)
        w, u, A = prepare_wy_repr_fwd(k=k, v=v_scaled, beta=beta, cu_seqlens=None)
        h, v_new, final_state = chunk_value_gdn_fwd_h(
            k=k, w=w, u=u, g=None, gk=None, gv=G, gvs=None,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=None,
        )
        o_scaled = chunk_fwd_o(q=q, k=k, v=v_new, h=h, g=None,
                               scale=scale, cu_seqlens=None)
        o = (o_scaled.float() * eG).to(q.dtype)

        h0_saved = initial_state
        if h0_saved is None:
            h0_saved = q.new_empty(0)
        ctx.save_for_backward(q, q_rstd, k, k_rstd, v, G, beta, A,
                              h0_saved, o)
        ctx.has_h0 = initial_state is not None
        ctx.scale = scale
        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        return o, final_state if output_final_state else None

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, do, dht):
        q, q_rstd, k, k_rstd, v, G, beta, A, h0_saved, o = ctx.saved_tensors
        h0 = h0_saved if ctx.has_h0 else None
        eG = G.exp()
        v_scaled = (v.float() / eG).to(v.dtype)
        do_scaled = (do.float() * eG).to(do.dtype)

        w, u = recompute_w_u_fwd(k=k, v=v_scaled, beta=beta, A=A,
                                 cu_seqlens=None)
        h, v_new, final_state = chunk_value_gdn_fwd_h(
            k=k, w=w, u=u, g=None, gk=None, gv=G, gvs=None,
            initial_state=h0, output_final_state=True, cu_seqlens=None,
        )
        du_local = chunk_bwd_dv_local(q=q, k=k, do=do_scaled, g=None,
                                      scale=ctx.scale, cu_seqlens=None)
        dh, dh0, du, dG_boundary, _ = chunk_value_gdn_bwd_dhu(
            q=q, k=k, w=w, g=None, gv=G, gvs=None, h=h, ht=final_state,
            h0=h0, dht=dht, do=do_scaled, dv=du_local,
            scale=ctx.scale, cu_seqlens=None,
        )
        dq, dk, dw, _ = chunk_bwd_dqkwg(
            q=q, k=k, v=v_new, h=h, w=w, dv=du,
            do=do_scaled, dh=dh, g=None, scale=ctx.scale,
            cu_seqlens=None,
        )
        dk2, dv_scaled, dbeta = prepare_wy_repr_bwd(
            k=k, v=v_scaled, beta=beta, A=A, dw=dw, du=du,
            cu_seqlens=None,
        )
        dk.add_(dk2)

        # Chain rule through o=o_scaled*exp(G) and v_scaled=v*exp(-G).
        dG = dG_boundary + do.float() * o.float()
        dG.add_(-dv_scaled.float() * v_scaled.float())
        dg = chunk_local_cumsum(dG, chunk_size=64, reverse=True).to(G.dtype)
        dv = (dv_scaled.float() / eG).to(v.dtype)

        if ctx.use_qk_l2norm_in_kernel:
            dq = l2norm_bwd(q, q_rstd, dq)
            dk = l2norm_bwd(k, k_rstd, dk)
        return (dq.to(q.dtype), dk.to(k.dtype), dv, dg, dbeta.to(beta.dtype),
                None, None if h0 is None else dh0.to(h0.dtype), None, None)


class ChunkGDNTransposeScalarFunction(torch.autograd.Function):
    """Scalar gate implemented on the transposed value/slot WY path."""

    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(ctx, q, k, v, g, beta, scale, initial_state,
                output_final_state, use_qk_l2norm_in_kernel=True):
        if use_qk_l2norm_in_kernel:
            q, q_rstd = l2norm_fwd(q)
            k, k_rstd = l2norm_fwd(k)
        else:
            q_rstd = k_rstd = q.new_empty(0)

        # This is the scalar specialization of the value/slot transform:
        # Z_t = H_t exp(-G_t), G_t=sum_chunk(g_t).  Preparing WY from
        # v*exp(-G) makes the decay follow the transposed state route.
        G = chunk_local_cumsum(g, chunk_size=64)
        eG = G.exp().unsqueeze(-1)
        v_scaled = (v.float() / eG).to(v.dtype)
        w, u, A = prepare_wy_repr_fwd(k=k, v=v_scaled, beta=beta,
                                      cu_seqlens=None)
        h, v_new, final_state = chunk_value_gdn_fwd_h(
            k=k, w=w, u=u, g=None, gk=None, gv=None, gvs=G,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=None,
        )
        o_scaled = chunk_fwd_o(q=q, k=k, v=v_new, h=h, g=None,
                               scale=scale, cu_seqlens=None)
        o = (o_scaled.float() * eG).to(q.dtype)

        h0_saved = initial_state if initial_state is not None else q.new_empty(0)
        ctx.save_for_backward(q, q_rstd, k, k_rstd, v, G, beta, A,
                              h0_saved, o)
        ctx.has_h0 = initial_state is not None
        ctx.scale = scale
        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        return o, final_state if output_final_state else None

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, do, dht):
        q, q_rstd, k, k_rstd, v, G, beta, A, h0_saved, o = ctx.saved_tensors
        h0 = h0_saved if ctx.has_h0 else None
        eG = G.exp().unsqueeze(-1)
        v_scaled = (v.float() / eG).to(v.dtype)
        do_scaled = (do.float() * eG).to(do.dtype)

        w, u = recompute_w_u_fwd(k=k, v=v_scaled, beta=beta, A=A,
                                 cu_seqlens=None)
        h, v_new, final_state = chunk_value_gdn_fwd_h(
            k=k, w=w, u=u, g=None, gk=None, gv=None, gvs=G,
            initial_state=h0, output_final_state=True, cu_seqlens=None,
        )
        du_local = chunk_bwd_dv_local(q=q, k=k, do=do_scaled, g=None,
                                      scale=ctx.scale, cu_seqlens=None)
        dh, dh0, du, _, dG_boundary = chunk_value_gdn_bwd_dhu(
            q=q, k=k, w=w, g=None, gv=None, gvs=G, h=h,
            ht=final_state, h0=h0, dht=dht, do=do_scaled, dv=du_local,
            scale=ctx.scale, cu_seqlens=None,
        )
        dq, dk, dw, _ = chunk_bwd_dqkwg(
            q=q, k=k, v=v_new, h=h, w=w, dv=du,
            do=do_scaled, dh=dh, g=None, scale=ctx.scale,
            cu_seqlens=None,
        )
        dk2, dv_scaled, dbeta = prepare_wy_repr_bwd(
            k=k, v=v_scaled, beta=beta, A=A, dw=dw, du=du,
            cu_seqlens=None,
        )
        dk.add_(dk2)

        # Three paths reach the local cumulative scalar gate: transformed
        # chunk boundaries, output rescaling and v pre-scaling.
        dG = dG_boundary
        dG = dG + (do.float() * o.float()).sum(dim=-1)
        dG = dG - (dv_scaled.float() * v_scaled.float()).sum(dim=-1)
        dg = chunk_local_cumsum(dG, chunk_size=64, reverse=True).to(G.dtype)
        print("DEBUG_SCALAR_GATE", float(dG_boundary.norm()),
              float((do.float() * o.float()).sum(dim=-1).norm()),
              float((dv_scaled.float() * v_scaled.float()).sum(dim=-1).norm()),
              float(dg.norm()))
        dv = (dv_scaled.float() / eG).to(v.dtype)

        if ctx.use_qk_l2norm_in_kernel:
            dq = l2norm_bwd(q, q_rstd, dq)
            dk = l2norm_bwd(k, k_rstd, dk)
        return (dq.to(q.dtype), dk.to(k.dtype), dv, dg,
                dbeta.to(beta.dtype), None,
                None if h0 is None else dh0.to(h0.dtype), None, None)


@torch.compiler.disable
def chunk_gdn_transpose(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                        g: torch.Tensor, beta: torch.Tensor, *,
                        initial_state: Optional[torch.Tensor] = None,
                        scale: Optional[float] = None,
                        output_final_state: bool = False,
                        use_qk_l2norm_in_kernel: bool = True):
    """Value/slot-axis vector-gated DeltaNet, inputs in [B,T,H,D]."""
    if q.shape != k.shape:
        raise ValueError("q and k must have identical shapes")
    if beta.shape != q.shape[:3]:
        raise ValueError("beta must have shape [B,T,H]")
    if scale is None:
        scale = k.shape[-1] ** -0.5
    if g.shape != v.shape:
        raise ValueError("vector g must have the same [B,T,H,V] shape as v")
    return ChunkGDNTransposeFunction.apply(
        q, k, v, g, beta, float(scale), initial_state,
        output_final_state, use_qk_l2norm_in_kernel,
    )


@torch.compiler.disable
def chunk_gdn_transpose_g(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                          g: torch.Tensor, beta: torch.Tensor, *,
                          initial_state: Optional[torch.Tensor] = None,
                          scale: Optional[float] = None,
                          output_final_state: bool = False,
                          use_qk_l2norm_in_kernel: bool = True):
    """Scalar ``[B,T,H]`` gate on the transposed value/slot state path."""
    if q.shape != k.shape:
        raise ValueError("q and k must have identical shapes")
    if g.shape != q.shape[:3] or beta.shape != q.shape[:3]:
        raise ValueError("g and beta must have shape [B,T,H]")
    if scale is None:
        scale = k.shape[-1] ** -0.5
    return ChunkGDNTransposeScalarFunction.apply(
        q, k, v, g, beta, float(scale), initial_state,
        output_final_state, use_qk_l2norm_in_kernel,
    )


@torch.compiler.disable
def chunk_gdn_vector(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                     g: torch.Tensor, beta: torch.Tensor, *,
                     initial_state: Optional[torch.Tensor] = None,
                     scale: Optional[float] = None,
                     output_final_state: bool = False,
                     use_qk_l2norm_in_kernel: bool = True):
    """Exact chunkwise GDN with vector gate on the key/state-row axis.

    The generalized DPLR update uses ``a=Dk``, ``b=-beta*k`` and
    ``write_key=beta*k``, hence it evaluates
    ``H_t=(I-beta*k*k^T)D_t H_{t-1}+beta*k*v^T`` exactly.
    """
    if q.shape != k.shape or g.shape != k.shape:
        raise ValueError("q, k and key vector g must share [B,T,H,K]")
    if beta.shape != q.shape[:3]:
        raise ValueError("beta must have shape [B,T,H]")
    if scale is None:
        scale = k.shape[-1] ** -0.5
    if use_qk_l2norm_in_kernel:
        qn = _torch_smooth_l2norm(q).to(q.dtype)
        kn = _torch_smooth_l2norm(k).to(k.dtype)
    else:
        qn, kn = q, k
    decay = g.float().exp().to(kn.dtype)
    beta_v = beta[..., None].to(kn.dtype)
    a = decay * kn
    b = -beta_v * kn
    write_key = beta_v * kn
    return chunk_dplr_delta_rule(
        qn, write_key, v, a, b, g, scale=float(scale),
        initial_state=initial_state,
        output_final_state=output_final_state,
    )


# Native scalar/key-state GDN remains available under an unambiguous name.
chunk_gdn_key = chunk_gated_delta_rule


__all__ = [
    "chunk_gdn_transpose", "chunk_gdn_transpose_g", "chunk_gdn_vector",
    "chunk_gdn_key", "torch_gdn_transpose", "torch_gdn_transpose_g",
    "torch_gdn_vector",
]
