"""Vector-gated non-square DeltaNet Triton kernels.

``chunk_gdn_transpose`` applies a slot gate to the value/column axis of a
state H[K,S]. ``chunk_gdn_key`` applies the same slot gate to the key/row axis
of H[S,V]. Together they implement

    r = GDN_value_gate(q, k, slot)
    o = GDN_key_gate(r, slot, v)

without confusing H with its external RSA transpose.
"""

from typing import Optional

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from fla.ops.generalized_delta_rule import chunk_dplr_delta_rule


@triton.jit
def _l2_normalize(x, mask):
    norm2 = tl.sum(tl.where(mask, x * x, 0.0), axis=0)
    return x * tl.rsqrt(norm2 + 1e-6)


@triton.jit(do_not_specialize=["T"])
def _vector_gdn_fwd_kernel(
    q, k, v, g, beta, h0, o, hs,
    T, H: tl.constexpr, BH: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    BK: tl.constexpr, BV: tl.constexpr,
    CHUNK: tl.constexpr,
    GATE_ON_VALUE: tl.constexpr, HAS_H0: tl.constexpr,
    SCALE: tl.constexpr,
):
    i_v = tl.program_id(0)
    i_bh = tl.program_id(1)
    i_b = i_bh // H
    i_h = i_bh - i_b * H
    off_k = tl.arange(0, BK)
    off_v = i_v * BV + tl.arange(0, BV)
    mask_k = off_k < K
    mask_v = off_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]

    h = tl.zeros((BK, BV), tl.float32)
    if HAS_H0:
        p_h0 = h0 + i_bh * K * V + off_k[:, None] * V + off_v[None, :]
        h += tl.load(p_h0, mask=mask_h, other=0.0).to(tl.float32)

    # Exact state checkpoint at the beginning of each chunk.  Backward resets
    # reconstruction here, so inverse decay never spans the full sequence.
    p_hs0 = hs + i_bh * K * V + off_k[:, None] * V + off_v[None, :]
    tl.store(p_hs0, h, mask=mask_h)

    base_q = q + (i_b * T * H + i_h) * K
    base_k = k + (i_b * T * H + i_h) * K
    base_v = v + (i_b * T * H + i_h) * V
    base_o = o + (i_b * T * H + i_h) * V
    base_beta = beta + i_b * T * H + i_h

    # T is deliberately a runtime value.  Marking it constexpr would unroll an
    # 8k-token recurrence into the generated program and make compilation huge.
    for t in range(0, T):
        stride_qk = t * H * K
        stride_v = t * H * V
        q_t = tl.load(base_q + stride_qk + off_k, mask=mask_k, other=0.0).to(tl.float32)
        k_t = tl.load(base_k + stride_qk + off_k, mask=mask_k, other=0.0).to(tl.float32)
        q_t = _l2_normalize(q_t, mask_k) * SCALE
        k_t = _l2_normalize(k_t, mask_k)
        v_t = tl.load(base_v + stride_v + off_v, mask=mask_v, other=0.0).to(tl.float32)
        b_t = tl.load(base_beta + t * H).to(tl.float32)

        if GATE_ON_VALUE:
            g_t = tl.load(g + (i_b * T * H + t * H + i_h) * V + off_v,
                          mask=mask_v, other=0.0).to(tl.float32)
            alpha = tl.exp(g_t)[None, :]
        else:
            g_t = tl.load(g + (i_b * T * H + t * H + i_h) * K + off_k,
                          mask=mask_k, other=0.0).to(tl.float32)
            alpha = tl.exp(g_t)[:, None]

        h_bar = h * alpha
        prediction = tl.sum(h_bar * k_t[:, None], axis=0)
        residual = v_t - prediction
        h = h_bar + b_t * k_t[:, None] * residual[None, :]
        out_t = tl.sum(h * q_t[:, None], axis=0)
        tl.store(base_o + stride_v + off_v, out_t, mask=mask_v)

        if (t + 1) % CHUNK == 0:
            i_c = (t + 1) // CHUNK
            p_hs = hs + (i_c * BH + i_bh) * K * V + off_k[:, None] * V + off_v[None, :]
            tl.store(p_hs, h, mask=mask_h)

    # Also handles a non-full final chunk (duplicates the last boundary when T
    # is exactly divisible by CHUNK).
    i_last = (T + CHUNK - 1) // CHUNK
    p_last = hs + (i_last * BH + i_bh) * K * V + off_k[:, None] * V + off_v[None, :]
    tl.store(p_last, h, mask=mask_h)


@triton.jit(do_not_specialize=["T"])
def _vector_gdn_bwd_kernel(
    q, k, v, g, beta, do, hs, dht,
    dq, dk, dv, dg, dbeta, dh0,
    T, H: tl.constexpr, BH: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    BK: tl.constexpr, BV: tl.constexpr,
    CHUNK: tl.constexpr,
    GATE_ON_VALUE: tl.constexpr, HAS_DHT: tl.constexpr,
    SCALE: tl.constexpr,
):
    i_v = tl.program_id(0)
    i_bh = tl.program_id(1)
    i_b = i_bh // H
    i_h = i_bh - i_b * H
    off_k = tl.arange(0, BK)
    off_v = i_v * BV + tl.arange(0, BV)
    mask_k = off_k < K
    mask_v = off_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]

    i_last = (T + CHUNK - 1) // CHUNK
    p_ht = hs + (i_last * BH + i_bh) * K * V + off_k[:, None] * V + off_v[None, :]
    h = tl.load(p_ht, mask=mask_h, other=0.0).to(tl.float32)
    dh = tl.zeros((BK, BV), tl.float32)
    if HAS_DHT:
        p_dht = dht + i_bh * K * V + off_k[:, None] * V + off_v[None, :]
        dh += tl.load(p_dht, mask=mask_h, other=0.0).to(tl.float32)

    base_q = q + (i_b * T * H + i_h) * K
    base_k = k + (i_b * T * H + i_h) * K
    base_v = v + (i_b * T * H + i_h) * V
    base_do = do + (i_b * T * H + i_h) * V
    base_beta = beta + i_b * T * H + i_h

    for reverse_t in range(0, T):
        t = T - 1 - reverse_t
        stride_qk = t * H * K
        stride_v = t * H * V
        q_raw = tl.load(base_q + stride_qk + off_k, mask=mask_k, other=0.0).to(tl.float32)
        k_raw = tl.load(base_k + stride_qk + off_k, mask=mask_k, other=0.0).to(tl.float32)
        q_inv = tl.rsqrt(tl.sum(tl.where(mask_k, q_raw * q_raw, 0.0), axis=0) + 1e-6)
        k_inv = tl.rsqrt(tl.sum(tl.where(mask_k, k_raw * k_raw, 0.0), axis=0) + 1e-6)
        q_t = q_raw * q_inv
        k_t = k_raw * k_inv
        v_t = tl.load(base_v + stride_v + off_v, mask=mask_v, other=0.0).to(tl.float32)
        do_t = tl.load(base_do + stride_v + off_v, mask=mask_v, other=0.0).to(tl.float32)
        b_t = tl.load(base_beta + t * H).to(tl.float32)

        # Output o_t = SCALE * qn_t @ H_t.
        dqn = tl.sum(h * do_t[None, :], axis=1) * SCALE
        dh += (q_t * SCALE)[:, None] * do_t[None, :]

        # Reconstruct Hbar and Hprev from Ht. For normalized k:
        # residual = (v - k^T Ht) / (1-beta).
        kh = tl.sum(h * k_t[:, None], axis=0)
        denom = tl.maximum(1.0 - b_t, 1e-4)
        residual = (v_t - kh) / denom
        h_bar = h - b_t * k_t[:, None] * residual[None, :]

        k_dot_dh = tl.sum(dh * k_t[:, None], axis=0)
        db_part = tl.sum(k_dot_dh * residual, axis=0)
        dkn = tl.sum(dh * (b_t * residual)[None, :], axis=1)
        dres = b_t * k_dot_dh
        dv_t = dres
        dkn -= tl.sum(h_bar * dres[None, :], axis=1)
        dh_bar = dh - k_t[:, None] * dres[None, :]

        if GATE_ON_VALUE:
            g_t = tl.load(g + (i_b * T * H + t * H + i_h) * V + off_v,
                          mask=mask_v, other=0.0).to(tl.float32)
            alpha = tl.exp(g_t)[None, :]
            dg_t = tl.sum(dh_bar * h_bar, axis=0)
            tl.store(dg + (i_b * T * H + t * H + i_h) * V + off_v,
                     dg_t, mask=mask_v)
        else:
            g_t = tl.load(g + (i_b * T * H + t * H + i_h) * K + off_k,
                          mask=mask_k, other=0.0).to(tl.float32)
            alpha = tl.exp(g_t)[:, None]
            dg_t = tl.sum(dh_bar * h_bar, axis=1)
            tl.atomic_add(dg + (i_b * T * H + t * H + i_h) * K + off_k,
                          dg_t, mask=mask_k)

        # Backprop through L2 normalization. Contributions are partial over V,
        # therefore q/k use atomic sums across value tiles.
        dq_raw = (dqn - q_t * tl.sum(dqn * q_t, axis=0)) * q_inv
        dk_raw = (dkn - k_t * tl.sum(dkn * k_t, axis=0)) * k_inv
        tl.atomic_add(dq + (i_b * T * H + t * H + i_h) * K + off_k,
                      dq_raw, mask=mask_k)
        tl.atomic_add(dk + (i_b * T * H + t * H + i_h) * K + off_k,
                      dk_raw, mask=mask_k)
        tl.store(dv + (i_b * T * H + t * H + i_h) * V + off_v,
                 dv_t, mask=mask_v)
        tl.atomic_add(dbeta + i_b * T * H + t * H + i_h, db_part)

        dh = dh_bar * alpha
        h = h_bar / tl.maximum(alpha, 1e-8)
        if t % CHUNK == 0:
            # Replace the approximate inverse with the exact forward boundary.
            i_c = t // CHUNK
            p_boundary = hs + (i_c * BH + i_bh) * K * V + off_k[:, None] * V + off_v[None, :]
            h = tl.load(p_boundary, mask=mask_h, other=0.0).to(tl.float32)

    p_dh0 = dh0 + i_bh * K * V + off_k[:, None] * V + off_v[None, :]
    tl.store(p_dh0, dh, mask=mask_h)


class _VectorGatedDelta(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, g, beta, initial_state, scale, gate_on_value, output_final_state):
        if q.dtype != k.dtype or q.dtype != v.dtype:
            raise ValueError("q, k, and v must have the same dtype")
        if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
            raise ValueError("expected time-major [B,T,H,D] inputs")
        B, T, H, K = k.shape
        V = v.shape[-1]
        if q.shape != k.shape or beta.shape != (B, T, H):
            raise ValueError("invalid q/k/beta shapes")
        expected_g = (B, T, H, V if gate_on_value else K)
        if g.shape != expected_g:
            raise ValueError(f"expected gate shape {expected_g}, got {tuple(g.shape)}")
        BK = triton.next_power_of_2(K)
        BV = min(16, triton.next_power_of_2(V))
        out = torch.empty_like(v)
        chunk_size = 128
        n_chunks = triton.cdiv(T, chunk_size)
        checkpoints = torch.empty(n_chunks + 1, B, H, K, V, device=q.device, dtype=torch.float32)
        grid = (triton.cdiv(V, BV), B * H)
        _vector_gdn_fwd_kernel[grid](
            q, k, v, g, beta, initial_state, out, checkpoints,
            T=T, H=H, BH=B*H, K=K, V=V, BK=BK, BV=BV, CHUNK=chunk_size,
            GATE_ON_VALUE=gate_on_value, HAS_H0=initial_state is not None,
            SCALE=float(scale), num_warps=4,
        )
        saved_h0 = initial_state
        if saved_h0 is None:
            saved_h0 = torch.empty(0, device=q.device, dtype=q.dtype)
        ctx.save_for_backward(q, k, v, g, beta, checkpoints, saved_h0)
        ctx.has_initial_state = initial_state is not None
        ctx.scale = float(scale)
        ctx.gate_on_value = gate_on_value
        ctx.output_final_state = output_final_state
        return out, checkpoints[-1] if output_final_state else None

    @staticmethod
    def backward(ctx, do, dht):
        q, k, v, g, beta, checkpoints, saved_h0 = ctx.saved_tensors
        initial_state = saved_h0 if ctx.has_initial_state else None
        do = do.contiguous()
        if dht is not None:
            dht = dht.contiguous()
        B, T, H, K = k.shape
        V = v.shape[-1]
        BK = triton.next_power_of_2(K)
        BV = min(16, triton.next_power_of_2(V))
        dq = torch.zeros_like(q, dtype=torch.float32)
        dk = torch.zeros_like(k, dtype=torch.float32)
        dv = torch.empty_like(v, dtype=torch.float32)
        dg = torch.zeros_like(g, dtype=torch.float32)
        dbeta = torch.zeros_like(beta, dtype=torch.float32)
        dh0 = torch.empty(B, H, K, V, device=q.device, dtype=torch.float32)
        grid = (triton.cdiv(V, BV), B * H)
        chunk_size = 128
        _vector_gdn_bwd_kernel[grid](
            q, k, v, g, beta, do, checkpoints, dht,
            dq, dk, dv, dg, dbeta, dh0,
            T=T, H=H, BH=B*H, K=K, V=V, BK=BK, BV=BV, CHUNK=chunk_size,
            GATE_ON_VALUE=ctx.gate_on_value, HAS_DHT=dht is not None,
            SCALE=ctx.scale, num_warps=4,
        )
        return (
            dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), dg.to(g.dtype),
            dbeta.to(beta.dtype), None if initial_state is None else dh0.to(initial_state.dtype),
            None, None, None,
        )


def vector_gated_delta(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    initial_state: Optional[torch.Tensor] = None,
    scale: float = 1.0,
    gate_on_value: bool,
    output_final_state: bool = False,
):
    return _VectorGatedDelta.apply(
        q.contiguous(), k.contiguous(), v.contiguous(), g.contiguous(), beta.contiguous(),
        initial_state, scale, gate_on_value, output_final_state,
    )


def chunk_gdn_transpose(q, k, slot, g, beta, *, initial_state=None,
                        scale=1.0, output_final_state=False):
    """Update/read H[K,S], applying vector g to its slot columns."""
    return vector_gated_delta(
        q, k, slot, g, beta, initial_state=initial_state, scale=scale,
        gate_on_value=True, output_final_state=output_final_state,
    )


def chunk_gdn_key(q, slot, value, g, beta, *, initial_state=None,
                  scale=1.0, output_final_state=False):
    """Update/read H[S,V], applying vector g to its slot rows."""
    return vector_gated_delta(
        q, slot, value, g, beta, initial_state=initial_state, scale=scale,
        gate_on_value=False, output_final_state=output_final_state,
    )


def chunk_gdn_transpose_chunkwise(q, k, slot, g, beta, *, initial_state=None,
                                  scale=1.0, output_final_state=False,
                                  slot_group_size=16):
    """Fast chunkwise approximation of the column-gated [D,M] recurrence.

    Slots in each group share the mean log gate, while values and state columns
    remain distinct.  This keeps the actual Delta retrieval/update and maps each
    group to FLA's parallel chunk GDN instead of a token-serial recurrence.
    """
    m = slot.shape[-1]
    outputs, states = [], []
    for start in range(0, m, slot_group_size):
        end = min(start + slot_group_size, m)
        h0 = None if initial_state is None else initial_state[..., start:end]
        group_gate = g[..., start:end].mean(dim=-1)
        out, ht = chunk_gated_delta_rule(
            q, k, slot[..., start:end], group_gate, beta,
            scale=scale, initial_state=h0,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=True,
        )
        outputs.append(out)
        if output_final_state:
            states.append(ht)
    return torch.cat(outputs, dim=-1), (torch.cat(states, dim=-1) if states else None)


def _smooth_l2norm(x):
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().sum(-1, keepdim=True) + 1e-6)).to(x.dtype)


def chunk_gdn_key_dplr(q, slot, value, g, beta, *, initial_state=None,
                       scale=1.0, output_final_state=False):
    """Exact chunkwise row-gated [M,D] Delta recurrence via FLA DPLR.

    DPLR uses H'=(D+b a^T)H+k v^T.  With normalized slots s:
      a=D s, b=-beta s, k=beta s
    gives H'=(I-beta s s^T)D H + beta s v^T exactly.
    """
    qn = _smooth_l2norm(q)
    sn = _smooth_l2norm(slot)
    decay = g.float().exp().to(sn.dtype)
    beta_v = beta[..., None].to(sn.dtype)
    a = decay * sn
    b = -beta_v * sn
    write_key = beta_v * sn
    return chunk_dplr_delta_rule(
        qn, write_key, value, a, b, g, scale=scale,
        initial_state=initial_state, output_final_state=output_final_state,
    )


__all__ = ["vector_gated_delta", "chunk_gdn_transpose", "chunk_gdn_key",
           "chunk_gdn_transpose_chunkwise", "chunk_gdn_key_dplr"]

# Correct chunk-parallel implementations.  Keep explicit legacy handles only
# for A/B measurements; production imports below resolve to the WY operators.
chunk_gdn_transpose_serial_legacy = chunk_gdn_transpose
chunk_gdn_key_serial_legacy = chunk_gdn_key
from chunk_gdn_transpose_v2 import (  # noqa: E402
    chunk_gdn_key as chunk_gdn_key,
    chunk_gdn_transpose as chunk_gdn_transpose,
    chunk_gdn_transpose_g as chunk_gdn_transpose_g,
    chunk_gdn_vector as chunk_gdn_vector,
    torch_gdn_transpose as torch_gdn_transpose,
    torch_gdn_transpose_g as torch_gdn_transpose_g,
    torch_gdn_vector as torch_gdn_vector,
)

__all__ += [
    "chunk_gdn_transpose_serial_legacy", "chunk_gdn_key_serial_legacy",
    "chunk_gdn_transpose_g", "chunk_gdn_vector", "torch_gdn_transpose",
    "torch_gdn_transpose_g", "torch_gdn_vector",
]
