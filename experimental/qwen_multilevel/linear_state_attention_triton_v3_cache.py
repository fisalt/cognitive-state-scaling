"""
linear_state_attention_triton_v2_train.py
=========================================

Training-capable Triton implementation for the exact chunk-serial state
attention introduced in linear_state_attention_triton_v1.py.

Main additions in V2
--------------------
1. Exact reverse-time BPTT Triton kernel for dQ/dK/dV and the recurrent state.
2. A custom torch.autograd.Function wrapping Triton forward + backward.
3. Routing modes: softmax, hard, and straight-through hard (ST-hard).
4. A compact training tape:
      routing tape:      O(B H T M)
      chunk boundaries:  O(B H ceil(T/C) M D)
   rather than saving all per-token states O(B H T M D).
5. Correctness tests against ordinary PyTorch autograd for:
      forward outputs/final states
      dQ, dK, dV
      dS0^K, dS0^V, dl0
      projection-parameter gradients dWq/dWk/dWv
6. Forward, backward-only, and end-to-end training benchmarks.
7. Temporal gradient diagnostics for dK, useful because the recurrent state
   lets future tokens contribute gradient to much earlier K tokens.

Important design point
----------------------
The exact recurrent suffix is

    f_t = route(k_t, S^K_{t-1})
    l_t = l_{t-1} + f_t
    S^K_t[j] = (l_{t-1,j} S^K_{t-1,j} + f_{t,j} k_t) / l_{t,j}
    S^V_t[j] = (l_{t-1,j} S^V_{t-1,j} + f_{t,j} v_t) / l_{t,j}
    o_t = softmax(output_scale * q_t S_t^{K,T}) S_t^V.

The backward is an exact reverse-time scan.  For fixed saved routing f_t we can
reconstruct the previous state without storing every S_t:

    l_{t-1} = l_t - f_t
    S^K_{t-1} = (l_t S^K_t - f_t k_t) / l_{t-1}
    S^V_{t-1} = (l_t S^V_t - f_t v_t) / l_{t-1}.

To prevent reverse reconstruction error from accumulating across the entire
sequence, the forward stores the exact FP32 state at each CHUNK END.  Each
backward chunk therefore starts from an exact checkpoint and reconstructs only
inside that chunk.

Routing gradients
-----------------
softmax:
    f = softmax(beta * routing_scale * k S^T)
    and the exact softmax Jacobian is used.

hard:
    f = one_hot(argmax(...)); assignment is treated as non-differentiable,
    matching ordinary PyTorch argmax/one_hot semantics.

st-hard:
    forward is hard assignment, but backward uses the softmax Jacobian:
        hard - soft.detach() + soft
    This is implemented explicitly in Triton.

Global-token bootstrap
----------------------
The public wrapper keeps the previously agreed behavior:
  * first M K/V tokens become the M initial slots exactly;
  * l0 = 1;
  * their outputs use ordinary exact dense causal attention;
  * the recurrent Triton op starts at token M.

The bootstrap is intentionally implemented with normal PyTorch operations, so
its gradients are handled automatically.  The Triton recurrent Function takes
S0^K/S0^V as differentiable inputs and returns dS0^K/dS0^V, so recurrent
future-token gradients correctly flow back into the first M global K/V tokens.

Gradient accumulation into K-projection parameters
---------------------------------------------------
The Triton kernel returns a dense per-token dK.  If K = X @ W_K, ordinary
PyTorch GEMM then computes

    dW_K = sum_{b,h,t} X_{b,t}^T dK_{b,h,t}.

This is deliberate: reducing dW_K with atomics inside the recurrent kernel is
normally slower and less numerically robust than letting the subsequent GEMM
perform the large time-dimension reduction.  The included projection-gradient
correctness test verifies dW_K directly.

Current practical limits
------------------------
The exact backward keeps S^K, S^V, dS^K and dS^V live within one Triton
program, so register pressure is substantially larger than forward.  V2 is
primarily targeted at M<=64, D<=64.  M/D up to 128 may compile on some GPUs but
can spill heavily; benchmark before relying on it.

Environment behavior
--------------------
This file remains importable and can validate the mathematical backward on a
CPU-only machine.  Triton GPU tests are skipped when Triton/CUDA is unavailable.

Examples
--------
CPU mathematical backward check:
    python linear_state_attention_triton_v2_train.py --test-manual

GPU correctness:
    python linear_state_attention_triton_v2_train.py --test \
      --test-device cuda --test-dtype float32 \
      --test-batch 1 --test-heads 4 --test-seq-len 256 \
      --test-dim 64 --test-slots 64 --test-chunk 32

Training benchmark:
    python linear_state_attention_triton_v2_train.py --bench \
      --device cuda --dtype float16 \
      --batch 1 --heads 32 --seq-len 8192 --dim 64 --slots 64 \
      --chunks 16,32,64,128 --routing-mode softmax

Projection-gradient check:
    python linear_state_attention_triton_v2_train.py --test \
      --test-device cuda --projection-grad-test
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from linear_state_attention_chunk import fast_static_abc_state_attention

try:
    import triton
    import triton.language as tl
    TRITON_AVAILABLE = True
    TRITON_IMPORT_ERROR = None
except Exception as exc:
    triton = None
    tl = None
    TRITON_AVAILABLE = False
    TRITON_IMPORT_ERROR = exc


# =============================================================================
# Utilities
# =============================================================================

@dataclass
class LinearAttentionState:
    sk: torch.Tensor  # [B,H,M,D], FP32
    sv: torch.Tensor  # [B,H,M,D], FP32
    l: torch.Tensor   # [B,H,M],   FP32


def _canonicalize_qkv(q, k, v=None):
    if v is None:
        v = k
    if q.shape != k.shape or q.shape != v.shape:
        raise ValueError(f"q/k/v shapes must match: {q.shape}, {k.shape}, {v.shape}")
    ndim = q.ndim
    if ndim == 2:
        q, k, v = q[None, None], k[None, None], v[None, None]
    elif ndim == 3:
        q, k, v = q[:, None], k[:, None], v[:, None]
    elif ndim != 4:
        raise ValueError("Expected [N,D], [B,N,D], or [B,H,N,D].")
    return q.contiguous(), k.contiguous(), v.contiguous(), ndim


def _restore_shape(x, ndim):
    if ndim == 2:
        return x[0, 0]
    if ndim == 3:
        return x[:, 0]
    return x


def _next_power_of_2(x: int) -> int:
    return 1 if x <= 1 else 1 << (x - 1).bit_length()


def _parse_int_list(text: str) -> Tuple[int, ...]:
    vals = tuple(int(x.strip()) for x in text.split(",") if x.strip())
    if not vals:
        raise argparse.ArgumentTypeError("Expected comma-separated integers.")
    return vals


def _resolve_dtype(text: str) -> torch.dtype:
    table = {
        "fp16": torch.float16, "float16": torch.float16,
        "bf16": torch.bfloat16, "bfloat16": torch.bfloat16,
        "fp32": torch.float32, "float32": torch.float32,
        "fp64": torch.float64, "float64": torch.float64,
    }
    if text not in table:
        raise ValueError(f"Unsupported dtype {text!r}")
    return table[text]


def _resolve_scale(text: str, d: int) -> float:
    return 1.0 / math.sqrt(d) if str(text).lower() == "auto" else float(text)


def _route_id(mode: str) -> int:
    if mode == "softmax":
        return 0
    if mode == "hard":
        return 1
    if mode == "st-hard":
        return 2
    raise ValueError("routing_mode must be softmax, hard, or st-hard")


def _error_stats(x: torch.Tensor, ref: torch.Tensor) -> Tuple[float, float]:
    x = x.detach().float()
    ref = ref.detach().float()
    diff = x - ref
    max_abs = diff.abs().max().item()
    rmse = diff.square().mean().sqrt().item()
    denom = max(ref.square().mean().sqrt().item(), 1e-12)
    return max_abs, rmse / denom


def _default_tol(dtype: torch.dtype) -> Tuple[float, float]:
    if dtype == torch.float64:
        return 1e-10, 1e-10
    if dtype == torch.float32:
        return 5e-4, 5e-4
    if dtype == torch.bfloat16:
        return 8e-2, 8e-2
    return 4e-2, 4e-2


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _clone_detach_req(x: torch.Tensor) -> torch.Tensor:
    return x.detach().clone().requires_grad_(True)


def _make_random_qkv(*, b, h, n, d, device, dtype, seed, tie_kv=False):
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    q = torch.randn(b, h, n, d, device=device, dtype=dtype, generator=g)
    k = torch.randn(b, h, n, d, device=device, dtype=dtype, generator=g)
    if tie_kv:
        v = k
    else:
        v = torch.randn(b, h, n, d, device=device, dtype=dtype, generator=g)
    return q, k, v


# =============================================================================
# PyTorch reference: routing, suffix and full global-token wrapper
# =============================================================================

def _torch_route(kt, sk, *, mode, beta, scale):
    logits = torch.einsum("bhd,bhmd->bhm", kt, sk) * (beta * scale)
    soft = torch.softmax(logits, dim=-1)
    if mode == "softmax":
        return soft
    hard = F.one_hot(logits.argmax(dim=-1), num_classes=logits.shape[-1]).to(logits.dtype)
    if mode == "hard":
        return hard
    if mode == "st-hard":
        return hard - soft.detach() + soft
    raise ValueError(mode)


def torch_recurrent_suffix(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sk0: torch.Tensor,
    sv0: torch.Tensor,
    l0: torch.Tensor,
    *,
    routing_mode: str = "softmax",
    routing_beta: float = 1.0,
    routing_scale: float = 1.0,
    output_scale: float = 1.0,
    return_tape: bool = False,
):
    """Differentiable exact serial suffix reference.

    q/k/v: [B,H,T,D]
    sk0/sv0: [B,H,M,D], normally FP32
    l0: [B,H,M]
    """
    sk = sk0
    sv = sv0
    l = l0
    outs = []
    tape = []

    for t in range(q.shape[2]):
        qt = q[:, :, t].to(sk.dtype)
        kt = k[:, :, t].to(sk.dtype)
        vt = v[:, :, t].to(sv.dtype)

        f = _torch_route(
            kt, sk,
            mode=routing_mode,
            beta=routing_beta,
            scale=routing_scale,
        )
        tape.append(f.detach())

        l_new = l + f
        sk = (l[..., None] * sk + f[..., None] * kt[:, :, None, :]) / l_new[..., None]
        sv = (l[..., None] * sv + f[..., None] * vt[:, :, None, :]) / l_new[..., None]
        l = l_new

        scores = torch.einsum("bhd,bhmd->bhm", qt, sk) * output_scale
        a = torch.softmax(scores, dim=-1)
        ot = torch.einsum("bhm,bhmd->bhd", a, sv)
        outs.append(ot.to(q.dtype))

    if outs:
        out = torch.stack(outs, dim=2)
        ft = torch.stack(tape, dim=2)
    else:
        out = q.new_empty((*q.shape[:2], 0, q.shape[-1]))
        ft = sk0.new_empty((*sk0.shape[:2], 0, sk0.shape[-2]))

    if return_tape:
        return out, sk, sv, l, ft
    return out, sk, sv, l


def dense_causal_prefix_autograd(qp, kp, vp, *, output_scale: float):
    """Exact dense causal prefix, intentionally ordinary PyTorch autograd."""
    qf, kf, vf = qp.float(), kp.float(), vp.float()
    p = qp.shape[2]
    scores = torch.einsum("bhid,bhjd->bhij", qf, kf) * output_scale
    mask = torch.ones(p, p, device=qp.device, dtype=torch.bool).tril()
    scores = scores.masked_fill(~mask[None, None], float("-inf"))
    a = torch.softmax(scores, dim=-1)
    return torch.einsum("bhij,bhjd->bhid", a, vf).to(qp.dtype)


def torch_state_attention_train(
    q, k, v=None, *, slots: int, routing_mode="softmax", routing_beta=1.0,
    routing_scale=1.0, output_scale=1.0, bootstrap_l=1.0,
):
    """Full differentiable PyTorch reference with global-token bootstrap."""
    q, k, v, ndim = _canonicalize_qkv(q, k, v)
    b, h, n, d = q.shape
    p = min(slots, n)

    prefix = dense_causal_prefix_autograd(
        q[:, :, :p], k[:, :, :p], v[:, :, :p], output_scale=output_scale
    )

    sk0 = k[:, :, :p].float()
    sv0 = v[:, :, :p].float()
    if p < slots:
        # Only possible when n<slots, so there is no recurrent suffix.  Pad the
        # returned state for API consistency while keeping gradients to prefix.
        pad = slots - p
        sk0 = F.pad(sk0, (0, 0, 0, pad))
        sv0 = F.pad(sv0, (0, 0, 0, pad))
    l0 = torch.full((b, h, slots), bootstrap_l, device=q.device, dtype=torch.float32)

    if p >= n:
        return _restore_shape(prefix, ndim), LinearAttentionState(sk0, sv0, l0)

    suffix, skf, svf, lf = torch_recurrent_suffix(
        q[:, :, p:], k[:, :, p:], v[:, :, p:], sk0, sv0, l0,
        routing_mode=routing_mode,
        routing_beta=routing_beta,
        routing_scale=routing_scale,
        output_scale=output_scale,
    )
    out = torch.cat([prefix, suffix], dim=2)
    return _restore_shape(out, ndim), LinearAttentionState(skf, svf, lf)


# =============================================================================
# Manual reverse-time backward in PyTorch (derivation oracle)
# =============================================================================

def torch_manual_suffix_backward(
    q, k, v,
    sk_final, sv_final, l_final,
    routing_tape,
    grad_out,
    grad_sk_final=None,
    grad_sv_final=None,
    grad_l_final=None,
    *, routing_mode="softmax", routing_beta=1.0, routing_scale=1.0,
    output_scale=1.0,
):
    """Manual exact BPTT used to validate the Triton backward derivation."""
    qf, kf, vf = q.double(), k.double(), v.double()
    sk = sk_final.double().clone()
    sv = sv_final.double().clone()
    l = l_final.double().clone()
    ft = routing_tape.double()
    go = grad_out.double()

    gsk = torch.zeros_like(sk) if grad_sk_final is None else grad_sk_final.double().clone()
    gsv = torch.zeros_like(sv) if grad_sv_final is None else grad_sv_final.double().clone()
    gl = torch.zeros_like(l) if grad_l_final is None else grad_l_final.double().clone()

    dq = torch.zeros_like(qf)
    dk = torch.zeros_like(kf)
    dv = torch.zeros_like(vf)
    gamma = routing_beta * routing_scale

    for t in range(q.shape[2] - 1, -1, -1):
        qt, kt, vt = qf[:, :, t], kf[:, :, t], vf[:, :, t]
        f = ft[:, :, t]

        lp = l - f
        sp = (l[..., None] * sk - f[..., None] * kt[:, :, None, :]) / lp[..., None]
        vp = (l[..., None] * sv - f[..., None] * vt[:, :, None, :]) / lp[..., None]

        # output backward
        scores = torch.einsum("bhd,bhmd->bhm", qt, sk) * output_scale
        a = torch.softmax(scores, dim=-1)
        gt = go[:, :, t]

        gsv_tot = gsv + a[..., None] * gt[:, :, None, :]
        ga = torch.einsum("bhd,bhmd->bhm", gt, sv)
        gr = a * (ga - (a * ga).sum(dim=-1, keepdim=True))
        dq[:, :, t] = output_scale * torch.einsum("bhm,bhmd->bhd", gr, sk)
        gsk_tot = gsk + output_scale * gr[..., None] * qt[:, :, None, :]

        # state-update backward using numerator form
        inv_l = 1.0 / l
        gn_k = gsk_tot * inv_l[..., None]
        gn_v = gsv_tot * inv_l[..., None]

        g_l = (
            gl
            - (gsk_tot * sk).sum(dim=-1) * inv_l
            - (gsv_tot * sv).sum(dim=-1) * inv_l
        )
        glp = g_l + (gn_k * sp).sum(dim=-1) + (gn_v * vp).sum(dim=-1)
        gf = g_l + (gn_k * kt[:, :, None, :]).sum(dim=-1) + (gn_v * vt[:, :, None, :]).sum(dim=-1)

        dk_t = (f[..., None] * gn_k).sum(dim=2)
        dv[:, :, t] = (f[..., None] * gn_v).sum(dim=2)
        gsp = lp[..., None] * gn_k
        gvp = lp[..., None] * gn_v

        # routing backward
        if routing_mode != "hard":
            if routing_mode == "softmax":
                soft = f
            elif routing_mode == "st-hard":
                logits = torch.einsum("bhd,bhmd->bhm", kt, sp) * gamma
                soft = torch.softmax(logits, dim=-1)
            else:
                raise ValueError(routing_mode)
            gz = soft * (gf - (soft * gf).sum(dim=-1, keepdim=True))
            dk_t = dk_t + gamma * torch.einsum("bhm,bhmd->bhd", gz, sp)
            gsp = gsp + gamma * gz[..., None] * kt[:, :, None, :]

        dk[:, :, t] = dk_t
        sk, sv, l = sp, vp, lp
        gsk, gsv, gl = gsp, gvp, glp

    return dq, dk, dv, gsk, gsv, gl


# =============================================================================
# Triton forward/backward kernels
# =============================================================================

if TRITON_AVAILABLE:

    @triton.jit
    def _train_fwd_chunk_kernel(
        Q, K, V, O,
        SK, SV, L,
        F_TAPE,
        BOUND_SK, BOUND_SV, BOUND_L,
        START,
        CHUNK_ID,
        T: tl.constexpr,
        BH: tl.constexpr,
        M: tl.constexpr,
        D: tl.constexpr,
        CHUNK_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ROUTING_MODE: tl.constexpr,   # 0 soft; 1 hard; 2 ST-hard -> hard fwd
        ROUTING_BETA: tl.constexpr,
        ROUTING_SCALE: tl.constexpr,
        OUTPUT_SCALE: tl.constexpr,
    ):
        bh = tl.program_id(0)
        offs_m = tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < M
        mask_d = offs_d < D
        mask_md = mask_m[:, None] & mask_d[None, :]

        state_base = bh * M * D
        l_base = bh * M
        sk_ptr = SK + state_base + offs_m[:, None] * D + offs_d[None, :]
        sv_ptr = SV + state_base + offs_m[:, None] * D + offs_d[None, :]
        l_ptr = L + l_base + offs_m

        sk = tl.load(sk_ptr, mask=mask_md, other=0.0).to(tl.float32)
        sv = tl.load(sv_ptr, mask=mask_md, other=0.0).to(tl.float32)
        l = tl.load(l_ptr, mask=mask_m, other=1.0).to(tl.float32)

        token_bh_base = bh * T * D
        tape_bh_base = bh * T * M

        for local_t in tl.range(0, CHUNK_SIZE):
            t = START + local_t
            token_base = token_bh_base + t * D
            qt = tl.load(Q + token_base + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            kt = tl.load(K + token_base + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            vt = tl.load(V + token_base + offs_d, mask=mask_d, other=0.0).to(tl.float32)

            logits = tl.sum(sk * kt[None, :], axis=1) * (ROUTING_BETA * ROUTING_SCALE)
            logits = tl.where(mask_m, logits, -float("inf"))

            if ROUTING_MODE == 0:
                mx = tl.max(logits, axis=0)
                num = tl.exp(logits - mx)
                num = tl.where(mask_m, num, 0.0)
                f = num / tl.sum(num, axis=0)
            else:
                winner = tl.argmax(logits, axis=0)
                f = tl.where((offs_m == winner) & mask_m, 1.0, 0.0)

            tl.store(F_TAPE + tape_bh_base + t * M + offs_m, f, mask=mask_m)

            l_new = l + f
            alpha = f / l_new
            sk = sk * (1.0 - alpha)[:, None] + alpha[:, None] * kt[None, :]
            sv = sv * (1.0 - alpha)[:, None] + alpha[:, None] * vt[None, :]
            l = l_new

            out_logits = tl.sum(sk * qt[None, :], axis=1) * OUTPUT_SCALE
            out_logits = tl.where(mask_m, out_logits, -float("inf"))
            omx = tl.max(out_logits, axis=0)
            onum = tl.exp(out_logits - omx)
            onum = tl.where(mask_m, onum, 0.0)
            a = onum / tl.sum(onum, axis=0)
            out = tl.sum(a[:, None] * sv, axis=0)
            tl.store(O + token_base + offs_d, out, mask=mask_d)

        # Mutable final state for user output / next forward chunk.
        tl.store(sk_ptr, sk, mask=mask_md)
        tl.store(sv_ptr, sv, mask=mask_md)
        tl.store(l_ptr, l, mask=mask_m)

        # Exact chunk-end checkpoint for stable reverse reconstruction.
        bstate_base = (CHUNK_ID * BH + bh) * M * D
        bl_base = (CHUNK_ID * BH + bh) * M
        bsk_ptr = BOUND_SK + bstate_base + offs_m[:, None] * D + offs_d[None, :]
        bsv_ptr = BOUND_SV + bstate_base + offs_m[:, None] * D + offs_d[None, :]
        bl_ptr = BOUND_L + bl_base + offs_m
        tl.store(bsk_ptr, sk, mask=mask_md)
        tl.store(bsv_ptr, sv, mask=mask_md)
        tl.store(bl_ptr, l, mask=mask_m)


    @triton.jit
    def _train_bwd_chunk_kernel(
        Q, K, V, DO,
        DQ, DK, DV,
        F_TAPE,
        BOUND_SK, BOUND_SV, BOUND_L,
        GSK, GSV, GL,
        START,
        CHUNK_ID,
        T: tl.constexpr,
        BH: tl.constexpr,
        M: tl.constexpr,
        D: tl.constexpr,
        CHUNK_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ROUTING_MODE: tl.constexpr,  # 0 soft, 1 hard, 2 ST-hard
        ROUTING_BETA: tl.constexpr,
        ROUTING_SCALE: tl.constexpr,
        OUTPUT_SCALE: tl.constexpr,
    ):
        """Exact reverse-time BPTT for one (batch,head) and one chunk."""
        bh = tl.program_id(0)
        offs_m = tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < M
        mask_d = offs_d < D
        mask_md = mask_m[:, None] & mask_d[None, :]

        # Load exact state at this chunk's END from checkpoint tape.
        bstate_base = (CHUNK_ID * BH + bh) * M * D
        bl_base = (CHUNK_ID * BH + bh) * M
        bsk_ptr = BOUND_SK + bstate_base + offs_m[:, None] * D + offs_d[None, :]
        bsv_ptr = BOUND_SV + bstate_base + offs_m[:, None] * D + offs_d[None, :]
        bl_ptr = BOUND_L + bl_base + offs_m
        sk = tl.load(bsk_ptr, mask=mask_md, other=0.0).to(tl.float32)
        sv = tl.load(bsv_ptr, mask=mask_md, other=0.0).to(tl.float32)
        l = tl.load(bl_ptr, mask=mask_m, other=1.0).to(tl.float32)

        # Adjoint at chunk end arrives from future chunks / final-state loss.
        state_base = bh * M * D
        l_base = bh * M
        gsk_ptr = GSK + state_base + offs_m[:, None] * D + offs_d[None, :]
        gsv_ptr = GSV + state_base + offs_m[:, None] * D + offs_d[None, :]
        gl_ptr = GL + l_base + offs_m
        gsk = tl.load(gsk_ptr, mask=mask_md, other=0.0).to(tl.float32)
        gsv = tl.load(gsv_ptr, mask=mask_md, other=0.0).to(tl.float32)
        gl = tl.load(gl_ptr, mask=mask_m, other=0.0).to(tl.float32)

        token_bh_base = bh * T * D
        tape_bh_base = bh * T * M
        gamma = ROUTING_BETA * ROUTING_SCALE

        for rev_i in tl.range(0, CHUNK_SIZE):
            local_t = CHUNK_SIZE - 1 - rev_i
            t = START + local_t
            token_base = token_bh_base + t * D

            qt = tl.load(Q + token_base + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            kt = tl.load(K + token_base + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            vt = tl.load(V + token_base + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            go = tl.load(DO + token_base + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            f = tl.load(F_TAPE + tape_bh_base + t * M + offs_m, mask=mask_m, other=0.0).to(tl.float32)

            # -------------------------------------------------------------
            # Reconstruct exact previous state from current state + saved f.
            # bootstrap l>=1 guarantees positive lp.
            # -------------------------------------------------------------
            lp = l - f
            inv_lp = 1.0 / lp
            sp = (l[:, None] * sk - f[:, None] * kt[None, :]) * inv_lp[:, None]
            vp = (l[:, None] * sv - f[:, None] * vt[None, :]) * inv_lp[:, None]

            # -------------------------------------------------------------
            # Output backward: o = softmax(q S^K) S^V
            # -------------------------------------------------------------
            out_logits = tl.sum(sk * qt[None, :], axis=1) * OUTPUT_SCALE
            out_logits = tl.where(mask_m, out_logits, -float("inf"))
            omx = tl.max(out_logits, axis=0)
            onum = tl.exp(out_logits - omx)
            onum = tl.where(mask_m, onum, 0.0)
            a = onum / tl.sum(onum, axis=0)

            gsv_tot = gsv + a[:, None] * go[None, :]
            ga = tl.sum(sv * go[None, :], axis=1)
            ga_center = tl.sum(a * ga, axis=0)
            gr = a * (ga - ga_center)  # dL/d(out_logits)

            dq = OUTPUT_SCALE * tl.sum(gr[:, None] * sk, axis=0)
            gsk_tot = gsk + OUTPUT_SCALE * gr[:, None] * qt[None, :]

            # -------------------------------------------------------------
            # State update backward in numerator form.
            # s = (lp*sp + f*k) / l ; l = lp + f
            # -------------------------------------------------------------
            inv_l = 1.0 / l
            gn_k = gsk_tot * inv_l[:, None]
            gn_v = gsv_tot * inv_l[:, None]

            g_l = (
                gl
                - tl.sum(gsk_tot * sk, axis=1) * inv_l
                - tl.sum(gsv_tot * sv, axis=1) * inv_l
            )
            glp = g_l + tl.sum(gn_k * sp, axis=1) + tl.sum(gn_v * vp, axis=1)
            gf = g_l + tl.sum(gn_k * kt[None, :], axis=1) + tl.sum(gn_v * vt[None, :], axis=1)

            dk = tl.sum(f[:, None] * gn_k, axis=0)
            dv = tl.sum(f[:, None] * gn_v, axis=0)
            gsp = lp[:, None] * gn_k
            gvp = lp[:, None] * gn_v

            # -------------------------------------------------------------
            # Routing backward.
            # softmax: exact softmax Jacobian using saved soft f.
            # hard: no gradient through argmax assignment.
            # st-hard: forward f is hard, but route gradient uses recomputed
            #          soft probability from the reconstructed sp.
            # -------------------------------------------------------------
            if ROUTING_MODE != 1:
                if ROUTING_MODE == 0:
                    soft = f
                else:
                    rlogits = tl.sum(sp * kt[None, :], axis=1) * gamma
                    rlogits = tl.where(mask_m, rlogits, -float("inf"))
                    rmx = tl.max(rlogits, axis=0)
                    rnum = tl.exp(rlogits - rmx)
                    rnum = tl.where(mask_m, rnum, 0.0)
                    soft = rnum / tl.sum(rnum, axis=0)

                gf_center = tl.sum(soft * gf, axis=0)
                gz = soft * (gf - gf_center)
                dk += gamma * tl.sum(gz[:, None] * sp, axis=0)
                gsp += gamma * gz[:, None] * kt[None, :]

            tl.store(DQ + token_base + offs_d, dq, mask=mask_d)
            tl.store(DK + token_base + offs_d, dk, mask=mask_d)
            tl.store(DV + token_base + offs_d, dv, mask=mask_d)

            # Reverse state/adjoint scan.
            sk, sv, l = sp, vp, lp
            gsk, gsv, gl = gsp, gvp, glp

        # Pass state adjoint to the preceding chunk.  After the earliest chunk
        # these buffers are exactly dS0^K, dS0^V, dl0.
        tl.store(gsk_ptr, gsk, mask=mask_md)
        tl.store(gsv_ptr, gsv, mask=mask_md)
        tl.store(gl_ptr, gl, mask=mask_m)


def _recommended_num_warps(block_m, block_d, backward=False):
    elems = block_m * block_d
    if backward:
        return 8 if elems >= 2048 else 4
    return 8 if elems > 1024 else 4


# =============================================================================
# Low-level Triton suffix forward/backward wrappers
# =============================================================================

def _require_triton_cuda(x):
    if not TRITON_AVAILABLE:
        raise RuntimeError(f"Triton unavailable: {TRITON_IMPORT_ERROR!r}")
    if not torch.cuda.is_available() or x.device.type != "cuda":
        raise RuntimeError("Triton path requires CUDA tensors.")


def _triton_suffix_forward_raw(
    q, k, v, sk0, sv0, l0, *, chunk_size, routing_mode, routing_beta,
    routing_scale, output_scale,
):
    _require_triton_cuda(q)
    if q.ndim != 4:
        raise ValueError("Low-level suffix expects [B,H,T,D].")
    b, h, tlen, d = q.shape
    m = sk0.shape[-2]
    if tlen == 0:
        return q.new_empty(q.shape), sk0.clone(), sv0.clone(), l0.clone(), None, None, None, None
    if m > 128 or d > 128:
        raise ValueError("V2 hard-limits M,D<=128; M,D<=64 recommended for backward.")

    sk = sk0.float().contiguous().clone()
    sv = sv0.float().contiguous().clone()
    l = l0.float().contiguous().clone()
    out = torch.empty_like(q)
    f_tape = torch.empty((b, h, tlen, m), device=q.device, dtype=torch.float32)

    num_chunks = (tlen + chunk_size - 1) // chunk_size
    bound_sk = torch.empty((num_chunks, b, h, m, d), device=q.device, dtype=torch.float32)
    bound_sv = torch.empty_like(bound_sk)
    bound_l = torch.empty((num_chunks, b, h, m), device=q.device, dtype=torch.float32)

    bm, bd = _next_power_of_2(m), _next_power_of_2(d)
    nw = _recommended_num_warps(bm, bd, backward=False)
    rid = _route_id(routing_mode)

    for cid in range(num_chunks):
        start = cid * chunk_size
        c = min(chunk_size, tlen - start)
        _train_fwd_chunk_kernel[(b * h,)](
            q, k, v, out,
            sk, sv, l,
            f_tape,
            bound_sk, bound_sv, bound_l,
            start,
            CHUNK_ID=cid,
            T=tlen, BH=b * h, M=m, D=d, CHUNK_SIZE=c,
            BLOCK_M=bm, BLOCK_D=bd,
            ROUTING_MODE=rid,
            ROUTING_BETA=float(routing_beta),
            ROUTING_SCALE=float(routing_scale),
            OUTPUT_SCALE=float(output_scale),
            num_warps=nw,
        )

    return out, sk, sv, l, f_tape, bound_sk, bound_sv, bound_l


def _triton_suffix_backward_raw(
    q, k, v, grad_out,
    f_tape, bound_sk, bound_sv, bound_l,
    grad_sk_final, grad_sv_final, grad_l_final,
    *, chunk_size, routing_mode, routing_beta, routing_scale, output_scale,
):
    _require_triton_cuda(q)
    b, h, tlen, d = q.shape
    m = f_tape.shape[-1]

    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)

    gsk = (
        torch.zeros((b, h, m, d), device=q.device, dtype=torch.float32)
        if grad_sk_final is None else grad_sk_final.float().contiguous().clone()
    )
    gsv = (
        torch.zeros((b, h, m, d), device=q.device, dtype=torch.float32)
        if grad_sv_final is None else grad_sv_final.float().contiguous().clone()
    )
    gl = (
        torch.zeros((b, h, m), device=q.device, dtype=torch.float32)
        if grad_l_final is None else grad_l_final.float().contiguous().clone()
    )

    if grad_out is None:
        grad_out = torch.zeros_like(q)
    else:
        grad_out = grad_out.contiguous()

    bm, bd = _next_power_of_2(m), _next_power_of_2(d)
    nw = _recommended_num_warps(bm, bd, backward=True)
    rid = _route_id(routing_mode)
    num_chunks = bound_sk.shape[0]

    for cid in range(num_chunks - 1, -1, -1):
        start = cid * chunk_size
        c = min(chunk_size, tlen - start)
        _train_bwd_chunk_kernel[(b * h,)](
            q, k, v, grad_out,
            dq, dk, dv,
            f_tape,
            bound_sk, bound_sv, bound_l,
            gsk, gsv, gl,
            start,
            CHUNK_ID=cid,
            T=tlen, BH=b * h, M=m, D=d, CHUNK_SIZE=c,
            BLOCK_M=bm, BLOCK_D=bd,
            ROUTING_MODE=rid,
            ROUTING_BETA=float(routing_beta),
            ROUTING_SCALE=float(routing_scale),
            OUTPUT_SCALE=float(output_scale),
            num_warps=nw,
        )

    return dq, dk, dv, gsk, gsv, gl


# =============================================================================
# Custom autograd Function + public full wrapper
# =============================================================================

class _TritonRecurrentSuffixFn(torch.autograd.Function):
    """Single-backward custom Function.  Double backward is not implemented."""

    @staticmethod
    def forward(
        ctx, q, k, v, sk0, sv0, l0,
        chunk_size: int, route_id: int,
        routing_beta: float, routing_scale: float, output_scale: float,
    ):
        mode = ("softmax", "hard", "st-hard")[int(route_id)]
        out, skf, svf, lf, ft, bsk, bsv, bl = _triton_suffix_forward_raw(
            q, k, v, sk0, sv0, l0,
            chunk_size=int(chunk_size),
            routing_mode=mode,
            routing_beta=float(routing_beta),
            routing_scale=float(routing_scale),
            output_scale=float(output_scale),
        )
        ctx.save_for_backward(q, k, v, ft, bsk, bsv, bl)
        ctx.chunk_size = int(chunk_size)
        ctx.route_id = int(route_id)
        ctx.routing_beta = float(routing_beta)
        ctx.routing_scale = float(routing_scale)
        ctx.output_scale = float(output_scale)
        return out, skf, svf, lf

    @staticmethod
    def backward(ctx, grad_out, grad_skf, grad_svf, grad_lf):
        q, k, v, ft, bsk, bsv, bl = ctx.saved_tensors
        mode = ("softmax", "hard", "st-hard")[ctx.route_id]
        dq, dk, dv, dsk0, dsv0, dl0 = _triton_suffix_backward_raw(
            q, k, v, grad_out,
            ft, bsk, bsv, bl,
            grad_skf, grad_svf, grad_lf,
            chunk_size=ctx.chunk_size,
            routing_mode=mode,
            routing_beta=ctx.routing_beta,
            routing_scale=ctx.routing_scale,
            output_scale=ctx.output_scale,
        )
        return dq, dk, dv, dsk0, dsv0, dl0, None, None, None, None, None


def triton_recurrent_suffix_autograd(
    q, k, v, sk0, sv0, l0, *, chunk_size=32, routing_mode="softmax",
    routing_beta=1.0, routing_scale=1.0, output_scale=1.0,
):
    """Low-level differentiable recurrent suffix operation."""
    rid = _route_id(routing_mode)
    return _TritonRecurrentSuffixFn.apply(
        q.contiguous(), k.contiguous(), v.contiguous(),
        sk0.contiguous(), sv0.contiguous(), l0.contiguous(),
        int(chunk_size), rid,
        float(routing_beta), float(routing_scale), float(output_scale),
    )


def triton_state_attention_train(
    q, k, v=None, *, slots: int, chunk_size=32, routing_mode="softmax",
    routing_beta=1.0, routing_scale=1.0, output_scale=1.0, bootstrap_l=1.0,
):
    """Full training op: PyTorch global bootstrap + Triton recurrent suffix."""
    q, k, v, ndim = _canonicalize_qkv(q, k, v)
    _require_triton_cuda(q)
    b, h, n, d = q.shape
    p = min(slots, n)

    prefix = dense_causal_prefix_autograd(
        q[:, :, :p], k[:, :, :p], v[:, :, :p], output_scale=output_scale
    )

    sk0 = k[:, :, :p].float()
    sv0 = v[:, :, :p].float()
    if p < slots:
        sk0 = F.pad(sk0, (0, 0, 0, slots - p))
        sv0 = F.pad(sv0, (0, 0, 0, slots - p))
    l0 = torch.full((b, h, slots), bootstrap_l, device=q.device, dtype=torch.float32)

    if p >= n:
        return _restore_shape(prefix, ndim), LinearAttentionState(sk0, sv0, l0)

    suffix, skf, svf, lf = triton_recurrent_suffix_autograd(
        q[:, :, p:], k[:, :, p:], v[:, :, p:], sk0, sv0, l0,
        chunk_size=chunk_size,
        routing_mode=routing_mode,
        routing_beta=routing_beta,
        routing_scale=routing_scale,
        output_scale=output_scale,
    )
    out = torch.cat([prefix, suffix], dim=2)
    return _restore_shape(out, ndim), LinearAttentionState(skf, svf, lf)


def triton_state_attention_fast_train(
    q, k, v=None, *, slots: int = 64,
    initial_sk=None, initial_sv=None, initial_l=None,
    log_decay=None,
    routing_beta=1.0, routing_scale=None,
    output_final_state=True,
):
    """FLA-style parallel training approximation (recommended for LM training).

    The exact serial ``triton_state_attention_train`` remains the numerical
    oracle.  This fast path freezes nonlinear routing against the state at the
    start of the call, then evaluates the K/V normalized recurrences with FLA's
    chunk_abc Triton kernels.  Learned initial states are supported directly.
    When they are omitted, the first ``slots`` tokens keep the legacy bootstrap.
    """
    q, k, v, ndim = _canonicalize_qkv(q, k, v)
    _require_triton_cuda(q)
    b, h, n, d = q.shape

    if initial_sk is None:
        p = min(slots, n)
        prefix = dense_causal_prefix_autograd(
            q[:, :, :p], k[:, :, :p], v[:, :, :p], output_scale=d ** -0.5
        )
        sk0 = k[:, :, :p].float()
        sv0 = v[:, :, :p].float()
        if p < slots:
            sk0 = F.pad(sk0, (0, 0, 0, slots - p))
            sv0 = F.pad(sv0, (0, 0, 0, slots - p))
        l0 = torch.ones((b, h, slots), device=q.device, dtype=torch.float32)
        if p == n:
            return _restore_shape(prefix, ndim), LinearAttentionState(sk0, sv0, l0)
        suffix, state = fast_static_abc_state_attention(
            q[:, :, p:], k[:, :, p:], v[:, :, p:], sk0, sv0, l0,
            log_decay=None if log_decay is None else log_decay[:, :, p:],
            routing_beta=routing_beta,
            routing_scale=routing_scale,
            output_final_state=output_final_state,
        )
        return _restore_shape(torch.cat((prefix, suffix), dim=2), ndim), LinearAttentionState(
            state.sk, state.sv, state.l
        )

    sk0 = initial_sk
    sv0 = initial_sk if initial_sv is None else initial_sv
    if sk0.shape[0] == 1 and b != 1:
        sk0 = sk0.expand(b, -1, -1, -1)
    if sv0.shape[0] == 1 and b != 1:
        sv0 = sv0.expand(b, -1, -1, -1)
    if initial_l is None:
        l0 = torch.ones((b, h, slots), device=q.device, dtype=torch.float32)
    else:
        l0 = initial_l.expand(b, -1, -1) if initial_l.shape[0] == 1 and b != 1 else initial_l
    out, state = fast_static_abc_state_attention(
        q, k, v, sk0, sv0, l0,
        log_decay=log_decay,
        routing_beta=routing_beta,
        routing_scale=routing_scale,
        output_final_state=output_final_state,
    )
    return _restore_shape(out, ndim), LinearAttentionState(state.sk, state.sv, state.l)


def triton_gated_state_attention_fast_train(
    q, k, v=None, *, log_decay, **kwargs
):
    """Fast gated RSA; ``log_decay=log(alpha)`` has shape ``[B,H,T]``."""
    return triton_state_attention_fast_train(
        q, k, v, log_decay=log_decay, **kwargs
    )


# =============================================================================
# Mathematical manual-backward validation (works on CPU)
# =============================================================================

def run_manual_backward_validation() -> None:
    print("=" * 104)
    print("MANUAL REVERSE-TIME BPTT vs PYTORCH AUTOGRAD (CPU float64)")
    print("=" * 104)
    torch.manual_seed(17)
    b, h, tlen, m, d = 1, 2, 6, 4, 5

    for mode in ("softmax", "hard", "st-hard"):
        q = torch.randn(b, h, tlen, d, dtype=torch.float64, requires_grad=True)
        k = torch.randn_like(q, requires_grad=True)
        v = torch.randn_like(q, requires_grad=True)
        sk0 = torch.randn(b, h, m, d, dtype=torch.float64, requires_grad=True)
        sv0 = torch.randn_like(sk0, requires_grad=True)
        l0 = (torch.rand(b, h, m, dtype=torch.float64) + 1.0).requires_grad_()

        out, skf, svf, lf, ft = torch_recurrent_suffix(
            q, k, v, sk0, sv0, l0,
            routing_mode=mode,
            routing_beta=0.7,
            routing_scale=0.6,
            output_scale=0.8,
            return_tape=True,
        )

        go = torch.randn_like(out)
        gskf = torch.randn_like(skf)
        gsvf = torch.randn_like(svf)
        glf = torch.randn_like(lf)
        loss = (out * go).sum() + (skf * gskf).sum() + (svf * gsvf).sum() + (lf * glf).sum()
        grads_auto = torch.autograd.grad(loss, (q, k, v, sk0, sv0, l0))

        grads_man = torch_manual_suffix_backward(
            q.detach(), k.detach(), v.detach(),
            skf.detach(), svf.detach(), lf.detach(), ft.detach(),
            go.detach(), gskf.detach(), gsvf.detach(), glf.detach(),
            routing_mode=mode,
            routing_beta=0.7,
            routing_scale=0.6,
            output_scale=0.8,
        )

        print(f"\n{mode}")
        for name, gm, ga in zip(("dQ", "dK", "dV", "dSK0", "dSV0", "dL0"), grads_man, grads_auto):
            mx, rel = _error_stats(gm, ga)
            print(f"  {name:5s}: max_abs={mx:.3e}  rel_rmse={rel:.3e}")
            if mx > 1e-9 or rel > 1e-9:
                raise AssertionError(f"manual backward mismatch for {mode}/{name}")

    print("\nManual backward derivation validated for softmax, hard and ST-hard.")


# =============================================================================
# GPU correctness tests
# =============================================================================

def _make_loss(out, state, go, gsk, gsv, gl):
    # Use explicit random upstream gradients so every returned quantity is tested.
    return (
        (out.float() * go).sum()
        + (state.sk * gsk).sum()
        + (state.sv * gsv).sum()
        + (state.l * gl).sum()
    )


def _temporal_grad_report(gk_ref, gk_tri, bins: int):
    """Report RMS dK magnitude by time bin; useful for recurrent BPTT."""
    n = gk_ref.shape[2]
    bins = max(1, min(bins, n))
    print("\nTemporal dK gradient profile (RMS over B,H,time,D):")
    print(f"{'bin':>7} {'tokens':>14} {'torch-rms':>14} {'triton-rms':>14} {'ratio':>10}")
    print("-" * 68)
    for i in range(bins):
        s = i * n // bins
        e = (i + 1) * n // bins
        rr = gk_ref[:, :, s:e].float().square().mean().sqrt().item()
        tt = gk_tri[:, :, s:e].float().square().mean().sqrt().item()
        ratio = tt / max(rr, 1e-20)
        print(f"{i:7d} {f'{s}:{e}':>14} {rr:14.5e} {tt:14.5e} {ratio:10.4f}")


def run_gpu_correctness(args):
    if not TRITON_AVAILABLE or not torch.cuda.is_available():
        print("GPU Triton correctness skipped: Triton/CUDA unavailable.")
        if TRITON_IMPORT_ERROR is not None:
            print(f"Triton import error: {TRITON_IMPORT_ERROR!r}")
        return

    device = torch.device(args.test_device)
    if device.type != "cuda":
        print("GPU Triton correctness skipped because --test-device is not cuda.")
        return

    dtype = _resolve_dtype(args.test_dtype)
    rscale = _resolve_scale(args.routing_scale, args.test_dim)
    oscale = _resolve_scale(args.output_scale, args.test_dim)
    atol0, rtol0 = _default_tol(dtype)
    atol = args.atol if args.atol is not None else atol0
    rtol = args.rtol if args.rtol is not None else rtol0

    print("=" * 120)
    print("TRITON TRAINING CORRECTNESS vs PYTORCH AUTOGRAD")
    print("=" * 120)
    print(
        f"dtype={dtype}, B={args.test_batch}, H={args.test_heads}, N={args.test_seq_len}, "
        f"D={args.test_dim}, M={args.test_slots}, chunk={args.test_chunk}, "
        f"routing={args.routing_mode}"
    )

    # ------------------------------------------------------------------
    # Low-level recurrent-suffix test: directly validates dS0/dl0 in
    # addition to dQ/dK/dV.  This isolates the Triton BPTT kernel from the
    # ordinary-PyTorch global-token bootstrap.
    # ------------------------------------------------------------------
    t_suffix = max(4, min(2 * args.test_chunk, max(4, args.test_seq_len - args.test_slots)))
    g0 = torch.Generator(device=device)
    g0.manual_seed(args.seed + 7)
    qs0 = torch.randn(args.test_batch, args.test_heads, t_suffix, args.test_dim, device=device, dtype=dtype, generator=g0)
    ks0 = torch.randn_like(qs0)
    vs0 = torch.randn_like(qs0)
    sk00 = torch.randn(args.test_batch, args.test_heads, args.test_slots, args.test_dim, device=device, dtype=torch.float32, generator=g0)
    sv00 = torch.randn_like(sk00)
    l00 = torch.rand(args.test_batch, args.test_heads, args.test_slots, device=device, dtype=torch.float32, generator=g0) + 1.0

    ref_inputs = tuple(_clone_detach_req(x) for x in (qs0, ks0, vs0, sk00, sv00, l00))
    tri_inputs = tuple(_clone_detach_req(x) for x in (qs0, ks0, vs0, sk00, sv00, l00))
    ro, rsk, rsv, rl = torch_recurrent_suffix(
        *ref_inputs, routing_mode=args.routing_mode, routing_beta=args.routing_beta,
        routing_scale=rscale, output_scale=oscale
    )
    to, tsk, tsv, tl_ = triton_recurrent_suffix_autograd(
        *tri_inputs, chunk_size=args.test_chunk, routing_mode=args.routing_mode,
        routing_beta=args.routing_beta, routing_scale=rscale, output_scale=oscale
    )
    ug = torch.Generator(device=device); ug.manual_seed(args.seed + 8)
    uo = torch.randn(ro.shape, device=device, dtype=torch.float32, generator=ug)
    usk = torch.randn(rsk.shape, device=device, dtype=torch.float32, generator=ug) * 0.1
    usv = torch.randn(rsv.shape, device=device, dtype=torch.float32, generator=ug) * 0.1
    ul = torch.randn(rl.shape, device=device, dtype=torch.float32, generator=ug) * 0.1
    rloss = (ro.float()*uo).sum() + (rsk*usk).sum() + (rsv*usv).sum() + (rl*ul).sum()
    tloss = (to.float()*uo).sum() + (tsk*usk).sum() + (tsv*usv).sum() + (tl_*ul).sum()
    rgrads = torch.autograd.grad(rloss, ref_inputs)
    tgrads = torch.autograd.grad(tloss, tri_inputs)
    print("\nLow-level suffix backward (direct state-gradient check):")
    for nm, tg, rg in zip(("dQ","dK","dV","dSK0","dSV0","dL0"), tgrads, rgrads):
        mx, rel = _error_stats(tg, rg)
        print(f"  {nm:5s}: max_abs={mx:.3e}  rel_rmse={rel:.3e}")

    q0, k0, v0 = _make_random_qkv(
        b=args.test_batch, h=args.test_heads, n=args.test_seq_len, d=args.test_dim,
        device=device, dtype=dtype, seed=args.seed, tie_kv=False,
    )

    q_ref, k_ref, v_ref = map(_clone_detach_req, (q0, k0, v0))
    q_tri, k_tri, v_tri = map(_clone_detach_req, (q0, k0, v0))

    out_ref, st_ref = torch_state_attention_train(
        q_ref, k_ref, v_ref,
        slots=args.test_slots,
        routing_mode=args.routing_mode,
        routing_beta=args.routing_beta,
        routing_scale=rscale,
        output_scale=oscale,
    )
    out_tri, st_tri = triton_state_attention_train(
        q_tri, k_tri, v_tri,
        slots=args.test_slots,
        chunk_size=args.test_chunk,
        routing_mode=args.routing_mode,
        routing_beta=args.routing_beta,
        routing_scale=rscale,
        output_scale=oscale,
    )

    g = torch.Generator(device=device)
    g.manual_seed(args.seed + 99)
    go = torch.randn(out_ref.shape, device=device, dtype=torch.float32, generator=g)
    gsk = torch.randn(st_ref.sk.shape, device=device, dtype=torch.float32, generator=g) * 0.1
    gsv = torch.randn(st_ref.sv.shape, device=device, dtype=torch.float32, generator=g) * 0.1
    gl = torch.randn(st_ref.l.shape, device=device, dtype=torch.float32, generator=g) * 0.1

    loss_ref = _make_loss(out_ref, st_ref, go, gsk, gsv, gl)
    loss_tri = _make_loss(out_tri, st_tri, go, gsk, gsv, gl)
    grad_ref = torch.autograd.grad(loss_ref, (q_ref, k_ref, v_ref))
    grad_tri = torch.autograd.grad(loss_tri, (q_tri, k_tri, v_tri))
    torch.cuda.synchronize()

    print("\nForward/final-state:")
    for name, a, b in (
        ("O", out_tri, out_ref), ("SK", st_tri.sk, st_ref.sk),
        ("SV", st_tri.sv, st_ref.sv), ("L", st_tri.l, st_ref.l),
    ):
        mx, rel = _error_stats(a, b)
        print(f"  {name:3s}: max_abs={mx:.3e}  rel_rmse={rel:.3e}")

    print("\nBackward:")
    for name, a, b in zip(("dQ", "dK", "dV"), grad_tri, grad_ref):
        mx, rel = _error_stats(a, b)
        print(f"  {name:3s}: max_abs={mx:.3e}  rel_rmse={rel:.3e}")
        if not torch.allclose(a, b, atol=atol, rtol=rtol):
            print(f"  WARNING: {name} exceeds configured allclose tolerance atol={atol}, rtol={rtol}")

    _temporal_grad_report(grad_ref[1], grad_tri[1], args.grad_time_bins)

    # Tied K=V path: PyTorch should sum the two custom-input gradients into the
    # single shared tensor automatically.
    if args.test_tied_kv:
        print("\nTied K=V gradient check:")
        qx = _clone_detach_req(q0)
        kx = _clone_detach_req(k0)
        qy = _clone_detach_req(q0)
        ky = _clone_detach_req(k0)
        ro, rs = torch_state_attention_train(
            qx, kx, kx, slots=args.test_slots,
            routing_mode=args.routing_mode, routing_beta=args.routing_beta,
            routing_scale=rscale, output_scale=oscale,
        )
        to, ts = triton_state_attention_train(
            qy, ky, ky, slots=args.test_slots, chunk_size=args.test_chunk,
            routing_mode=args.routing_mode, routing_beta=args.routing_beta,
            routing_scale=rscale, output_scale=oscale,
        )
        lr = _make_loss(ro, rs, go, gsk, gsv, gl)
        lt = _make_loss(to, ts, go, gsk, gsv, gl)
        _, gkr = torch.autograd.grad(lr, (qx, kx))
        _, gkt = torch.autograd.grad(lt, (qy, ky))
        mx, rel = _error_stats(gkt, gkr)
        print(f"  shared dK/dV: max_abs={mx:.3e} rel_rmse={rel:.3e}")

    if args.projection_grad_test:
        run_projection_gradient_test(args, dtype, rscale, oscale)


def run_projection_gradient_test(args, dtype, rscale, oscale):
    """Compare dW_Q/dW_K/dW_V after time reduction through linear maps."""
    print("\nProjection-parameter gradient check (includes time accumulation):")
    device = torch.device("cuda")
    b = args.test_batch
    n = args.test_seq_len
    h = args.test_heads
    d = args.test_dim
    e = args.proj_dim
    g = torch.Generator(device=device)
    g.manual_seed(args.seed + 123)

    x0 = torch.randn(b, n, e, device=device, dtype=dtype, generator=g)
    wq0 = torch.randn(e, h * d, device=device, dtype=dtype, generator=g) / math.sqrt(e)
    wk0 = torch.randn_like(wq0) / math.sqrt(e)
    wv0 = torch.randn_like(wq0) / math.sqrt(e)

    def make_branch(triton_path: bool):
        x = _clone_detach_req(x0)
        wq = _clone_detach_req(wq0)
        wk = _clone_detach_req(wk0)
        wv = _clone_detach_req(wv0)

        def project(w):
            z = x @ w
            return z.view(b, n, h, d).permute(0, 2, 1, 3).contiguous()

        q, k, v = project(wq), project(wk), project(wv)
        if triton_path:
            out, st = triton_state_attention_train(
                q, k, v, slots=args.test_slots, chunk_size=args.test_chunk,
                routing_mode=args.routing_mode, routing_beta=args.routing_beta,
                routing_scale=rscale, output_scale=oscale,
            )
        else:
            out, st = torch_state_attention_train(
                q, k, v, slots=args.test_slots,
                routing_mode=args.routing_mode, routing_beta=args.routing_beta,
                routing_scale=rscale, output_scale=oscale,
            )
        return x, wq, wk, wv, out, st

    br = make_branch(False)
    bt = make_branch(True)
    target = torch.randn(br[4].shape, device=device, dtype=torch.float32, generator=g)
    sgk = torch.randn(br[5].sk.shape, device=device, dtype=torch.float32, generator=g) * 0.02
    sgv = torch.randn_like(sgk) * 0.02
    sgl = torch.randn(br[5].l.shape, device=device, dtype=torch.float32, generator=g) * 0.02
    lr = _make_loss(br[4], br[5], target, sgk, sgv, sgl)
    lt = _make_loss(bt[4], bt[5], target, sgk, sgv, sgl)
    gr = torch.autograd.grad(lr, br[:4])
    gt = torch.autograd.grad(lt, bt[:4])

    for name, a, b_ in zip(("dX", "dWq", "dWk", "dWv"), gt, gr):
        mx, rel = _error_stats(a, b_)
        print(f"  {name:4s}: max_abs={mx:.3e}  rel_rmse={rel:.3e}")


# =============================================================================
# Efficiency benchmark
# =============================================================================

def _bench_forward(fn, *, device, warmup, iters):
    for _ in range(warmup):
        fn()
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    _sync(device)
    return (time.perf_counter() - t0) / iters


def _bench_backward_graph(loss, inputs, *, device, warmup, iters):
    # Reuse one graph with retain_graph=True.  The Triton backward only reads
    # saved tensors, so repeated timing is safe.
    for _ in range(warmup):
        torch.autograd.grad(loss, inputs, retain_graph=True)
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        torch.autograd.grad(loss, inputs, retain_graph=True)
    _sync(device)
    return (time.perf_counter() - t0) / iters


def _bench_train_step(build_fn, *, device, warmup, iters):
    for _ in range(warmup):
        loss = build_fn()
        loss.backward()
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        loss = build_fn()
        loss.backward()
    _sync(device)
    return (time.perf_counter() - t0) / iters


def _training_tape_mib(*, b, h, n, m, d, slots, chunk):
    t = max(0, n - min(slots, n))
    nc = (t + chunk - 1) // chunk if t else 0
    route = b * h * t * m * 4
    boundary = nc * b * h * (2 * m * d + m) * 4
    return route / 2**20, boundary / 2**20


def run_benchmark(args):
    if not TRITON_AVAILABLE or not torch.cuda.is_available():
        print("Benchmark requires CUDA + Triton; unavailable in this environment.")
        return
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("Triton benchmark requires --device cuda")
    dtype = _resolve_dtype(args.dtype)
    rscale = _resolve_scale(args.routing_scale, args.dim)
    oscale = _resolve_scale(args.output_scale, args.dim)

    q0, k0, v0 = _make_random_qkv(
        b=args.batch, h=args.heads, n=args.seq_len, d=args.dim,
        device=device, dtype=dtype, seed=args.seed, tie_kv=False,
    )

    print("=" * 132)
    print("FORWARD / BACKWARD / TRAINING BENCHMARK")
    print("=" * 132)
    print(
        f"dtype={dtype}, B={args.batch}, H={args.heads}, N={args.seq_len}, "
        f"D={args.dim}, M={args.slots}, routing={args.routing_mode}"
    )
    print(
        f"{'chunk':>7} {'torch-fwd':>11} {'tri-fwd':>11} {'fwd-x':>8} "
        f"{'torch-bwd':>11} {'tri-bwd':>11} {'bwd-x':>8} "
        f"{'torch-train':>12} {'tri-train':>12} {'train-x':>9} "
        f"{'routeMB':>9} {'boundMB':>9}"
    )
    print("-" * 132)

    # Torch timings do not depend on chunk, but we repeat construction per row
    # to keep graph shapes/measurement symmetric and simple.
    for chunk in args.chunks:
        # -------------------------- forward timing --------------------------
        qf, kf, vf = q0.detach(), k0.detach(), v0.detach()
        torch_fwd_fn = lambda: torch_state_attention_train(
            qf, kf, vf, slots=args.slots,
            routing_mode=args.routing_mode, routing_beta=args.routing_beta,
            routing_scale=rscale, output_scale=oscale,
        )
        tri_fwd_fn = lambda: triton_state_attention_train(
            qf, kf, vf, slots=args.slots, chunk_size=chunk,
            routing_mode=args.routing_mode, routing_beta=args.routing_beta,
            routing_scale=rscale, output_scale=oscale,
        )
        tf = _bench_forward(torch_fwd_fn, device=device, warmup=args.torch_warmup, iters=args.torch_iters)
        xf = _bench_forward(tri_fwd_fn, device=device, warmup=args.warmup, iters=args.iters)

        # ------------------------- backward-only timing ---------------------
        qr, kr, vr = map(_clone_detach_req, (q0, k0, v0))
        tr_out, tr_st = torch_state_attention_train(
            qr, kr, vr, slots=args.slots,
            routing_mode=args.routing_mode, routing_beta=args.routing_beta,
            routing_scale=rscale, output_scale=oscale,
        )
        loss_r = tr_out.float().square().mean() + 1e-4 * (tr_st.sk.square().mean() + tr_st.sv.square().mean())

        qt, kt, vt = map(_clone_detach_req, (q0, k0, v0))
        ti_out, ti_st = triton_state_attention_train(
            qt, kt, vt, slots=args.slots, chunk_size=chunk,
            routing_mode=args.routing_mode, routing_beta=args.routing_beta,
            routing_scale=rscale, output_scale=oscale,
        )
        loss_t = ti_out.float().square().mean() + 1e-4 * (ti_st.sk.square().mean() + ti_st.sv.square().mean())

        tb = _bench_backward_graph(loss_r, (qr, kr, vr), device=device, warmup=args.torch_warmup, iters=args.torch_iters)
        xb = _bench_backward_graph(loss_t, (qt, kt, vt), device=device, warmup=args.warmup, iters=args.iters)

        # ----------------------- fresh fwd+bwd timing -----------------------
        def torch_build():
            q = q0.detach().requires_grad_(True)
            k = k0.detach().requires_grad_(True)
            v = v0.detach().requires_grad_(True)
            o, st = torch_state_attention_train(
                q, k, v, slots=args.slots,
                routing_mode=args.routing_mode, routing_beta=args.routing_beta,
                routing_scale=rscale, output_scale=oscale,
            )
            return o.float().square().mean() + 1e-4 * (st.sk.square().mean() + st.sv.square().mean())

        def tri_build():
            q = q0.detach().requires_grad_(True)
            k = k0.detach().requires_grad_(True)
            v = v0.detach().requires_grad_(True)
            o, st = triton_state_attention_train(
                q, k, v, slots=args.slots, chunk_size=chunk,
                routing_mode=args.routing_mode, routing_beta=args.routing_beta,
                routing_scale=rscale, output_scale=oscale,
            )
            return o.float().square().mean() + 1e-4 * (st.sk.square().mean() + st.sv.square().mean())

        ttrain = _bench_train_step(torch_build, device=device, warmup=args.torch_warmup, iters=args.torch_iters)
        xtrain = _bench_train_step(tri_build, device=device, warmup=args.warmup, iters=args.iters)

        route_mb, bound_mb = _training_tape_mib(
            b=args.batch, h=args.heads, n=args.seq_len, m=args.slots, d=args.dim,
            slots=args.slots, chunk=chunk,
        )

        print(
            f"{chunk:7d} {tf*1e3:11.3f} {xf*1e3:11.3f} {tf/xf:8.2f} "
            f"{tb*1e3:11.3f} {xb*1e3:11.3f} {tb/xb:8.2f} "
            f"{ttrain*1e3:12.3f} {xtrain*1e3:12.3f} {ttrain/xtrain:9.2f} "
            f"{route_mb:9.1f} {bound_mb:9.1f}"
        )

    print("\nNotes:")
    print("  * tri-fwd above is TRAINING forward, so it writes routing + boundary tapes.")
    print("  * backward keeps dS^K/dS^V in FP32 and scans time in reverse.")
    print("  * routeMB + boundMB are the main saved-tape costs; full N*M*D states are NOT saved.")



# =============================================================================
# V3: Stateful inference / KV-cache interface
# =============================================================================

@dataclass
class LinearAttentionCache:
    """Persistent state used as a linear-attention KV cache.

    Unlike standard attention, history is NOT stored as O(T*D) raw K/V.
    The persistent cache is only:

        sk: [B,H,M,D] FP32
        sv: [B,H,M,D] FP32
        l : [B,H,M]   FP32

    Metadata:
        seq_len:
            Number of tokens already consumed by this cache.

        bootstrap_filled:
            Number of the first M "global-token" slots that have been filled
            directly by raw K/V.  Before this reaches M, new tokens continue
            to fill the remaining slots losslessly.  Once it reaches M, every
            subsequent token uses the recurrent state update.

    This makes the cache valid even when the first prefill has fewer than M
    tokens and generation later continues token by token.
    """
    sk: torch.Tensor
    sv: torch.Tensor
    l: torch.Tensor
    seq_len: int = 0
    bootstrap_filled: int = 0

    @property
    def slots(self) -> int:
        return int(self.sk.shape[-2])

    @property
    def batch_size(self) -> int:
        return int(self.sk.shape[0])

    @property
    def num_heads(self) -> int:
        return int(self.sk.shape[1])

    @property
    def head_dim(self) -> int:
        return int(self.sk.shape[-1])

    @property
    def is_recurrent_ready(self) -> bool:
        return self.bootstrap_filled >= self.slots

    def clone(self) -> "LinearAttentionCache":
        return LinearAttentionCache(
            self.sk.clone(),
            self.sv.clone(),
            self.l.clone(),
            seq_len=int(self.seq_len),
            bootstrap_filled=int(self.bootstrap_filled),
        )

    def detach(self) -> "LinearAttentionCache":
        return LinearAttentionCache(
            self.sk.detach(),
            self.sv.detach(),
            self.l.detach(),
            seq_len=int(self.seq_len),
            bootstrap_filled=int(self.bootstrap_filled),
        )

    def as_state(self) -> LinearAttentionState:
        return LinearAttentionState(self.sk, self.sv, self.l)


def make_empty_state_cache(
    *,
    batch_size: int,
    num_heads: int,
    slots: int,
    head_dim: int,
    device,
    bootstrap_l: float = 1.0,
) -> LinearAttentionCache:
    """Allocate an empty persistent cache.

    S^K/S^V start at zero.  l is initialized to bootstrap_l (normally 1), but
    l of an unfilled slot is ignored until the global-token bootstrap reaches
    that slot.
    """
    if slots <= 0:
        raise ValueError("slots must be positive.")
    if bootstrap_l <= 0:
        raise ValueError("bootstrap_l must be > 0.")

    sk = torch.zeros(
        batch_size, num_heads, slots, head_dim,
        device=device, dtype=torch.float32,
    )
    sv = torch.zeros_like(sk)
    l = torch.full(
        (batch_size, num_heads, slots),
        float(bootstrap_l),
        device=device, dtype=torch.float32,
    )
    return LinearAttentionCache(sk, sv, l, seq_len=0, bootstrap_filled=0)


def cache_from_state(
    state: LinearAttentionState,
    *,
    seq_len: int,
    bootstrap_filled: Optional[int] = None,
    clone: bool = False,
) -> LinearAttentionCache:
    """Wrap a previously saved state as a reusable generation cache.

    For a normal post-prefill recurrent state, leave bootstrap_filled=None and
    it defaults to all slots being initialized.
    """
    sk = state.sk.clone() if clone else state.sk
    sv = state.sv.clone() if clone else state.sv
    l = state.l.clone() if clone else state.l
    m = int(sk.shape[-2])
    if bootstrap_filled is None:
        bootstrap_filled = m
    return LinearAttentionCache(
        sk, sv, l,
        seq_len=int(seq_len),
        bootstrap_filled=int(bootstrap_filled),
    )


def _validate_cache_for_qkv(
    cache: LinearAttentionCache,
    q4: torch.Tensor,
    *,
    slots: int,
):
    b, h, _, d = q4.shape
    if cache.sk.shape != (b, h, slots, d):
        raise ValueError(
            f"cache.sk shape={tuple(cache.sk.shape)}, expected "
            f"{(b, h, slots, d)}"
        )
    if cache.sv.shape != cache.sk.shape:
        raise ValueError("cache.sv must match cache.sk.")
    if cache.l.shape != (b, h, slots):
        raise ValueError(
            f"cache.l shape={tuple(cache.l.shape)}, expected {(b,h,slots)}"
        )
    if cache.sk.dtype != torch.float32 or cache.sv.dtype != torch.float32:
        raise ValueError("State cache SK/SV must be FP32 in V3.")
    if cache.l.dtype != torch.float32:
        raise ValueError("State cache l must be FP32 in V3.")
    if cache.bootstrap_filled < 0 or cache.bootstrap_filled > slots:
        raise ValueError("Invalid cache.bootstrap_filled.")


@torch.no_grad()
def _torch_cache_bootstrap_append_inplace(
    q4: torch.Tensor,
    k4: torch.Tensor,
    v4: torch.Tensor,
    cache: LinearAttentionCache,
    *,
    output_scale: float,
) -> torch.Tensor:
    """Append tokens while the M exact/global slots are not yet full.

    Each new token is copied directly to the next slot:
        S^K[j] = k_t, S^V[j] = v_t, l[j] = 1.

    The output for that token attends exactly to all raw global slots filled so
    far, which is equivalent to dense causal attention over the prefix.
    """
    if q4.shape[2] == 0:
        return q4.new_empty(q4.shape)

    m = cache.slots
    remaining = m - cache.bootstrap_filled
    take = min(int(q4.shape[2]), remaining)
    if take <= 0:
        return q4.new_empty((*q4.shape[:2], 0, q4.shape[-1]))

    outs = []
    for i in range(take):
        slot = cache.bootstrap_filled
        kt = k4[:, :, i].float()
        vt = v4[:, :, i].float()
        qt = q4[:, :, i].float()

        cache.sk[:, :, slot, :].copy_(kt)
        cache.sv[:, :, slot, :].copy_(vt)
        # User-requested default: every exact initial/global token has l=1.
        cache.l[:, :, slot].fill_(1.0)
        cache.bootstrap_filled += 1
        cache.seq_len += 1

        active = cache.bootstrap_filled
        sk_active = cache.sk[:, :, :active, :]
        sv_active = cache.sv[:, :, :active, :]

        scores = torch.einsum(
            "bhd,bhmd->bhm", qt, sk_active
        ) * float(output_scale)
        a = torch.softmax(scores, dim=-1)
        ot = torch.einsum("bhm,bhmd->bhd", a, sv_active)
        outs.append(ot.to(q4.dtype))

    return torch.stack(outs, dim=2)


@torch.no_grad()
def _torch_cache_recurrent_append_inplace(
    q4: torch.Tensor,
    k4: torch.Tensor,
    v4: torch.Tensor,
    cache: LinearAttentionCache,
    *,
    routing_mode: str,
    routing_beta: float,
    routing_scale: float,
    output_scale: float,
) -> torch.Tensor:
    """Exact recurrent append from an already initialized state cache.

    No historical Q/K/V are read.  Complexity depends only on the NEW tokens
    and fixed state size M*D.
    """
    if q4.shape[2] == 0:
        return q4.new_empty(q4.shape)
    if not cache.is_recurrent_ready:
        raise ValueError(
            "Recurrent append requires bootstrap_filled == slots."
        )

    sk, sv, l = cache.sk, cache.sv, cache.l
    outs = []

    for t in range(q4.shape[2]):
        qt = q4[:, :, t].float()
        kt = k4[:, :, t].float()
        vt = v4[:, :, t].float()

        f = _torch_route(
            kt, sk,
            mode=routing_mode,
            beta=routing_beta,
            scale=routing_scale,
        ).float()

        # Numerator form exactly matches the mathematical state definition.
        l_new = l + f
        sk_new = (
            l[..., None] * sk + f[..., None] * kt[:, :, None, :]
        ) / l_new[..., None]
        sv_new = (
            l[..., None] * sv + f[..., None] * vt[:, :, None, :]
        ) / l_new[..., None]

        sk.copy_(sk_new)
        sv.copy_(sv_new)
        l.copy_(l_new)

        scores = torch.einsum(
            "bhd,bhmd->bhm", qt, sk
        ) * float(output_scale)
        a = torch.softmax(scores, dim=-1)
        ot = torch.einsum("bhm,bhmd->bhd", a, sv)
        outs.append(ot.to(q4.dtype))

    cache.seq_len += int(q4.shape[2])
    return torch.stack(outs, dim=2)


@torch.no_grad()
def torch_state_attention_cache(
    q: torch.Tensor,
    k: torch.Tensor,
    v: Optional[torch.Tensor] = None,
    *,
    cache: Optional[LinearAttentionCache] = None,
    slots: int,
    routing_mode: str = "softmax",
    routing_beta: float = 1.0,
    routing_scale: float = 1.0,
    output_scale: float = 1.0,
    bootstrap_l: float = 1.0,
    inplace: bool = True,
):
    """Stateful PyTorch inference API for prefill and generation.

    First call:
        out, cache = torch_state_attention_cache(
            q_prefill, k_prefill, v_prefill, cache=None, slots=M
        )

    Generation:
        out_new, cache = torch_state_attention_cache(
            q_new, k_new, v_new, cache=cache, slots=M
        )

    Only q_new/k_new/v_new are processed on later calls; history is represented
    exclusively by cache.SK/cache.SV/cache.l.

    If inplace=False, the input cache is cloned before being updated.
    """
    q4, k4, v4, ndim = _canonicalize_qkv(q, k, v)
    b, h, tnew, d = q4.shape

    if cache is None:
        cache = make_empty_state_cache(
            batch_size=b, num_heads=h, slots=slots, head_dim=d,
            device=q4.device, bootstrap_l=bootstrap_l,
        )
    else:
        _validate_cache_for_qkv(cache, q4, slots=slots)
        if not inplace:
            cache = cache.clone()

    parts = []
    offset = 0

    if cache.bootstrap_filled < slots and offset < tnew:
        take = min(tnew, slots - cache.bootstrap_filled)
        ob = _torch_cache_bootstrap_append_inplace(
            q4[:, :, :take],
            k4[:, :, :take],
            v4[:, :, :take],
            cache,
            output_scale=output_scale,
        )
        parts.append(ob)
        offset += take

    if offset < tnew:
        orc = _torch_cache_recurrent_append_inplace(
            q4[:, :, offset:],
            k4[:, :, offset:],
            v4[:, :, offset:],
            cache,
            routing_mode=routing_mode,
            routing_beta=routing_beta,
            routing_scale=routing_scale,
            output_scale=output_scale,
        )
        parts.append(orc)

    if parts:
        out4 = torch.cat(parts, dim=2)
    else:
        out4 = q4.new_empty(q4.shape)

    return _restore_shape(out4, ndim), cache


def torch_state_attention_from_state(
    q, k, v,
    state: LinearAttentionState,
    *,
    seq_len: int,
    routing_mode="softmax",
    routing_beta=1.0,
    routing_scale=1.0,
    output_scale=1.0,
    inplace=True,
):
    """Direct recurrent continuation from a saved state (no bootstrap).

    Useful when the caller persists only (SK,SV,l) as its model KV cache.
    """
    cache = cache_from_state(
        state,
        seq_len=seq_len,
        bootstrap_filled=state.sk.shape[-2],
        clone=not inplace,
    )
    return torch_state_attention_cache(
        q, k, v,
        cache=cache,
        slots=state.sk.shape[-2],
        routing_mode=routing_mode,
        routing_beta=routing_beta,
        routing_scale=routing_scale,
        output_scale=output_scale,
        inplace=True,
    )


# =============================================================================
# Lightweight Triton inference-cache kernel (no training tapes/checkpoints)
# =============================================================================

if TRITON_AVAILABLE:

    @triton.jit
    def _cache_fwd_chunk_kernel(
        Q, K, V, O,
        SK, SV, L,
        START,
        T: tl.constexpr,
        M: tl.constexpr,
        D: tl.constexpr,
        CHUNK_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ROUTING_MODE: tl.constexpr,  # 0 softmax; 1 hard; 2 ST-hard=>hard fwd
        ROUTING_BETA: tl.constexpr,
        ROUTING_SCALE: tl.constexpr,
        OUTPUT_SCALE: tl.constexpr,
    ):
        """Exact stateful recurrent append.

        One program owns one (batch, head) stream.  SK/SV/l are loaded once,
        all NEW tokens in this chunk are consumed serially inside the kernel,
        then the updated cache is written back exactly once.
        """
        bh = tl.program_id(0)

        offs_m = tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < M
        mask_d = offs_d < D
        mask_md = mask_m[:, None] & mask_d[None, :]

        state_base = bh * M * D
        l_base = bh * M

        sk_ptr = SK + state_base + offs_m[:, None] * D + offs_d[None, :]
        sv_ptr = SV + state_base + offs_m[:, None] * D + offs_d[None, :]
        l_ptr = L + l_base + offs_m

        sk = tl.load(sk_ptr, mask=mask_md, other=0.0).to(tl.float32)
        sv = tl.load(sv_ptr, mask=mask_md, other=0.0).to(tl.float32)
        l = tl.load(l_ptr, mask=mask_m, other=1.0).to(tl.float32)

        token_bh_base = bh * T * D

        for local_t in tl.range(0, CHUNK_SIZE):
            t = START + local_t
            token_base = token_bh_base + t * D

            qt = tl.load(
                Q + token_base + offs_d,
                mask=mask_d, other=0.0,
            ).to(tl.float32)
            kt = tl.load(
                K + token_base + offs_d,
                mask=mask_d, other=0.0,
            ).to(tl.float32)
            vt = tl.load(
                V + token_base + offs_d,
                mask=mask_d, other=0.0,
            ).to(tl.float32)

            logits = tl.sum(
                sk * kt[None, :], axis=1
            ) * (ROUTING_BETA * ROUTING_SCALE)
            logits = tl.where(mask_m, logits, -float("inf"))

            if ROUTING_MODE == 0:
                mx = tl.max(logits, axis=0)
                num = tl.exp(logits - mx)
                num = tl.where(mask_m, num, 0.0)
                f = num / tl.sum(num, axis=0)
            else:
                winner = tl.argmax(logits, axis=0)
                f = tl.where(
                    (offs_m == winner) & mask_m, 1.0, 0.0
                )

            l_new = l + f
            alpha = f / l_new
            sk = (
                sk * (1.0 - alpha)[:, None]
                + alpha[:, None] * kt[None, :]
            )
            sv = (
                sv * (1.0 - alpha)[:, None]
                + alpha[:, None] * vt[None, :]
            )
            l = l_new

            out_logits = tl.sum(
                sk * qt[None, :], axis=1
            ) * OUTPUT_SCALE
            out_logits = tl.where(
                mask_m, out_logits, -float("inf")
            )
            omx = tl.max(out_logits, axis=0)
            onum = tl.exp(out_logits - omx)
            onum = tl.where(mask_m, onum, 0.0)
            a = onum / tl.sum(onum, axis=0)
            out = tl.sum(a[:, None] * sv, axis=0)

            tl.store(
                O + token_base + offs_d,
                out, mask=mask_d,
            )

        # Persist exactly the state needed by future generation calls.
        tl.store(sk_ptr, sk, mask=mask_md)
        tl.store(sv_ptr, sv, mask=mask_md)
        tl.store(l_ptr, l, mask=mask_m)


@torch.no_grad()
def _triton_cache_recurrent_append_inplace(
    q4: torch.Tensor,
    k4: torch.Tensor,
    v4: torch.Tensor,
    cache: LinearAttentionCache,
    *,
    chunk_size: int,
    routing_mode: str,
    routing_beta: float,
    routing_scale: float,
    output_scale: float,
) -> torch.Tensor:
    _require_triton_cuda(q4)
    if q4.ndim != 4:
        raise ValueError("Expected q/k/v [B,H,T,D].")
    if not cache.is_recurrent_ready:
        raise ValueError("Triton recurrent cache requires all slots filled.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    b, h, tnew, d = q4.shape
    m = cache.slots

    if tnew == 0:
        return q4.new_empty(q4.shape)
    if m > 128 or d > 128:
        raise ValueError(
            "Current Triton cache kernel supports M,D<=128; <=64 recommended."
        )

    # State tensors themselves ARE the mutable KV cache.  Do not clone.
    sk = cache.sk.contiguous()
    sv = cache.sv.contiguous()
    l = cache.l.contiguous()
    if sk.data_ptr() != cache.sk.data_ptr():
        raise ValueError("cache.sk must be contiguous for in-place Triton update.")
    if sv.data_ptr() != cache.sv.data_ptr():
        raise ValueError("cache.sv must be contiguous for in-place Triton update.")
    if l.data_ptr() != cache.l.data_ptr():
        raise ValueError("cache.l must be contiguous for in-place Triton update.")

    out = torch.empty_like(q4)
    bm = _next_power_of_2(m)
    bd = _next_power_of_2(d)
    nw = _recommended_num_warps(bm, bd, backward=False)
    rid = _route_id(routing_mode)

    for start in range(0, tnew, chunk_size):
        c = min(chunk_size, tnew - start)
        _cache_fwd_chunk_kernel[(b * h,)](
            q4, k4, v4, out,
            cache.sk, cache.sv, cache.l,
            start,
            T=tnew,
            M=m,
            D=d,
            CHUNK_SIZE=c,
            BLOCK_M=bm,
            BLOCK_D=bd,
            ROUTING_MODE=rid,
            ROUTING_BETA=float(routing_beta),
            ROUTING_SCALE=float(routing_scale),
            OUTPUT_SCALE=float(output_scale),
            num_warps=nw,
        )

    cache.seq_len += int(tnew)
    return out


@torch.no_grad()
def triton_state_attention_cache(
    q: torch.Tensor,
    k: torch.Tensor,
    v: Optional[torch.Tensor] = None,
    *,
    cache: Optional[LinearAttentionCache] = None,
    slots: int,
    chunk_size: int = 32,
    routing_mode: str = "softmax",
    routing_beta: float = 1.0,
    routing_scale: float = 1.0,
    output_scale: float = 1.0,
    bootstrap_l: float = 1.0,
    inplace: bool = True,
):
    """Stateful Triton inference API.

    Bootstrap/global-token filling is a one-time small PyTorch GPU operation.
    Once M slots are full, ALL recurrent prefill/decode updates use the
    lightweight Triton cache kernel and touch no historical K/V.

    This API intentionally mirrors torch_state_attention_cache exactly.
    """
    q4, k4, v4, ndim = _canonicalize_qkv(q, k, v)
    _require_triton_cuda(q4)
    b, h, tnew, d = q4.shape

    if cache is None:
        cache = make_empty_state_cache(
            batch_size=b, num_heads=h, slots=slots, head_dim=d,
            device=q4.device, bootstrap_l=bootstrap_l,
        )
    else:
        _validate_cache_for_qkv(cache, q4, slots=slots)
        if not inplace:
            cache = cache.clone()

    parts = []
    offset = 0

    # Lossless first-M global-token initialization.  This occurs only once per
    # sequence and is deliberately shared with the Torch reference.
    if cache.bootstrap_filled < slots and offset < tnew:
        take = min(tnew, slots - cache.bootstrap_filled)
        ob = _torch_cache_bootstrap_append_inplace(
            q4[:, :, :take],
            k4[:, :, :take],
            v4[:, :, :take],
            cache,
            output_scale=output_scale,
        )
        parts.append(ob)
        offset += take

    if offset < tnew:
        orc = _triton_cache_recurrent_append_inplace(
            q4[:, :, offset:],
            k4[:, :, offset:],
            v4[:, :, offset:],
            cache,
            chunk_size=chunk_size,
            routing_mode=routing_mode,
            routing_beta=routing_beta,
            routing_scale=routing_scale,
            output_scale=output_scale,
        )
        parts.append(orc)

    out4 = (
        torch.cat(parts, dim=2)
        if parts
        else q4.new_empty(q4.shape)
    )
    return _restore_shape(out4, ndim), cache


def triton_state_attention_from_state(
    q, k, v,
    state: LinearAttentionState,
    *,
    seq_len: int,
    chunk_size=32,
    routing_mode="softmax",
    routing_beta=1.0,
    routing_scale=1.0,
    output_scale=1.0,
    inplace=True,
):
    """Continue generation directly from a previously saved state."""
    cache = cache_from_state(
        state,
        seq_len=seq_len,
        bootstrap_filled=state.sk.shape[-2],
        clone=not inplace,
    )
    return triton_state_attention_cache(
        q, k, v,
        cache=cache,
        slots=state.sk.shape[-2],
        chunk_size=chunk_size,
        routing_mode=routing_mode,
        routing_beta=routing_beta,
        routing_scale=routing_scale,
        output_scale=output_scale,
        inplace=True,
    )


# =============================================================================
# Stateful-cache correctness tests
# =============================================================================

def _cache_state_errors(a: LinearAttentionCache, b: LinearAttentionCache):
    return {
        "sk": _error_stats(a.sk, b.sk),
        "sv": _error_stats(a.sv, b.sv),
        "l": _error_stats(a.l, b.l),
    }


def _split_lengths(total: int, slots: int):
    """Deterministic split pattern that intentionally crosses bootstrap M."""
    if total <= 1:
        return (total,)
    candidates = [
        1,
        max(1, min(slots // 2, total)),
        max(1, min(slots - 1, total)),
        1,
        3,
        7,
        16,
    ]
    result = []
    left = total
    for x in candidates:
        if left <= 0:
            break
        x = min(x, left)
        result.append(x)
        left -= x
    if left > 0:
        result.append(left)
    return tuple(result)


@torch.no_grad()
def _run_cache_stream(
    fn,
    q, k, v,
    *,
    slots,
    splits,
    chunk_size,
    routing_mode,
    routing_beta,
    routing_scale,
    output_scale,
):
    cache = None
    outs = []
    pos = 0
    for length in splits:
        if length <= 0:
            continue
        kwargs = dict(
            cache=cache,
            slots=slots,
            routing_mode=routing_mode,
            routing_beta=routing_beta,
            routing_scale=routing_scale,
            output_scale=output_scale,
            inplace=True,
        )
        if fn is triton_state_attention_cache:
            kwargs["chunk_size"] = chunk_size

        o, cache = fn(
            q[:, :, pos:pos+length],
            k[:, :, pos:pos+length],
            v[:, :, pos:pos+length],
            **kwargs,
        )
        outs.append(o)
        pos += length
    return torch.cat(outs, dim=2), cache


def run_cache_correctness(args):
    device = torch.device(args.test_device)
    dtype = _resolve_dtype(args.test_dtype)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable.")

    b = args.test_batch
    h = args.test_heads
    n = args.test_seq_len
    d = args.test_dim
    m = args.test_slots
    rscale = _resolve_scale(args.routing_scale, d)
    oscale = _resolve_scale(args.output_scale, d)

    q, k, v = _make_random_qkv(
        b=b, h=h, n=n, d=d,
        device=device, dtype=dtype,
        seed=args.seed, tie_kv=args.test_tied_kv,
    )

    print("=" * 112)
    print("STATEFUL KV-CACHE CORRECTNESS")
    print("=" * 112)
    print(
        f"device={device}, dtype={dtype}, B={b}, H={h}, N={n}, "
        f"D={d}, M={m}, routing={args.routing_mode}, chunk={args.test_chunk}"
    )

    # ----------------------------------------------------------------------
    # 1) Existing monolithic Torch reference vs new one-shot cache API.
    # ----------------------------------------------------------------------
    ref_out, ref_state = torch_state_attention_train(
        q, k, v,
        slots=m,
        routing_mode=args.routing_mode,
        routing_beta=args.routing_beta,
        routing_scale=rscale,
        output_scale=oscale,
    )
    cache_out, cache_full = torch_state_attention_cache(
        q, k, v,
        cache=None,
        slots=m,
        routing_mode=args.routing_mode,
        routing_beta=args.routing_beta,
        routing_scale=rscale,
        output_scale=oscale,
    )

    omax, orel = _error_stats(cache_out, ref_out)
    skmax, skrel = _error_stats(cache_full.sk, ref_state.sk)
    svmax, svrel = _error_stats(cache_full.sv, ref_state.sv)
    lmax, lrel = _error_stats(cache_full.l, ref_state.l)
    print("\n[1] Torch monolithic vs Torch state-cache one-shot")
    print(
        f"out rel={orel:.3e} max={omax:.3e} | "
        f"SK={skrel:.3e} SV={svrel:.3e} l={lrel:.3e}"
    )

    # ----------------------------------------------------------------------
    # 2) One-shot vs arbitrarily split prefill+decode.
    # ----------------------------------------------------------------------
    splits = _split_lengths(n, m)
    stream_out, stream_cache = _run_cache_stream(
        torch_state_attention_cache,
        q, k, v,
        slots=m,
        splits=splits,
        chunk_size=args.test_chunk,
        routing_mode=args.routing_mode,
        routing_beta=args.routing_beta,
        routing_scale=rscale,
        output_scale=oscale,
    )
    _, stream_rel = _error_stats(stream_out, cache_out)
    serr = _cache_state_errors(stream_cache, cache_full)
    print("\n[2] Torch cache one-shot vs split/streamed")
    print(f"splits={splits}")
    print(
        f"out={stream_rel:.3e} | "
        f"SK={serr['sk'][1]:.3e} SV={serr['sv'][1]:.3e} "
        f"l={serr['l'][1]:.3e} | "
        f"seq_len={stream_cache.seq_len}, filled={stream_cache.bootstrap_filled}"
    )

    # ----------------------------------------------------------------------
    # 3) Explicit saved-state continuation.
    # ----------------------------------------------------------------------
    cut = max(m, n // 2)
    cut = min(cut, n)
    pre_o, pre_cache = torch_state_attention_cache(
        q[:, :, :cut], k[:, :, :cut], v[:, :, :cut],
        cache=None, slots=m,
        routing_mode=args.routing_mode,
        routing_beta=args.routing_beta,
        routing_scale=rscale,
        output_scale=oscale,
    )
    if cut < n:
        tail_o, resumed = torch_state_attention_from_state(
            q[:, :, cut:], k[:, :, cut:], v[:, :, cut:],
            pre_cache.as_state(),
            seq_len=cut,
            routing_mode=args.routing_mode,
            routing_beta=args.routing_beta,
            routing_scale=rscale,
            output_scale=oscale,
            inplace=False,
        )
        resumed_out = torch.cat([pre_o, tail_o], dim=2)
    else:
        resumed_out, resumed = pre_o, pre_cache

    _, resume_rel = _error_stats(resumed_out, cache_out)
    rerr = _cache_state_errors(resumed, cache_full)
    print("\n[3] Save state -> resume generation")
    print(
        f"cut={cut}: out={resume_rel:.3e} | "
        f"SK={rerr['sk'][1]:.3e} SV={rerr['sv'][1]:.3e} "
        f"l={rerr['l'][1]:.3e}"
    )

    if device.type != "cuda" or not TRITON_AVAILABLE:
        print("\nTriton cache checks skipped (CUDA/Triton unavailable).")
        return

    # ----------------------------------------------------------------------
    # 4) Triton cache one-shot vs Torch cache.
    # ----------------------------------------------------------------------
    tri_out, tri_cache = triton_state_attention_cache(
        q, k, v,
        cache=None, slots=m,
        chunk_size=args.test_chunk,
        routing_mode=args.routing_mode,
        routing_beta=args.routing_beta,
        routing_scale=rscale,
        output_scale=oscale,
    )
    _, tri_rel = _error_stats(tri_out, cache_out)
    terr = _cache_state_errors(tri_cache, cache_full)
    print("\n[4] Triton cache one-shot vs Torch cache")
    print(
        f"out={tri_rel:.3e} | "
        f"SK={terr['sk'][1]:.3e} SV={terr['sv'][1]:.3e} "
        f"l={terr['l'][1]:.3e}"
    )

    # ----------------------------------------------------------------------
    # 5) Triton split prefill+decode vs Triton one-shot.
    # ----------------------------------------------------------------------
    tri_stream_out, tri_stream_cache = _run_cache_stream(
        triton_state_attention_cache,
        q, k, v,
        slots=m,
        splits=splits,
        chunk_size=args.test_chunk,
        routing_mode=args.routing_mode,
        routing_beta=args.routing_beta,
        routing_scale=rscale,
        output_scale=oscale,
    )
    _, ts_rel = _error_stats(tri_stream_out, tri_out)
    tserr = _cache_state_errors(tri_stream_cache, tri_cache)
    print("\n[5] Triton one-shot vs streamed prefill/decode")
    print(
        f"out={ts_rel:.3e} | "
        f"SK={tserr['sk'][1]:.3e} SV={tserr['sv'][1]:.3e} "
        f"l={tserr['l'][1]:.3e}"
    )

    # ----------------------------------------------------------------------
    # 6) Single-token decode: Torch cache vs Triton cache from SAME state.
    # ----------------------------------------------------------------------
    if n > m + 1:
        decode_cut = max(m, n - 1)
        _, base_cache = torch_state_attention_cache(
            q[:, :, :decode_cut],
            k[:, :, :decode_cut],
            v[:, :, :decode_cut],
            slots=m,
            routing_mode=args.routing_mode,
            routing_beta=args.routing_beta,
            routing_scale=rscale,
            output_scale=oscale,
        )
        tc = base_cache.clone()
        xc = base_cache.clone()
        to, tc = torch_state_attention_cache(
            q[:, :, decode_cut:decode_cut+1],
            k[:, :, decode_cut:decode_cut+1],
            v[:, :, decode_cut:decode_cut+1],
            cache=tc, slots=m,
            routing_mode=args.routing_mode,
            routing_beta=args.routing_beta,
            routing_scale=rscale,
            output_scale=oscale,
        )
        xo, xc = triton_state_attention_cache(
            q[:, :, decode_cut:decode_cut+1],
            k[:, :, decode_cut:decode_cut+1],
            v[:, :, decode_cut:decode_cut+1],
            cache=xc, slots=m,
            chunk_size=1,
            routing_mode=args.routing_mode,
            routing_beta=args.routing_beta,
            routing_scale=rscale,
            output_scale=oscale,
        )
        _, drel = _error_stats(xo, to)
        derr = _cache_state_errors(xc, tc)
        print("\n[6] Single-token decode from identical saved cache")
        print(
            f"out={drel:.3e} | "
            f"SK={derr['sk'][1]:.3e} SV={derr['sv'][1]:.3e} "
            f"l={derr['l'][1]:.3e}"
        )


# =============================================================================
# Stateful-cache efficiency benchmark
# =============================================================================

@torch.no_grad()
def _bench_mutating_cache_calls(
    fn,
    q, k, v,
    cache,
    *,
    slots,
    chunk_size,
    routing_mode,
    routing_beta,
    routing_scale,
    output_scale,
    warmup,
    iters,
):
    kwargs = dict(
        cache=cache,
        slots=slots,
        routing_mode=routing_mode,
        routing_beta=routing_beta,
        routing_scale=routing_scale,
        output_scale=output_scale,
        inplace=True,
    )
    if fn is triton_state_attention_cache:
        kwargs["chunk_size"] = chunk_size

    for _ in range(warmup):
        _, cache = fn(q, k, v, **kwargs)
        kwargs["cache"] = cache
    if q.device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(iters):
        _, cache = fn(q, k, v, **kwargs)
        kwargs["cache"] = cache
    if q.device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


def _cache_memory_mib(cache: LinearAttentionCache) -> float:
    total = (
        cache.sk.numel() * cache.sk.element_size()
        + cache.sv.numel() * cache.sv.element_size()
        + cache.l.numel() * cache.l.element_size()
    )
    return total / (1024 ** 2)


def _standard_kv_cache_mib(
    *,
    b: int, h: int, n: int, d: int, dtype: torch.dtype,
) -> float:
    elem = torch.tensor([], dtype=dtype).element_size()
    return (2 * b * h * n * d * elem) / (1024 ** 2)


def run_cache_benchmark(args):
    device = torch.device(args.device)
    dtype = _resolve_dtype(args.dtype)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable.")

    b, h, d, m = args.batch, args.heads, args.dim, args.slots
    prefill = args.prefill_len
    decode_lengths = args.decode_lengths
    max_dec = max(decode_lengths)

    rscale = _resolve_scale(args.routing_scale, d)
    oscale = _resolve_scale(args.output_scale, d)

    q, k, v = _make_random_qkv(
        b=b, h=h, n=prefill + max_dec, d=d,
        device=device, dtype=dtype,
        seed=args.seed, tie_kv=False,
    )

    print("=" * 124)
    print("STATEFUL KV-CACHE PREFILL / DECODE BENCHMARK")
    print("=" * 124)
    print(
        f"device={device}, dtype={dtype}, B={b}, H={h}, D={d}, M={m}, "
        f"prefill={prefill}, routing={args.routing_mode}"
    )

    # Build identical base caches.  This is outside decode timing.
    _, torch_base = torch_state_attention_cache(
        q[:, :, :prefill], k[:, :, :prefill], v[:, :, :prefill],
        slots=m,
        routing_mode=args.routing_mode,
        routing_beta=args.routing_beta,
        routing_scale=rscale,
        output_scale=oscale,
    )

    tri_available = (
        device.type == "cuda"
        and torch.cuda.is_available()
        and TRITON_AVAILABLE
    )
    if tri_available:
        _, tri_base = triton_state_attention_cache(
            q[:, :, :prefill], k[:, :, :prefill], v[:, :, :prefill],
            slots=m,
            chunk_size=args.cache_chunk,
            routing_mode=args.routing_mode,
            routing_beta=args.routing_beta,
            routing_scale=rscale,
            output_scale=oscale,
        )
    else:
        tri_base = None

    state_mb = _cache_memory_mib(torch_base)
    raw_kv_mb = _standard_kv_cache_mib(
        b=b, h=h, n=prefill, d=d, dtype=dtype
    )
    ratio = raw_kv_mb / max(state_mb, 1e-12)

    print(
        f"\nPersistent state-cache: {state_mb:.3f} MiB "
        f"(independent of context length after M)"
    )
    print(
        f"Standard raw K/V at {prefill} tokens: {raw_kv_mb:.3f} MiB "
        f"({ratio:.1f}x larger)"
    )

    # ---------------------------- prefill timing ---------------------------
    @torch.no_grad()
    def torch_prefill_once():
        return torch_state_attention_cache(
            q[:, :, :prefill], k[:, :, :prefill], v[:, :, :prefill],
            cache=None, slots=m,
            routing_mode=args.routing_mode,
            routing_beta=args.routing_beta,
            routing_scale=rscale,
            output_scale=oscale,
        )

    @torch.no_grad()
    def tri_prefill_once():
        return triton_state_attention_cache(
            q[:, :, :prefill], k[:, :, :prefill], v[:, :, :prefill],
            cache=None, slots=m, chunk_size=args.cache_chunk,
            routing_mode=args.routing_mode,
            routing_beta=args.routing_beta,
            routing_scale=rscale,
            output_scale=oscale,
        )

    def bench_fresh(fn, warmup, iters):
        for _ in range(warmup):
            fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) / iters

    tf = bench_fresh(
        torch_prefill_once,
        args.torch_warmup,
        args.torch_iters,
    )
    print(
        f"\nPrefill Torch : {tf*1e3:.3f} ms | "
        f"{prefill/tf:.1f} tok/s"
    )

    if tri_available:
        xf = bench_fresh(
            tri_prefill_once,
            args.warmup,
            args.iters,
        )
        print(
            f"Prefill Triton: {xf*1e3:.3f} ms | "
            f"{prefill/xf:.1f} tok/s | speedup {tf/xf:.2f}x"
        )
    else:
        print("Prefill Triton: skipped (CUDA/Triton unavailable)")

    # ---------------------------- decode timing ----------------------------
    print(
        "\n"
        f"{'new-T':>7} {'torch-us/call':>14} {'torch-us/tok':>14} "
        f"{'triton-us/call':>15} {'triton-us/tok':>15} "
        f"{'speedup':>9}"
    )
    print("-" * 84)

    for tnew in decode_lengths:
        qn = q[:, :, prefill:prefill+tnew]
        kn = k[:, :, prefill:prefill+tnew]
        vn = v[:, :, prefill:prefill+tnew]

        tc = torch_base.clone()
        tsec = _bench_mutating_cache_calls(
            torch_state_attention_cache,
            qn, kn, vn, tc,
            slots=m,
            chunk_size=args.cache_chunk,
            routing_mode=args.routing_mode,
            routing_beta=args.routing_beta,
            routing_scale=rscale,
            output_scale=oscale,
            warmup=args.decode_torch_warmup,
            iters=args.decode_torch_iters,
        )

        if tri_available:
            xc = tri_base.clone()
            xsec = _bench_mutating_cache_calls(
                triton_state_attention_cache,
                qn, kn, vn, xc,
                slots=m,
                chunk_size=min(args.cache_chunk, tnew),
                routing_mode=args.routing_mode,
                routing_beta=args.routing_beta,
                routing_scale=rscale,
                output_scale=oscale,
                warmup=args.decode_warmup,
                iters=args.decode_iters,
            )
            print(
                f"{tnew:7d} {tsec*1e6:14.3f} "
                f"{tsec*1e6/tnew:14.3f} "
                f"{xsec*1e6:15.3f} {xsec*1e6/tnew:15.3f} "
                f"{tsec/xsec:9.2f}"
            )
        else:
            print(
                f"{tnew:7d} {tsec*1e6:14.3f} "
                f"{tsec*1e6/tnew:14.3f} "
                f"{'n/a':>15} {'n/a':>15} {'n/a':>9}"
            )

    print(
        "\nDecode benchmark mutates only (SK,SV,l) and processes ONLY the "
        "new Q/K/V.  Historical raw K/V are never revisited."
    )


# =============================================================================
# V3 cache-focused CLI
# =============================================================================

def build_cache_parser():
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument("--test", action="store_true")
    p.add_argument("--bench", action="store_true")
    p.add_argument("--test-manual-backward", action="store_true")

    # Main inference benchmark.
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--dtype", default="float16")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--heads", type=int, default=32)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--slots", type=int, default=64)
    p.add_argument("--prefill-len", type=int, default=8192)
    p.add_argument(
        "--decode-lengths",
        type=_parse_int_list,
        default=(1, 4, 16, 64),
        help="New-token block lengths for state-cache decode benchmark.",
    )
    p.add_argument(
        "--cache-chunk",
        type=int,
        default=64,
        help="Maximum new-token chunk processed per Triton launch.",
    )

    p.add_argument(
        "--routing-mode",
        choices=("softmax", "hard", "st-hard"),
        default="softmax",
    )
    p.add_argument("--routing-beta", type=float, default=1.0)
    p.add_argument("--routing-scale", default="1.0")
    p.add_argument("--output-scale", default="1.0")
    p.add_argument("--seed", type=int, default=1234)

    # Prefill timing.
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--torch-warmup", type=int, default=1)
    p.add_argument("--torch-iters", type=int, default=3)

    # Decode timing usually needs more repetitions because T_new=1 is tiny.
    p.add_argument("--decode-warmup", type=int, default=20)
    p.add_argument("--decode-iters", type=int, default=200)
    p.add_argument("--decode-torch-warmup", type=int, default=5)
    p.add_argument("--decode-torch-iters", type=int, default=50)

    # Correctness.
    p.add_argument("--test-device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--test-dtype", default="float32")
    p.add_argument("--test-batch", type=int, default=1)
    p.add_argument("--test-heads", type=int, default=4)
    p.add_argument("--test-seq-len", type=int, default=257)
    p.add_argument("--test-dim", type=int, default=64)
    p.add_argument("--test-slots", type=int, default=64)
    p.add_argument("--test-chunk", type=int, default=32)
    p.add_argument("--test-tied-kv", action="store_true")

    return p


def main_cache():
    args = build_cache_parser().parse_args()
    if not args.test and not args.bench and not args.test_manual_backward:
        args.test = True

    if args.test_manual_backward:
        run_manual_backward_validation()
    if args.test:
        run_cache_correctness(args)
    if args.bench:
        run_cache_benchmark(args)


if __name__ == "__main__":
    main_cache()
