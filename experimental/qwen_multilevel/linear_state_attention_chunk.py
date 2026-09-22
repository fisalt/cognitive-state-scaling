"""FLA-style chunk-parallel approximation of recurrent state attention.

The routing probabilities are evaluated against the state at the beginning of
each chunk.  Given those probabilities, every other operation inside a chunk
is evaluated exactly with tensor-core matrix multiplications.  Chunk size 1 is
the original recurrence.
"""

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

try:
    from fla.ops.abc import chunk_abc
except Exception:
    chunk_abc = None


@dataclass
class ChunkwiseState:
    sk: torch.Tensor
    sv: torch.Tensor
    l: torch.Tensor


def fast_static_abc_state_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: Optional[torch.Tensor],
    sk0: torch.Tensor,
    sv0: Optional[torch.Tensor] = None,
    l0: Optional[torch.Tensor] = None,
    *,
    log_decay: Optional[torch.Tensor] = None,
    routing_beta: float = 1.0,
    routing_scale: Optional[float] = None,
    prefix_log_epsilon: float = -60.0,
    output_final_state: bool = True,
) -> tuple[torch.Tensor, ChunkwiseState]:
    """Fast FLA/Triton approximation using routes against learned S0.

    Once routes are fixed, the requested equations are exactly ABC's two
    normalized scans. M virtual prefix tokens inject learnable SK0/SV0 with
    one unit of count per slot, preserving the requested l0=1 semantics.

    ``log_decay`` optionally adds a dynamic forget gate to both numerator and
    denominator: ``N_t = exp(g_t) N_{t-1} + f_t k_t`` and
    ``l_t = exp(g_t) l_{t-1} + f_t``.  Folding the cumulative gate into ABC's
    log slot weights keeps the scan fully chunk parallel.
    """
    if chunk_abc is None:
        raise RuntimeError("fla.ops.abc.chunk_abc is unavailable")
    if v is None:
        v = k
    if q.ndim != 4 or k.shape != q.shape or v.shape != q.shape:
        raise ValueError("fast ABC path currently expects matching [B,H,T,D] q/k/v")
    b, h, t, d = q.shape
    if sk0.shape[:2] != (b, h) or sk0.shape[-1] != d:
        raise ValueError("bad sk0 shape")
    sv0 = sk0 if sv0 is None else sv0
    if sv0.shape != sk0.shape:
        raise ValueError("sk0 and sv0 must match")
    m = sk0.shape[-2]
    if l0 is None:
        l0 = torch.ones((b, h, m), device=q.device, dtype=torch.float32)
    elif l0.shape != (b, h, m):
        raise ValueError("bad l0 shape")
    routing_scale = d ** -0.5 if routing_scale is None else routing_scale
    gamma = float(routing_beta * routing_scale)

    # ABC expects log slot weights and performs temporal log-cumulative-sum-exp.
    route_logits = torch.matmul(k, sk0.to(k.dtype).transpose(-1, -2)) * gamma
    log_f = torch.log_softmax(route_logits.float(), dim=-1)

    if log_decay is None:
        gate_cumsum = log_f.new_zeros((b, h, t))
    else:
        if log_decay.shape != (b, h, t):
            raise ValueError(f"log_decay must be [B,H,T], got {log_decay.shape}")
        if not torch.isfinite(log_decay).all():
            raise ValueError("log_decay must be finite")
        # Positive log-decay would amplify rather than forget history.
        gate_cumsum = log_decay.float().clamp_max(0).cumsum(dim=-1)
    gate_total = gate_cumsum[..., -1] if t else gate_cumsum.new_zeros((b, h))

    # All contributions receive an extra common exp(G_T) factor. At time i it
    # cancels from numerator/denominator, while keeping every encoded log
    # weight non-positive and the final unnormalized state numerically bounded.
    slot_log_weights = log_f + (gate_total[..., None, None] - gate_cumsum[..., None])

    # ABC is time-major. Prefix token r writes exactly one unit to slot r.
    sk_prefix = sk0.to(k.dtype).transpose(1, 2)
    sv_prefix = sv0.to(v.dtype).transpose(1, 2)
    q_prefix = q.new_zeros((b, m, h, d))
    eye = torch.eye(m, device=q.device, dtype=torch.bool)[None, :, None, :]
    prefix_log_l = l0.float().clamp_min(1e-12).log() + gate_total[..., None]
    diag_log_l = prefix_log_l.permute(0, 2, 1).unsqueeze(-1)
    s_prefix = torch.full((b, m, h, m), prefix_log_epsilon, device=q.device, dtype=torch.float32)
    s_prefix = torch.where(eye, diag_log_l, s_prefix).to(k.dtype)

    qa = torch.cat((q_prefix, q.transpose(1, 2)), dim=1)
    ka = torch.cat((sk_prefix, k.transpose(1, 2)), dim=1)
    va = torch.cat((sv_prefix, v.transpose(1, 2)), dim=1)
    sa = torch.cat((s_prefix, slot_log_weights.transpose(1, 2).to(k.dtype)), dim=1)
    oa, final_state = chunk_abc(
        qa, ka, va, sa,
        initial_state=None,
        output_final_state=output_final_state,
        head_first=False,
    )
    out = oa[:, m:].transpose(1, 2).contiguous()
    if final_state is None:
        state = ChunkwiseState(sk=None, sv=None, l=None)
    else:
        hk, hv = final_state
        token_log_l = torch.logsumexp(slot_log_weights, dim=2)
        final_log_l = torch.logaddexp(prefix_log_l, token_log_l)
        lf = final_log_l.exp()
        state = ChunkwiseState(
            sk=hk.transpose(-1, -2) / lf[..., None],
            sv=hv / lf[..., None],
            l=lf,
        )
    return out, state


def fast_gated_abc_state_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: Optional[torch.Tensor],
    log_decay: torch.Tensor,
    sk0: torch.Tensor,
    sv0: Optional[torch.Tensor] = None,
    l0: Optional[torch.Tensor] = None,
    **kwargs,
) -> tuple[torch.Tensor, ChunkwiseState]:
    """Named gated-RSA entry point; ``log_decay`` is log(alpha) <= 0."""
    return fast_static_abc_state_attention(
        q, k, v, sk0, sv0, l0, log_decay=log_decay, **kwargs
    )


def _repeat_kv_heads(x: torch.Tensor, groups: int) -> torch.Tensor:
    if groups == 1:
        return x
    b, h = x.shape[:2]
    return x[:, :, None].expand(b, h, groups, *x.shape[2:]).reshape(b, h * groups, *x.shape[2:])


def chunkwise_recurrent_state_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: Optional[torch.Tensor],
    sk0: torch.Tensor,
    sv0: Optional[torch.Tensor] = None,
    l0: Optional[torch.Tensor] = None,
    *,
    chunk_size: int = 64,
    routing_mode: str = "softmax",
    routing_beta: float = 1.0,
    routing_scale: Optional[float] = None,
    output_scale: Optional[float] = None,
) -> tuple[torch.Tensor, ChunkwiseState]:
    """Approximate the nonlinear recurrence by refreshing routes per chunk.

    q is [B,Hq,T,D], k/v are [B,Hkv,T,D], and state is [B,Hkv,M,D].
    Hq may be a multiple of Hkv (grouped-query attention).
    """
    if v is None:
        v = k
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q/k/v must be [B,H,T,D]")
    b, hq, t, d = q.shape
    bk, hkv, tk, dk = k.shape
    if (bk, tk, dk) != (b, t, d) or v.shape != k.shape:
        raise ValueError(f"incompatible q/k/v shapes: {q.shape}, {k.shape}, {v.shape}")
    if hq % hkv:
        raise ValueError("query heads must be a multiple of key/value heads")
    if sk0.shape[:2] != (b, hkv) or sk0.shape[-1] != d:
        raise ValueError(f"bad sk0 shape {sk0.shape}")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if routing_mode not in ("softmax", "hard", "st-hard"):
        raise ValueError("routing_mode must be softmax, hard, or st-hard")

    groups = hq // hkv
    m = sk0.shape[-2]
    sv = sk0 if sv0 is None else sv0
    if sv.shape != sk0.shape:
        raise ValueError("sk0 and sv0 must have identical shapes")
    if l0 is None:
        l = torch.ones((b, hkv, m), device=q.device, dtype=torch.float32)
    else:
        if l0.shape != (b, hkv, m):
            raise ValueError(f"bad l0 shape {l0.shape}")
        l = l0.float()
    sk = sk0.float()
    sv = sv.float()
    routing_scale = d ** -0.5 if routing_scale is None else routing_scale
    output_scale = d ** -0.5 if output_scale is None else output_scale
    gamma = float(routing_beta * routing_scale)
    dtype = q.dtype
    outputs = []

    for start in range(0, t, chunk_size):
        stop = min(start + chunk_size, t)
        qc, kc, vc = q[:, :, start:stop], k[:, :, start:stop], v[:, :, start:stop]
        c = stop - start

        # The sole approximation: all token routes in this chunk use S at the
        # chunk boundary. Matrix multiplications stay in the input dtype so
        # CUDA tensor cores are used; normalization/state accumulation is fp32.
        route_logits = torch.matmul(kc, sk.to(dtype).transpose(-1, -2)) * gamma
        route_soft = torch.softmax(route_logits, dim=-1, dtype=torch.float32)
        if routing_mode == "softmax":
            f = route_soft
        else:
            hard = F.one_hot(route_logits.argmax(dim=-1), num_classes=m).to(route_soft.dtype)
            f = hard if routing_mode == "hard" else hard - route_soft.detach() + route_soft
        ft = f.to(dtype)

        # Numerator representation avoids materializing [B,H,C,M,D] states.
        nk0 = l[..., None] * sk
        nv0 = l[..., None] * sv
        lc = l[:, :, None, :] + f.cumsum(dim=2)

        kr = _repeat_kv_heads(kc, groups)
        vr = _repeat_kv_heads(vc, groups)
        fr = _repeat_kv_heads(ft, groups)
        lcr = _repeat_kv_heads(lc, groups)
        nk0r = _repeat_kv_heads(nk0, groups)
        nv0r = _repeat_kv_heads(nv0, groups)

        causal = torch.ones((c, c), device=q.device, dtype=torch.bool).tril_()
        qk = torch.matmul(qc, kr.transpose(-1, -2)) * float(output_scale)
        qk = qk.masked_fill(~causal, 0)
        scores = (
            torch.matmul(qc, nk0r.to(dtype).transpose(-1, -2)) * float(output_scale)
            + torch.matmul(qk, fr)
        ) / lcr
        a = torch.softmax(scores, dim=-1, dtype=torch.float32)
        w = (a / lcr).to(dtype)

        history_weights = torch.matmul(w, fr.transpose(-1, -2))
        history_weights = history_weights.masked_fill(~causal, 0)
        oc = torch.matmul(w, nv0r.to(dtype)) + torch.matmul(history_weights, vr)
        outputs.append(oc.to(dtype))

        # Only chunk boundaries remain serial, exactly as in FLA chunk kernels.
        l = l + f.sum(dim=2)
        sk = (nk0 + torch.matmul(ft.transpose(-1, -2), kc).float()) / l[..., None]
        sv = (nv0 + torch.matmul(ft.transpose(-1, -2), vc).float()) / l[..., None]

    out = torch.cat(outputs, dim=2) if outputs else q.new_empty(q.shape)
    return out, ChunkwiseState(sk=sk, sv=sv, l=l)


def chunkwise_state_attention_train(
    q: torch.Tensor,
    k: torch.Tensor,
    v: Optional[torch.Tensor] = None,
    *,
    slots: int,
    chunk_size: int = 64,
    initial_sk: Optional[torch.Tensor] = None,
    initial_sv: Optional[torch.Tensor] = None,
    initial_l: Optional[torch.Tensor] = None,
    **kwargs,
) -> tuple[torch.Tensor, ChunkwiseState]:
    """Training wrapper supporting either learned state or token bootstrap."""
    if q.ndim != 4:
        raise ValueError("training wrapper expects [B,H,T,D]")
    if v is None:
        v = k
    b, _, t, d = q.shape
    hkv = k.shape[1]
    if initial_sk is None:
        p = min(slots, t)
        sk0 = k[:, :, :p].float()
        sv0 = v[:, :, :p].float()
        if p < slots:
            sk0 = F.pad(sk0, (0, 0, 0, slots - p))
            sv0 = F.pad(sv0, (0, 0, 0, slots - p))
        l0 = torch.ones((b, hkv, slots), device=q.device, dtype=torch.float32)
        # The bootstrap tokens also receive ordinary causal attention.
        qr = q[:, :, :p]
        kr = _repeat_kv_heads(k[:, :, :p], q.shape[1] // hkv)
        vr = _repeat_kv_heads(v[:, :, :p], q.shape[1] // hkv)
        scale = kwargs.get("output_scale", d ** -0.5)
        score = torch.matmul(qr, kr.transpose(-1, -2)) * float(scale)
        mask = torch.ones((p, p), device=q.device, dtype=torch.bool).tril_()
        prefix = torch.matmul(torch.softmax(score.masked_fill(~mask, -torch.inf), -1), vr)
        if p == t:
            return prefix, ChunkwiseState(sk0, sv0, l0)
        suffix, state = chunkwise_recurrent_state_attention(
            q[:, :, p:], k[:, :, p:], v[:, :, p:], sk0, sv0, l0,
            chunk_size=chunk_size, **kwargs,
        )
        return torch.cat((prefix, suffix), dim=2), state

    sk0 = initial_sk
    if sk0.shape[0] == 1 and b != 1:
        sk0 = sk0.expand(b, -1, -1, -1)
    sv0 = initial_sv if initial_sv is not None else sk0
    if sv0.shape[0] == 1 and b != 1:
        sv0 = sv0.expand(b, -1, -1, -1)
    if initial_l is None:
        l0 = torch.ones((b, hkv, slots), device=q.device, dtype=torch.float32)
    else:
        l0 = initial_l.expand(b, -1, -1) if initial_l.shape[0] == 1 and b != 1 else initial_l
    return chunkwise_recurrent_state_attention(
        q, k, v, sk0, sv0, l0, chunk_size=chunk_size, **kwargs,
    )
