"""Two-stage DeltaNet attention implemented with FLA Triton operators.

The FLA state is H[K, V].  The RSA notation used in this project stores the
transpose S[V, K], so S = H.transpose(-1, -2).  Keeping this conversion
explicit is important for gated updates.
"""

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

from fla.ops.delta_rule import chunk_delta_rule
from fla.ops.gated_delta_rule import chunk_gated_delta_rule


@dataclass
class TwoStageDeltaState:
    inner: Optional[torch.Tensor]
    outer: Optional[torch.Tensor]


def _delta(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: Optional[torch.Tensor],
    initial_state: Optional[torch.Tensor],
    output_final_state: bool,
    scale: float,
):
    kwargs = dict(
        q=q,
        k=k,
        v=v,
        beta=beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=True,
        head_first=False,
    )
    if g is None:
        return chunk_delta_rule(**kwargs)
    return chunk_gated_delta_rule(g=g, **kwargs)


def delta_stage(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    *,
    g: Optional[torch.Tensor] = None,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    scale: float = 1.0,
):
    """Public single-stage wrapper sharing the exact two-stage conventions."""
    return _delta(q, k, v, beta, g, initial_state, output_final_state, scale)


def two_stage_delta_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta_inner: torch.Tensor,
    beta_outer: torch.Tensor,
    *,
    g_inner: Optional[torch.Tensor] = None,
    g_outer: Optional[torch.Tensor] = None,
    initial_inner: Optional[torch.Tensor] = None,
    initial_outer: Optional[torch.Tensor] = None,
    bridge: str = "softmax",
    bridge_temperature: float = 1.0,
    scale: float = 1.0,
    output_final_state: bool = False,
):
    """Compute DeltaNet(phi(DeltaNet(q, k, k)), k, v).

    Inputs use FLA's time-major head layout [B, T, H, D].  ``g_*`` is log
    decay, i.e. alpha=exp(g), and must be non-positive.  Setting either gate
    to None independently selects ordinary DeltaNet for that stage.
    """
    if bridge_temperature <= 0:
        raise ValueError("bridge_temperature must be positive")
    if bridge not in {"softmax", "identity"}:
        raise ValueError(f"unsupported bridge: {bridge}")

    inner, inner_final = _delta(
        q, k, k, beta_inner, g_inner, initial_inner, output_final_state, scale
    )
    if bridge == "softmax":
        # FP32 softmax avoids BF16 saturation. The outer operator L2-normalizes
        # this query, so no dimension-dependent multiplier is needed.
        outer_q = F.softmax(inner.float() / bridge_temperature, dim=-1).to(q.dtype)
    else:
        outer_q = inner

    out, outer_final = _delta(
        outer_q, k, v, beta_outer, g_outer, initial_outer, output_final_state, scale
    )
    return out, TwoStageDeltaState(inner=inner_final, outer=outer_final)


def recurrent_delta_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    *,
    g: Optional[torch.Tensor] = None,
    initial_state: Optional[torch.Tensor] = None,
    scale: float = 1.0,
    normalize_qk: bool = True,
):
    """Readable PyTorch recurrence used only by correctness tests.

    H is [B,H,K,V]. In external RSA layout S=H^T, the gated recurrence is
      Sbar_t = exp(g_t) S_{t-1}
      e_t    = v_t - k_t Sbar_t^T
      S_t    = Sbar_t + beta_t e_t^T k_t
      o_t    = scale q_t S_t^T.
    """
    if normalize_qk:
        q = F.normalize(q.float(), p=2, dim=-1, eps=1e-6)
        k = F.normalize(k.float(), p=2, dim=-1, eps=1e-6)
    else:
        q, k = q.float(), k.float()
    v = v.float()
    beta = beta.float()
    g = None if g is None else g.float()
    bsz, length, heads, key_dim = k.shape
    value_dim = v.shape[-1]
    if initial_state is None:
        h = torch.zeros(bsz, heads, key_dim, value_dim, device=q.device)
    else:
        h = initial_state.float().clone()
    outputs = []
    for t in range(length):
        if g is not None:
            h = h * g[:, t].exp()[..., None, None]
        prediction = torch.einsum("bhd,bhdv->bhv", k[:, t], h)
        residual = (v[:, t] - prediction) * beta[:, t, :, None]
        h = h + torch.einsum("bhd,bhv->bhdv", k[:, t], residual)
        outputs.append(scale * torch.einsum("bhd,bhdv->bhv", q[:, t], h))
    return torch.stack(outputs, dim=1), h


__all__ = [
    "TwoStageDeltaState",
    "delta_stage",
    "two_stage_delta_attention",
    "recurrent_delta_reference",
]
