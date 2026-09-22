"""Two-stage, multi-level Recursive Sparse Attention reference implementation."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .common import check_sequence, expand_control, gated_delta_step


@dataclass(frozen=True)
class RSAState:
    """Per-level inner ``[B,H,D,M]`` and outer ``[B,H,M,D]`` states."""

    inner: tuple[Tensor, ...]
    outer: tuple[Tensor, ...]

    def detach(self) -> "RSAState":
        return RSAState(tuple(x.detach() for x in self.inner), tuple(x.detach() for x in self.outer))


class RecursiveSparseAttention(nn.Module):
    """Auditable form of the two-stage multi-level GDN/RSA operator.

    At level ``l``::

        slot_l  = center_l @ key_l
        route_l = GDN(q, key_l, slot_l)
        qout_l  = softmax(route_l) W_rs + (q / 16) W_qs
        out_l   = GDN(qout_l, slot_l, value_l)

    Deeper levels receive the reconstruction residual.  The recurrent states
    can be supplied by the caller, which makes streaming and state persistence
    explicit.  ``OEM`` adds trainable initial states.
    """

    def __init__(
        self,
        dim: int,
        heads: int,
        *,
        levels: int = 4,
        slots: int = 64,
        beta: float = 0.1,
        decay: float = 0.01,
        query_scale: float = 1 / 16,
    ) -> None:
        super().__init__()
        self.dim, self.heads, self.levels, self.slots = dim, heads, levels, slots
        self.query_scale = query_scale
        self.center = nn.Parameter(torch.empty(levels, heads, slots, dim))
        self.route_projection = nn.Parameter(torch.empty(levels, heads, slots, slots))
        self.query_projection = nn.Parameter(torch.empty(levels, heads, dim, slots))
        beta_logit = math.log(beta / (1.0 - beta))
        self.beta_logit = nn.Parameter(torch.full((levels, 2, heads), beta_logit))
        self.decay_raw = nn.Parameter(torch.full((levels, 2, heads), math.log(math.expm1(decay))))
        self.level_weight = nn.Parameter(torch.zeros(levels))
        self.residual_scale = nn.Parameter(torch.full((levels - 1,), 0.1))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.center, std=1 / math.sqrt(self.dim))
        for level in range(self.levels):
            # Identity-like initialization is stable when D != M.
            nn.init.zeros_(self.query_projection[level])
            diagonal = min(self.dim, self.slots)
            with torch.no_grad():
                for head in range(self.heads):
                    self.route_projection[level, head].copy_(torch.eye(self.slots))
                    self.query_projection[level, head, :diagonal, :diagonal].copy_(
                        torch.eye(diagonal)
                    )

    def initial_state(
        self, batch: int, *, device: torch.device, dtype: torch.dtype
    ) -> RSAState:
        inner = tuple(
            torch.zeros(batch, self.heads, self.dim, self.slots, device=device, dtype=dtype)
            for _ in range(self.levels)
        )
        outer = tuple(
            torch.zeros(batch, self.heads, self.slots, self.dim, device=device, dtype=dtype)
            for _ in range(self.levels)
        )
        return RSAState(inner, outer)

    def _controls(self, level: int, stage: int, like: Tensor) -> tuple[Tensor, Tensor]:
        beta = self.beta_logit[level, stage].sigmoid()[None].expand(like.shape[0], -1)
        decay = -F.softplus(self.decay_raw[level, stage])[None].expand(like.shape[0], -1)
        return beta.to(like.dtype), decay.to(like.dtype)

    def forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        *,
        state: RSAState | None = None,
        beta: Tensor | float | None = None,
        log_decay: Tensor | float | None = None,
    ) -> tuple[Tensor, RSAState]:
        for name, value in (("q", q), ("k", k), ("v", v)):
            check_sequence(name, value, self.dim)
        if q.shape != k.shape or q.shape != v.shape or q.shape[2] != self.heads:
            raise ValueError("q, k, and v must share [B,T,H,D]")
        state = self.initial_state(q.shape[0], device=q.device, dtype=q.dtype) if state is None else state
        inner_state, outer_state = list(state.inner), list(state.outer)
        outputs: list[Tensor] = []
        level_scale = self.level_weight.softmax(0) * self.levels

        override_beta = None if beta is None else expand_control(beta, q)
        override_decay = None if log_decay is None else expand_control(log_decay, q)
        for t in range(q.shape[1]):
            key_residual, value_residual = k[:, t], v[:, t]
            token = torch.zeros_like(q[:, t])
            for level in range(self.levels):
                slot = torch.einsum("bhmd,bhd->bhm", self.center[level].to(q.dtype)[None], key_residual)
                beta_i, decay_i = self._controls(level, 0, q[:, t])
                beta_o, decay_o = self._controls(level, 1, q[:, t])
                if override_beta is not None:
                    beta_i = beta_o = override_beta[:, t]
                if override_decay is not None:
                    decay_i = decay_o = override_decay[:, t]

                route, inner_state[level] = gated_delta_step(
                    q[:, t], key_residual, slot, inner_state[level], beta=beta_i, log_decay=decay_i
                )
                routed = route.float().softmax(dim=-1).to(q.dtype)
                outer_query = torch.einsum(
                    "bhm,hms->bhs", routed, self.route_projection[level].to(q.dtype)
                ) + self.query_scale * torch.einsum(
                    "bhd,hdm->bhm", q[:, t], self.query_projection[level].to(q.dtype)
                )
                out, outer_state[level] = gated_delta_step(
                    outer_query,
                    slot,
                    value_residual,
                    outer_state[level],
                    beta=beta_o,
                    log_decay=decay_o,
                )
                token = token + level_scale[level] * out
                if level + 1 < self.levels:
                    amount = self.residual_scale[level].tanh().to(q.dtype)
                    key_residual = key_residual - amount * out
                    value_residual = value_residual - amount * out
            outputs.append(token)
        return torch.stack(outputs, dim=1), RSAState(tuple(inner_state), tuple(outer_state))
