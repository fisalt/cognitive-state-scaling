"""Online Explicit Memory: trainable initial states for RSA."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .rsa import RSAState, RecursiveSparseAttention


class OEM(nn.Module):
    """Turn transient RSA recurrence into an explicit trainable memory.

    Initial states are model parameters and therefore receive gradients through
    BPTT.  Passing an explicit runtime state still takes precedence, which makes
    reset, fork, merge, and external state stores possible at the API boundary.
    """

    def __init__(
        self,
        dim: int,
        heads: int,
        *,
        levels: int = 4,
        slots: int = 64,
        state_std: float = 0.002,
        state_grad_scale: float = 0.1,
    ) -> None:
        super().__init__()
        self.rsa = RecursiveSparseAttention(dim, heads, levels=levels, slots=slots)
        self.state_grad_scale = state_grad_scale
        self.inner0 = nn.ParameterList(
            [nn.Parameter(torch.empty(heads, dim, slots)) for _ in range(levels)]
        )
        self.outer0 = nn.ParameterList(
            [nn.Parameter(torch.empty(heads, slots, dim)) for _ in range(levels)]
        )
        for value in (*self.inner0, *self.outer0):
            nn.init.normal_(value, std=state_std)

    @staticmethod
    def _scaled_gradient(value: Tensor, scale: float) -> Tensor:
        return value.detach() + scale * (value - value.detach())

    def learned_state(self, batch: int, *, dtype: torch.dtype, device: torch.device) -> RSAState:
        def materialize(value: Tensor) -> Tensor:
            value = self._scaled_gradient(value, self.state_grad_scale).to(device=device, dtype=dtype)
            return value[None].expand(batch, -1, -1, -1).contiguous()

        return RSAState(
            tuple(materialize(value) for value in self.inner0),
            tuple(materialize(value) for value in self.outer0),
        )

    def forward(
        self, q: Tensor, k: Tensor, v: Tensor, *, state: RSAState | None = None
    ) -> tuple[Tensor, RSAState]:
        if state is None:
            state = self.learned_state(q.shape[0], dtype=q.dtype, device=q.device)
        return self.rsa(q, k, v, state=state)
