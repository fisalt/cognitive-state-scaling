"""Multi-level Vocabulary Attention (MVA) reference implementation."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn

from .common import SlotState, check_sequence, slot_read, slot_update


@dataclass(frozen=True)
class MVAState:
    levels: tuple[SlotState, ...]

    def detach(self) -> "MVAState":
        return MVAState(tuple(level.detach() for level in self.levels))


class MVA(nn.Module):
    """Readable MVA semantics with high/low-frequency readout channels.

    The shallow level stores a coarse vocabulary.  Each deeper level receives
    the key/value reconstruction residual of the preceding level.  Softmax and
    sigmoid reads provide complementary selective and smooth channels.
    """

    def __init__(self, dim: int, heads: int, levels: int = 2, slots: int = 64) -> None:
        super().__init__()
        self.dim, self.heads, self.levels, self.slots = dim, heads, levels, slots
        self.center = nn.Parameter(torch.empty(levels, heads, slots, dim))
        self.level_weight = nn.Parameter(torch.zeros(levels))
        self.channel_mix = nn.Parameter(torch.zeros(levels, 2))
        nn.init.normal_(self.center, std=1 / math.sqrt(dim))

    def initial_state(self, q: Tensor) -> MVAState:
        levels = []
        for level in range(self.levels):
            keys = self.center[level].to(device=q.device, dtype=q.dtype)[None].expand(
                q.shape[0], -1, -1, -1
            )
            levels.append(
                SlotState(
                    keys,
                    torch.zeros_like(keys),
                    torch.zeros(
                        q.shape[0], self.heads, self.slots, device=q.device, dtype=torch.float32
                    ),
                )
            )
        return MVAState(tuple(levels))

    def forward(
        self, q: Tensor, k: Tensor, v: Tensor, state: MVAState | None = None
    ) -> tuple[Tensor, MVAState]:
        for name, value in (("q", q), ("k", k), ("v", v)):
            check_sequence(name, value, self.dim)
        if q.shape != k.shape or q.shape != v.shape or q.shape[2] != self.heads:
            raise ValueError("q, k, and v must share [B,T,H,D]")
        state = self.initial_state(q) if state is None else state
        current = list(state.levels)
        outputs: list[Tensor] = []
        level_scale = self.level_weight.softmax(0) * self.levels
        channel_scale = self.channel_mix.softmax(-1)

        for t in range(q.shape[1]):
            key_residual, value_residual = k[:, t], v[:, t]
            token_output = torch.zeros_like(q[:, t])
            for level in range(self.levels):
                memory = slot_update(key_residual, value_residual, current[level])
                selective = slot_read(q[:, t], memory, mode="softmax")
                smooth = slot_read(q[:, t], memory, mode="sigmoid")
                mixed = channel_scale[level, 0] * selective + channel_scale[level, 1] * smooth
                token_output = token_output + level_scale[level] * mixed

                reconstructed_key = slot_read(key_residual, memory, mode="softmax", field="keys")
                reconstructed_value = slot_read(key_residual, memory, mode="softmax")
                key_residual = key_residual - reconstructed_key
                value_residual = value_residual - reconstructed_value
                current[level] = memory
            outputs.append(token_output)
        return torch.stack(outputs, dim=1), MVAState(tuple(current))
