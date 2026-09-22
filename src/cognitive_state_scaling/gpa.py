"""GPA: KV-cache approximation as an explicit, inspectable state machine."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn

from .common import SlotState, check_sequence, slot_read, slot_update


@dataclass(frozen=True)
class GPALevelState:
    memory: SlotState
    position: Tensor  # [B,H,M,D]


@dataclass(frozen=True)
class GPAState:
    levels: tuple[GPALevelState, ...]

    def detach(self) -> "GPAState":
        return GPAState(
            tuple(GPALevelState(x.memory.detach(), x.position.detach()) for x in self.levels)
        )


class GPA(nn.Module):
    """Reference implementation of GPA's five-principle design.

    It combines bounded normalized assignment, position/content separation,
    residual multi-level compression, cross-level routing, and a direct-query
    plus nonlinear state-read channel.  This is a semantic baseline, not the
    fused implementation used for large-model training.
    """

    def __init__(self, dim: int, heads: int, levels: int = 3, slots: int = 64) -> None:
        super().__init__()
        self.dim, self.heads, self.levels, self.slots = dim, heads, levels, slots
        self.center = nn.Parameter(torch.empty(levels, heads, slots, dim))
        self.direct = nn.Parameter(torch.eye(dim).repeat(levels, 1, 1))
        self.nonlinear = nn.Parameter(torch.eye(dim).repeat(levels, 1, 1))
        self.level_weight = nn.Parameter(torch.zeros(levels))
        nn.init.normal_(self.center, std=1 / math.sqrt(dim))

    def initial_state(self, q: Tensor) -> GPAState:
        levels = []
        for level in range(self.levels):
            keys = self.center[level].to(device=q.device, dtype=q.dtype)[None].expand(
                q.shape[0], -1, -1, -1
            )
            memory = SlotState(
                keys,
                torch.zeros_like(keys),
                torch.zeros(
                    q.shape[0], self.heads, self.slots, device=q.device, dtype=torch.float32
                ),
            )
            levels.append(GPALevelState(memory, torch.zeros_like(memory.keys)))
        return GPAState(tuple(levels))

    def forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        *,
        position: Tensor | None = None,
        state: GPAState | None = None,
    ) -> tuple[Tensor, GPAState]:
        for name, value in (("q", q), ("k", k), ("v", v)):
            check_sequence(name, value, self.dim)
        if q.shape != k.shape or q.shape != v.shape or q.shape[2] != self.heads:
            raise ValueError("q, k, and v must share [B,T,H,D]")
        if position is None:
            position = torch.zeros_like(k)
        check_sequence("position", position, self.dim)
        state = self.initial_state(q) if state is None else state
        current = list(state.levels)
        outputs: list[Tensor] = []
        level_scale = self.level_weight.softmax(0) * self.levels

        for t in range(q.shape[1]):
            key_residual, value_residual = k[:, t], v[:, t]
            token = torch.zeros_like(q[:, t])
            previous_route: Tensor | None = None
            for level in range(self.levels):
                old = current[level]
                read_query = key_residual
                memory = slot_update(key_residual, value_residual, old.memory)

                # Position is stored separately and assigned by the same content routing.
                score = torch.einsum("bhd,bhmd->bhm", key_residual, memory.keys)
                assignment = score.float().softmax(-1).to(q.dtype)
                pos = old.position + assignment[..., None] * (
                    position[:, t, :, None, :] - old.position
                ) / memory.count.clamp_min(1.0)[..., None].to(q.dtype)

                selective = slot_read(q[:, t], memory, mode="softmax")
                smooth = slot_read(q[:, t], memory, mode="sigmoid")
                direct = torch.einsum("bhd,de->bhe", q[:, t], self.direct[level].to(q.dtype))
                nonlinear = torch.einsum(
                    "bhd,de->bhe", smooth.sigmoid(), self.nonlinear[level].to(q.dtype)
                )
                route = (selective + direct + nonlinear) / 3.0
                if previous_route is not None:
                    route = route * previous_route.sigmoid()
                token = token + level_scale[level] * route
                previous_route = route

                key_residual = key_residual - slot_read(
                    read_query, memory, mode="softmax", field="keys"
                )
                value_residual = value_residual - slot_read(read_query, memory, mode="softmax")
                current[level] = GPALevelState(memory, pos)
            outputs.append(token)
        return torch.stack(outputs, dim=1), GPAState(tuple(current))
