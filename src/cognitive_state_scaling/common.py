"""Small, explicit state primitives shared by the reference operators.

All public operators use ``[batch, time, heads, width]`` tensors.  The code is
deliberately written as an auditable recurrent reference, not as a throughput
kernel.  Optimized Triton implementations can target these semantics.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F


def check_sequence(name: str, value: Tensor, width: int | None = None) -> None:
    if value.ndim != 4:
        raise ValueError(f"{name} must have shape [B,T,H,D], got {tuple(value.shape)}")
    if width is not None and value.shape[-1] != width:
        raise ValueError(f"{name} width must be {width}, got {value.shape[-1]}")


def expand_control(value: Tensor | float, like: Tensor) -> Tensor:
    """Return a ``[B,T,H]`` control without silently changing its meaning."""

    if not torch.is_tensor(value):
        return torch.full(like.shape[:-1], float(value), device=like.device, dtype=like.dtype)
    if value.ndim == 4 and value.shape[-1] == 1:
        value = value.squeeze(-1)
    if value.shape != like.shape[:-1]:
        raise ValueError(f"control must have shape {tuple(like.shape[:-1])}, got {tuple(value.shape)}")
    return value.to(device=like.device, dtype=like.dtype)


def stable_l2_normalize(value: Tensor) -> Tensor:
    return F.normalize(value.float(), dim=-1, eps=1e-6).to(value.dtype)


@dataclass(frozen=True)
class SlotState:
    """One level of a bounded associative memory.

    ``keys`` and ``values`` have shape ``[B,H,M,D]`` and ``count`` has shape
    ``[B,H,M]``.  ``count`` makes the online update an adaptive running average.
    """

    keys: Tensor
    values: Tensor
    count: Tensor

    def detach(self) -> "SlotState":
        return SlotState(self.keys.detach(), self.values.detach(), self.count.detach())


def empty_slot_state(
    batch: int,
    heads: int,
    slots: int,
    width: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> SlotState:
    keys = torch.zeros(batch, heads, slots, width, device=device, dtype=dtype)
    values = torch.zeros_like(keys)
    count = torch.zeros(batch, heads, slots, device=device, dtype=torch.float32)
    return SlotState(keys, values, count)


def slot_read(
    query: Tensor, state: SlotState, *, mode: str = "softmax", field: str = "values"
) -> Tensor:
    scores = torch.einsum("bhd,bhmd->bhm", stable_l2_normalize(query), stable_l2_normalize(state.keys))
    if mode == "softmax":
        weight = scores.float().softmax(dim=-1).to(query.dtype)
    elif mode == "sigmoid":
        weight = scores.float().sigmoid()
        weight = (weight / weight.sum(dim=-1, keepdim=True).clamp_min(1e-6)).to(query.dtype)
    else:
        raise ValueError("mode must be 'softmax' or 'sigmoid'")
    if field == "values":
        memory = state.values
    elif field == "keys":
        memory = state.keys
    else:
        raise ValueError("field must be 'keys' or 'values'")
    return torch.einsum("bhm,bhmd->bhd", weight, memory)


def slot_update(key: Tensor, value: Tensor, state: SlotState, temperature: float = 1.0) -> SlotState:
    scores = torch.einsum(
        "bhd,bhmd->bhm", stable_l2_normalize(key), stable_l2_normalize(state.keys)
    )
    assignment = (scores.float() / temperature).softmax(dim=-1)
    count = state.count + assignment
    rate = (assignment / count.clamp_min(1.0)).to(key.dtype)
    keys = state.keys + rate[..., None] * (key[:, :, None, :] - state.keys)
    values = state.values + rate[..., None] * (value[:, :, None, :] - state.values)
    return SlotState(keys, values, count)


def gated_delta_step(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    state: Tensor,
    *,
    beta: Tensor,
    log_decay: Tensor,
) -> tuple[Tensor, Tensor]:
    """One normalized gated DeltaNet step.

    State layout is ``[B,H,D_key,D_value]``.  The scalar gate decays the whole
    temporal state; it does not ambiguously gate a transposed feature axis.
    """

    key_n = stable_l2_normalize(key)
    query_n = stable_l2_normalize(query)
    state = state * log_decay.float().exp().to(state.dtype)[..., None, None]
    prediction = torch.einsum("bhd,bhdv->bhv", key_n, state)
    residual = value - prediction
    state = state + beta[..., None, None] * key_n[..., :, None] * residual[..., None, :]
    output = torch.einsum("bhd,bhdv->bhv", query_n, state)
    return output, state
