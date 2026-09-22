"""Multi-level RSA implemented by two-stage DeltaNet/Gated DeltaNet blocks.

Pure Delta and ``gated_key`` modes use no learned slot projection:

    route_l = (Gated)DeltaNet(q, key_l, key_l)            state [D,D]
    out_l   = (Gated)DeltaNet(route_l, key_l, value_l)    state [D,D]

The default ``gated`` mode uses a direct signed center-key slot projection:

For level ``l`` with key width D and M_l learned slots the computation is

    slot_l  = center_l @ key_l                            [B,T,H,M_l]
    route_l = GDN_transpose_g(q, key_l, slot_l, g_in)     state [D,M_l]
    out_l   = GDN(route_l, slot_l, value_l, g_out)        state [M_l,D]

Its first gate acts on columns of [D,M_l], while the second acts on rows of
[M_l,D]. This distinction cannot be represented by scalar-gate GDN when M_l!=D.
"""

from dataclasses import dataclass
import math
import os
from typing import Optional, Sequence

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from chunk_dn import chunk_dn, chunk_dn_transpose
from two_stage_delta_attention import delta_stage
from chunk_gdn_transpose import (
    chunk_gdn_key, chunk_gdn_key_dplr, chunk_gdn_transpose, chunk_gdn_transpose_g,
    chunk_gdn_transpose_chunkwise,
)
from fused_hasq_bridge import fused_hasq_bridge
from fused_hasq_bridge_multilevel import fused_hasq_bridge8, fused_hasq_bridge16
from fused_four_level_controls import fused_four_level_controls
from fused_two_stage_gdn import fused_two_stage_gdn
from fused_residual_slot import (
    fused_residual_slot,
    fused_residual_slot_pre_subtracted,
    fused_slot_projection,
)


def _scale_gradient(x: torch.Tensor, scale: float):
    return x.detach() + scale * (x - x.detach())


def _stabilize_transpose_gate(g: torch.Tensor):
    return torch.nan_to_num(
        g.float(), nan=-0.01, neginf=-0.03, posinf=-1e-5
    ).clamp(min=-0.03, max=-1e-5)


def _debug_finite(name: str, x: torch.Tensor, level: int):
    if os.environ.get("MULTI_DELTA_DEBUG_FINITE") != "1":
        return
    xf = x.detach().float()
    finite = torch.isfinite(xf)
    if not bool(finite.all()):
        count = int((~finite).sum())
        raise FloatingPointError(f"level={level} {name}: {count} non-finite values")
    if os.environ.get("MULTI_DELTA_DEBUG_VERBOSE") == "1":
        print(f"[multi-delta] level={level} {name} min={xf.min().item():.5g} "
              f"max={xf.max().item():.5g} rms={xf.square().mean().sqrt().item():.5g}", flush=True)


@dataclass
class MultiLevelDeltaState:
    # FLA layout: inner[l]=[B,H,D,M_l], outer[l]=[B,H,M_l,D].
    inner: tuple[Optional[torch.Tensor], ...]
    outer: tuple[Optional[torch.Tensor], ...]

    def as_external_rsa(self):
        return MultiLevelDeltaState(
            inner=tuple(None if x is None else x.transpose(-1, -2) for x in self.inner),
            outer=tuple(None if x is None else x.transpose(-1, -2) for x in self.outer),
        )


class LearnedMultiLevelDeltaState(nn.Module):
    def __init__(self, slot_sizes, num_heads, head_dim, std=0.002, grad_scale=0.1):
        super().__init__()
        self.slot_sizes = tuple(int(x) for x in slot_sizes)
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.std = std
        self.grad_scale = grad_scale
        self.inner = nn.ParameterList([
            nn.Parameter(torch.empty(num_heads, head_dim, m)) for m in self.slot_sizes
        ])
        self.outer = nn.ParameterList([
            nn.Parameter(torch.empty(num_heads, m, head_dim)) for m in self.slot_sizes
        ])
        self.reset_parameters()

    def reset_parameters(self):
        for state in (*self.inner, *self.outer):
            if state.device.type != "meta":
                nn.init.normal_(state, mean=0.0, std=self.std)

    def for_level(self, level: int, batch_size: int, *, dtype=None, device=None):
        hi = _scale_gradient(self.inner[level], self.grad_scale)
        ho = _scale_gradient(self.outer[level], self.grad_scale)
        if dtype is not None or device is not None:
            hi = hi.to(dtype=dtype or hi.dtype, device=device or hi.device)
            ho = ho.to(dtype=dtype or ho.dtype, device=device or ho.device)
        return (
            hi.unsqueeze(0).expand(batch_size, -1, -1, -1).contiguous(),
            ho.unsqueeze(0).expand(batch_size, -1, -1, -1).contiguous(),
        )

    def materialize(self, batch_size: int, *, dtype=None, device=None):
        """Materialize the learned prefix memory as explicit GDN states.

        Keeping this conversion at the attention boundary makes the recurrence
        receive real tensors instead of using ``None`` as an implicit sentinel.
        It also makes each level's prefix-memory gradient an explicit input to
        activation checkpointing.
        """
        pairs = [self.for_level(i, batch_size, dtype=dtype, device=device)
                 for i in range(len(self.slot_sizes))]
        return MultiLevelDeltaState(
            inner=tuple(pair[0] for pair in pairs),
            outer=tuple(pair[1] for pair in pairs),
        )


class LearnedSlotProjector(nn.Module):
    """Learned centers produce the original RSA slot sequence."""

    def __init__(self, slot_sizes, num_kv_heads, num_heads, head_dim,
                 decay_scale=64.0, grad_scale=0.1, use_gdn_gate=True):
        super().__init__()
        if num_heads % num_kv_heads:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        self.slot_sizes = tuple(int(x) for x in slot_sizes)
        self.num_kv_heads = num_kv_heads
        self.num_heads = num_heads
        self.groups = num_heads // num_kv_heads
        self.head_dim = head_dim
        self.grad_scale = grad_scale
        self.use_gdn_gate = bool(use_gdn_gate)
        self.center = nn.ParameterList([
            nn.Parameter(torch.empty(1, num_kv_heads, m, head_dim))
            for m in self.slot_sizes
        ])
        raw = math.log(math.expm1(max(float(decay_scale), 1e-3)))
        self.decay_scale_init_raw = raw
        self.decay_scale_raw = nn.ParameterList([
            nn.Parameter(torch.full((num_kv_heads, m), raw, dtype=torch.float32))
            for m in self.slot_sizes
        ] if self.use_gdn_gate else [])
        # A separate scalar dynamic decay for the GDN recurrence.  The vector
        # center gate still defines RSA slot values; it is not silently reduced.
        self.gdn_gate_center = nn.ParameterList([
            nn.Parameter(torch.empty(1, num_kv_heads, 1, head_dim))
            for _ in self.slot_sizes
        ] if self.use_gdn_gate else [])
        self.gdn_decay_scale_raw = nn.ParameterList([
            nn.Parameter(torch.full((num_kv_heads,), raw, dtype=torch.float32))
            for _ in self.slot_sizes
        ] if self.use_gdn_gate else [])
        self.reset_parameters()

    def reset_parameters(self):
        bound = 1.0 / math.sqrt(self.head_dim)
        for center in self.center:
            if center.device.type != "meta":
                nn.init.uniform_(center, -bound, bound)
        for center in self.gdn_gate_center:
            if center.device.type != "meta":
                nn.init.uniform_(center, -bound, bound)
        for raw in self.decay_scale_raw:
            if raw.device.type != "meta":
                with torch.no_grad():
                    raw.fill_(self.decay_scale_init_raw)
        for raw in self.gdn_decay_scale_raw:
            if raw.device.type != "meta":
                with torch.no_grad():
                    raw.fill_(self.decay_scale_init_raw)

    def forward(self, level: int, key: torch.Tensor):
        # This is the original RSA relation:
        # g=logsigmoid(center@key.T)/decay_scale, slot=1-exp(g).
        center = self.center[level]
        if self.groups != 1:
            center = center.repeat_interleave(self.groups, dim=1)
        logits = torch.einsum("bhmd,bthd->bthm", center.to(key.dtype), key)

        # DeltaNet already queries its recurrent state directly.  Preserve the
        # signed center-key similarity as the slot value; the logsigmoid/
        # expm1 construction was only needed when a learned center stood in for
        # the queried state in the older GLA approximation.
        if not self.use_gdn_gate:
            return logits

        scale = F.softplus(self.decay_scale_raw[level]).clamp_min(1e-3)
        if self.groups != 1:
            scale = scale.repeat_interleave(self.groups, dim=0)
        slot_log_weight = F.logsigmoid(logits.float()) / scale[None, None, :, :]
        # The lower bound makes checkpointed inverse reconstruction well
        # conditioned while retaining a useful dynamic positional decay.
        slot_log_weight = slot_log_weight.clamp(min=-0.03, max=-1e-5)
        slot_log_weight = _scale_gradient(slot_log_weight, self.grad_scale)
        slot = -torch.expm1(slot_log_weight).to(key.dtype)

        gate_center = self.gdn_gate_center[level]
        if self.groups != 1:
            gate_center = gate_center.repeat_interleave(self.groups, dim=1)
        scalar_logits = torch.einsum(
            "bhmd,bthd->bthm", gate_center.to(key.dtype), key).squeeze(-1)
        scalar_scale = F.softplus(self.gdn_decay_scale_raw[level]).clamp_min(1e-3)
        if self.groups != 1:
            scalar_scale = scalar_scale.repeat_interleave(self.groups, dim=0)
        scalar_gate = F.logsigmoid(scalar_logits.float()) / scalar_scale[None, None, :]
        scalar_gate = scalar_gate.clamp(min=-0.03, max=-1e-5)
        scalar_gate = _scale_gradient(scalar_gate, self.grad_scale)
        return slot, slot_log_weight, scalar_gate


class MultiLevelDeltaControls(nn.Module):
    """Per-level copy of the convergent single-level two-stage controls."""

    def __init__(self, levels, num_heads, head_dim, control_dim=None,
                 beta_init=0.1, beta_max=1.0, decay_init=0.01,
                 dynamic_scale=0.1, grad_scale=0.1):
        super().__init__()
        if not 0 < beta_init < beta_max <= 1:
            raise ValueError("require 0 < beta_init < beta_max <= 1")
        if not 0 < decay_init < 1:
            raise ValueError("decay_init is the positive rate -log(alpha)")
        self.levels = levels
        self.num_heads = num_heads
        self.control_dim = control_dim or num_heads * head_dim
        self.beta_max = beta_max
        self.beta_init = beta_init
        self.decay_init = decay_init
        self.dynamic_scale = dynamic_scale
        self.grad_scale = grad_scale
        self.beta_weight = nn.Parameter(
            torch.zeros(levels, 2, num_heads, self.control_dim))
        beta_logit = math.log(beta_init / (beta_max-beta_init))
        self.beta_logit_init = beta_logit
        self.beta_bias = nn.Parameter(torch.full((levels, 2, num_heads), beta_logit))
        self.decay_weight = nn.Parameter(
            torch.zeros(levels, 2, num_heads, self.control_dim))
        self.A_log = nn.Parameter(torch.zeros(levels, 2, num_heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.full(
            (levels, 2, num_heads), math.log(math.expm1(decay_init)), dtype=torch.float32))
        self.A_log._no_weight_decay = True
        self.dt_bias._no_weight_decay = True

    def reset_parameters(self):
        if self.beta_weight.device.type != "meta":
            with torch.no_grad():
                self.beta_weight.zero_()
                self.beta_bias.fill_(self.beta_logit_init)
                self.decay_weight.zero_()
                self.A_log.zero_()
                self.dt_bias.fill_(math.log(math.expm1(self.decay_init)))

    def forward(self, level: int, control: torch.Tensor, gated: bool):
        if control.ndim != 3 or control.shape[-1] != self.control_dim:
            raise ValueError(
                f"control must be [B,T,{self.control_dim}], got {tuple(control.shape)}")
        raw = torch.einsum(
            "btc,shc->bths", control, self.beta_weight[level].to(control.dtype)).float()
        raw = raw + self.beta_bias[level].transpose(0, 1)[None, None, :, :]
        beta = raw.sigmoid() * self.beta_max
        if not gated:
            return beta[..., 0], beta[..., 1], None, None

        dynamic = torch.einsum(
            "btc,shc->bths", control, self.decay_weight[level].to(control.dtype)).float()
        dt = (self.dt_bias[level].transpose(0, 1)[None, None, :, :]
              + self.dynamic_scale * dynamic)
        g = -self.A_log[level].exp().transpose(0, 1)[None, None, :, :] * F.softplus(dt)
        return beta[..., 0], beta[..., 1], g[..., 0], g[..., 1]

    def forward_all(self, control: torch.Tensor, gated: bool):
        """Project all four levels in two large GEMMs instead of eight small ones."""
        if control.ndim != 3 or control.shape[-1] != self.control_dim:
            raise ValueError(
                f"control must be [B,T,{self.control_dim}], got {tuple(control.shape)}")
        if gated and self.levels == 4:
            return fused_four_level_controls(
                control,
                self.beta_weight,
                self.beta_bias,
                self.decay_weight,
                self.A_log,
                self.dt_bias,
                beta_max=self.beta_max,
                dynamic_scale=self.dynamic_scale,
            )
        b, t, _ = control.shape
        l, s, h, c = self.beta_weight.shape
        beta_flat = F.linear(
            control,
            self.beta_weight.to(control.dtype).reshape(l*s*h, c),
        ).float().view(b, t, l, s, h)
        beta_flat = beta_flat + self.beta_bias[None, None, :, :, :]
        beta = beta_flat.sigmoid() * self.beta_max
        beta = beta.permute(2, 3, 0, 1, 4).contiguous()
        if not gated:
            return beta, None
        dynamic = F.linear(
            control,
            self.decay_weight.to(control.dtype).reshape(l*s*h, c),
        ).float().view(b, t, l, s, h)
        dt = dynamic * self.dynamic_scale
        dt = dt + self.dt_bias[None, None, :, :, :]
        a = self.A_log.exp()[None, None, :, :, :]
        g = (-a * F.softplus(dt)).permute(2, 3, 0, 1, 4).contiguous()
        return beta, g


class StableRouteMixer(nn.Module):
    def __init__(self, slot_sizes, cross_grad_scale=0.1, residual_scale=0.01):
        super().__init__()
        self.slot_sizes = tuple(slot_sizes)
        self.cross_grad_scale = cross_grad_scale
        self.residual_scale = residual_scale
        self.up = nn.ModuleList([nn.Linear(m, 2*m, bias=False) for m in self.slot_sizes])
        self.down = nn.ModuleList([nn.Linear(2*m, m, bias=False) for m in self.slot_sizes])
        self.cross = nn.ModuleList([
            nn.ModuleList([nn.Linear(self.slot_sizes[j], self.slot_sizes[i], bias=False)
                           for j in range(i)])
            for i in range(len(self.slot_sizes))
        ])
        self.reset_stable_parameters()

    def reset_stable_parameters(self):
        for up, down in zip(self.up, self.down):
            if up.weight.device.type != "meta":
                nn.init.xavier_uniform_(up.weight)
                nn.init.zeros_(down.weight)
        for projections in self.cross:
            for projection in projections:
                if projection.weight.device.type != "meta":
                    nn.init.zeros_(projection.weight)

    def forward(self, level: int, route: torch.Tensor, previous: Sequence[torch.Tensor]):
        mixed = route + self.residual_scale*self.down[level](F.gelu(self.up[level](route)))
        for source, projection in zip(previous, self.cross[level]):
            mixed = mixed * (2.0*torch.sigmoid(projection(
                _scale_gradient(source, self.cross_grad_scale))))
        return mixed


class StableOuterQueryBridge(nn.Module):
    """Build q_out = softmax(route) W_rs + q W_qs for stage two.

    The projections are shared across heads, matching the Linear projections
    in MulticodebookR_RLA_hasq.  Identity/zero initialization makes this an
    exact no-op for an existing two-stage checkpoint while allowing the direct
    q branch to receive a non-zero weight gradient on the first update.
    """

    def __init__(self, slot_sizes, head_dim, query_scale=1.0 / 16.0,
                 route_parameter_grad_scale=0.1):
        super().__init__()
        self.query_scale = float(query_scale)
        self.route_parameter_grad_scale = float(route_parameter_grad_scale)
        self.route = nn.ModuleList([
            nn.Linear(m, m, bias=False) for m in slot_sizes
        ])
        self.query = nn.ModuleList([
            nn.Linear(head_dim, m, bias=False) for m in slot_sizes
        ])
        self.reset_stable_parameters()

    def reset_stable_parameters(self):
        for route, query in zip(self.route, self.query):
            if route.weight.device.type != "meta":
                nn.init.eye_(route.weight)
                nn.init.zeros_(query.weight)

    def forward(self, level: int, route: torch.Tensor, q: torch.Tensor):
        # MulticodebookR_RLA_hasq uses q/16.  It is algebraically part of W_qs
        # and prevents the newly introduced branch from dominating global
        # gradient clipping.  W_rs starts as a redundant identity matrix, so
        # damp only that new parameter's gradient while preserving the exact
        # old gradient flowing from stage two back into ``route``.
        route_weight = _scale_gradient(
            self.route[level].weight, self.route_parameter_grad_scale)
        route_term = F.linear(route, route_weight)
        query_term = F.linear(q * self.query_scale, self.query[level].weight)
        return route_term + query_term


class StableResidualAdapter(nn.Module):
    def __init__(self, head_dim, expansion=2, scale=0.1):
        super().__init__()
        self.head_dim = head_dim
        self.scale = scale
        self.k_up = nn.Linear(head_dim, expansion*head_dim)
        self.k_down = nn.Linear(expansion*head_dim, head_dim)
        self.v_up = nn.Linear(head_dim, expansion*head_dim)
        self.v_down = nn.Linear(expansion*head_dim, head_dim)
        self.reset_stable_parameters()

    def reset_stable_parameters(self):
        for up, down in ((self.k_up, self.k_down), (self.v_up, self.v_down)):
            if up.weight.device.type != "meta":
                nn.init.xavier_uniform_(up.weight)
                nn.init.zeros_(up.bias)
                nn.init.zeros_(down.weight)
                nn.init.zeros_(down.bias)

    def forward(self, key_residual, value_residual):
        kn = F.rms_norm(key_residual.float(), (self.head_dim,)).to(key_residual.dtype)
        vn = F.rms_norm(value_residual.float(), (self.head_dim,)).to(value_residual.dtype)
        key = key_residual + self.scale*self.k_down(F.gelu(self.k_up(kn)))
        value = value_residual + self.scale*self.v_down(F.gelu(self.v_up(vn)))
        return key, value


class MultiLevelTwoStageDeltaAttention(nn.Module):
    def __init__(self, head_dim: int, num_heads: int,
                 num_kv_heads: Optional[int] = None, levels: int = 4,
                 slot_sizes: Sequence[int] | int = 64, mode: str = "gated",
                 control_dim: Optional[int] = None,
                 bridge: str = "softmax", bridge_temperature: float = 1.0,
                 beta_init: float = 0.1, beta_max: float = 1.0,
                 decay_scale: float = 64.0, decay_init: float = 0.01,
                 dynamic_scale: float = 0.1, state_std: float = 0.002,
                 residual_scale: float = 0.1, cross_level_grad_scale: float = 0.1,
                 control_grad_scale: float = 0.1, state_grad_scale: float = 0.1,
                 route_residual_scale: float = 0.01, execution: str = "fused",
                 slot_group_size: int = 16,
                 activation_checkpointing: bool = False,
                 **_compat):
        super().__init__()
        if isinstance(slot_sizes, int):
            slot_sizes = (slot_sizes,)*levels
        if len(slot_sizes) != levels:
            raise ValueError("slot_sizes must have one entry per level")
        if mode not in {"delta", "gated", "gated_key", "gated_slot"}:
            raise ValueError("mode must be delta, gated, gated_key, or gated_slot")
        if bridge not in {"softmax", "identity"}:
            raise ValueError("bridge must be softmax or identity")
        if execution not in {"loop", "unrolled", "fused"}:
            raise ValueError("invalid execution mode")
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads or num_heads
        self.levels = levels
        self.mode = mode
        self.control_dim = control_dim or num_heads * head_dim
        self.requested_slot_sizes = tuple(int(x) for x in slot_sizes)
        # Pure Delta is exactly DeltaNet(DeltaNet(q, k, k), k, v).  Its
        # intermediate feature is the key itself, so both recurrent states and
        # all route projections must use head_dim rather than a learned slot
        # count.  Keep configured slot sizes only for the gated RSA path.
        self.slot_sizes = ((head_dim,) * levels
                           if mode in {"delta", "gated_key"} else self.requested_slot_sizes)
        self.bridge = bridge
        self.bridge_temperature = bridge_temperature
        self.execution = execution
        self.phase2_enabled = True
        self.phase2_dual_enabled = True
        self.phase2_residual_enabled = True
        # Experimental exact-RSA boundary: k_{l+1}=k_l-o_l and
        # v_{l+1}=v_l-o_l, without the expansion MLP.  Kept opt-in because
        # existing checkpoints contain trained residual-adapter weights.
        self.phase2_direct_residual = False
        # Folding the slot GEMM into the already register-heavy two-stage
        # output kernel is correct but slower on A100; keep it available for
        # future architectures and use the tiled slot kernel by default.
        self.phase2_fused_next_slot = False
        self.slot_group_size = int(slot_group_size)
        self.activation_checkpointing = bool(activation_checkpointing)
        self.cross_level_grad_scale = cross_level_grad_scale
        self.state0 = LearnedMultiLevelDeltaState(
            self.slot_sizes, num_heads, head_dim, state_std, state_grad_scale)
        self.slots = (None if mode in {"delta", "gated_key"} else LearnedSlotProjector(
            self.slot_sizes, self.num_kv_heads, num_heads, head_dim,
            decay_scale, control_grad_scale, use_gdn_gate=(mode == "gated_slot")))
        self.controls = MultiLevelDeltaControls(
            levels, num_heads, head_dim, self.control_dim, beta_init, beta_max,
            decay_init, dynamic_scale, control_grad_scale)
        self.route_mixer = StableRouteMixer(
            self.slot_sizes, cross_level_grad_scale, route_residual_scale)
        # Only the direct-slot GDN path has M != D and requires the explicit
        # q: D -> M branch requested by the has-q formulation.
        self.outer_query_bridge = (StableOuterQueryBridge(self.slot_sizes, head_dim)
                                   if mode == "gated" else None)
        self.residual_adapters = nn.ModuleList([
            StableResidualAdapter(head_dim, scale=residual_scale) for _ in range(levels-1)])
        self.level_logits = nn.Parameter(torch.zeros(levels, dtype=torch.float32))

    def reset_stable_parameters(self):
        self.state0.reset_parameters()
        if self.slots is not None:
            self.slots.reset_parameters()
        self.controls.reset_parameters(); self.route_mixer.reset_stable_parameters()
        if self.outer_query_bridge is not None:
            self.outer_query_bridge.reset_stable_parameters()
        for adapter in self.residual_adapters:
            adapter.reset_stable_parameters()
        if self.level_logits.device.type != "meta":
            with torch.no_grad(): self.level_logits.zero_()

    def _unpack_state(self, state, level, batch_size):
        if state is None:
            return self.state0.for_level(level, batch_size)
        # Internal explicit per-level form used by activation checkpointing.
        if (isinstance(state, (tuple, list)) and len(state) == 2
                and (torch.is_tensor(state[0]) or state[0] is None)
                and (torch.is_tensor(state[1]) or state[1] is None)):
            hi, ho = state
        elif isinstance(state, MultiLevelDeltaState):
            hi, ho = state.inner[level], state.outer[level]
        else:
            hi, ho = state[0][level], state[1][level]
        # A partially populated generation cache falls back to the learned
        # prefix memory independently for the two recurrences.
        learned_hi = learned_ho = None
        if hi is None or ho is None:
            learned_hi, learned_ho = self.state0.for_level(level, batch_size)
        return learned_hi if hi is None else hi, learned_ho if ho is None else ho

    def _run_level(self, level, q, key, value, control, routes, initial_state,
                   output_final_state, valid, controls_all=None):
        if self.mode in {"delta", "gated_key"}:
            # No center/slot projection: the level's current key sequence is
            # both the value of the first DeltaNet and key of the second one.
            slot = key
            log_gate = scalar_gate = None
        elif self.mode == "gated":
            # Direct signed slot projection requested for the non-square
            # two-stage GDN: slot[b,t,h,m] = center[h,m] @ key[b,t,h].
            slot = self.slots(level, key)
            log_gate = scalar_gate = None
        else:
            slot, log_gate, scalar_gate = self.slots(level, key)
        if controls_all is None:
            beta_i, beta_o, g_i, g_o = self.controls(
                level, control, gated=self.mode in {"gated", "gated_key"})
        else:
            beta_all, gate_all = controls_all
            beta_i, beta_o = beta_all[level, 0], beta_all[level, 1]
            g_i = g_o = None
            if gate_all is not None:
                g_i, g_o = gate_all[level, 0], gate_all[level, 1]
        if self.mode == "gated":
            # The transpose kernel reconstructs chunk states in backward.
            # Rare large negative dynamic decays make that inverse ill
            # conditioned even though the forward decay exp(g) is finite.
            # This is the same safe range used by the earlier stable
            # transpose implementation; it leaves the initial g=-0.01 intact.
            g_i = _stabilize_transpose_gate(g_i)
            g_o = _stabilize_transpose_gate(g_o)
        _debug_finite("q", q, level); _debug_finite("key", key, level)
        _debug_finite("slot", slot, level)
        if self.mode in {"gated", "gated_key"}:
            _debug_finite("g_inner", g_i, level)
            _debug_finite("g_outer", g_o, level)
        elif self.mode == "gated_slot":
            _debug_finite("log_gate", log_gate, level)
            _debug_finite("scalar_gate", scalar_gate, level)
        _debug_finite("beta_i", beta_i, level); _debug_finite("beta_o", beta_o, level)
        if valid is not None:
            beta_i = beta_i*valid; beta_o = beta_o*valid
            if self.mode == "gated_slot":
                log_gate = log_gate*valid[..., None]
                scalar_gate = scalar_gate*valid
        hi, ho = self._unpack_state(initial_state, level, q.shape[0])
        _debug_finite("h_inner_0", hi, level); _debug_finite("h_outer_0", ho, level)
        if self.mode == "delta":
            inner, hi_final = chunk_dn_transpose(
                q, key, slot, beta_i.to(q.dtype), initial_state=hi,
                output_final_state=output_final_state, scale=1.0,
                use_qk_l2norm_in_kernel=True)
        elif self.mode == "gated_key":
            inner, hi_final = delta_stage(
                q, key, key, beta_i.to(q.dtype), g=g_i,
                initial_state=hi, output_final_state=output_final_state, scale=1.0)
        elif self.mode == "gated":
            inner, hi_final = chunk_gdn_transpose_g(
                q, key, slot, g_i, beta_i.to(q.dtype), initial_state=hi,
                output_final_state=output_final_state, scale=1.0,
                use_qk_l2norm_in_kernel=True)
        elif self.execution == "fused" and False:
            inner, hi_final = chunk_gdn_transpose_chunkwise(
                q, key, slot, log_gate, beta_i.to(q.dtype), initial_state=hi,
                output_final_state=output_final_state, scale=1.0,
                slot_group_size=self.slot_group_size)
        else:
            inner, hi_final = chunk_gdn_transpose_g(
                q, key, slot, scalar_gate, beta_i.to(q.dtype), initial_state=hi,
                output_final_state=output_final_state, scale=1.0,
                use_qk_l2norm_in_kernel=True)
        _debug_finite("inner", inner, level)
        # Four-level M=64 retains its lower-overhead pointer specialization.
        # Eight/sixteen-level kernels use a stacked level dimension and tiled
        # output slots, supporting M=64/128/256/512 and 0..7/0..15 histories.
        same_width_history = all(item.shape[-1] == slot.shape[-1] for item in routes)
        use_fused_bridge = (
            self.execution == "fused"
            and self.mode == "gated"
            and self.bridge == "softmax"
            and same_width_history
            and slot.shape[-1] in (64, 128, 256, 512)
            and q.shape[-1] <= 256
            and self.levels <= 16
        )
        if use_fused_bridge:
            # One autograd boundary serializes the complete inter-stage path
            # with Triton kernels: softmax -> route MLP -> all previous-route
            # factors -> W_rs + q/16 W_qs.  Both outputs are required because
            # route feeds subsequent levels while outer_query feeds stage two.
            bridge_op = (
                fused_hasq_bridge
                if self.levels <= 4 and slot.shape[-1] <= 64 and q.shape[-1] <= 128
                else fused_hasq_bridge8 if self.levels <= 8
                else fused_hasq_bridge16
            )
            route, outer_query = bridge_op(
                inner,
                q,
                self.route_mixer.up[level].weight,
                self.route_mixer.down[level].weight,
                self.outer_query_bridge.route[level].weight,
                self.outer_query_bridge.query[level].weight,
                routes,
                [projection.weight for projection in self.route_mixer.cross[level]],
                temperature=self.bridge_temperature,
                residual_scale=self.route_mixer.residual_scale,
                query_scale=self.outer_query_bridge.query_scale,
                cross_grad_scale=self.route_mixer.cross_grad_scale,
                route_parameter_grad_scale=(
                    self.outer_query_bridge.route_parameter_grad_scale),
            )
        else:
            route = (F.softmax(inner.float()/self.bridge_temperature, dim=-1).to(q.dtype)
                     if self.bridge == "softmax" else inner)
            route = self.route_mixer(level, route, routes)
            outer_query = (self.outer_query_bridge(level, route, q)
                           if self.outer_query_bridge is not None else route)
        _debug_finite("route", route, level)
        _debug_finite("outer_query", outer_query, level)
        if self.mode == "delta":
            out, ho_final = chunk_dn(
                outer_query, slot, value, beta_o.to(q.dtype), initial_state=ho,
                output_final_state=output_final_state, scale=1.0,
                use_qk_l2norm_in_kernel=True)
        elif self.mode == "gated_key":
            out, ho_final = delta_stage(
                outer_query, key, value, beta_o.to(q.dtype), g=g_o,
                initial_state=ho, output_final_state=output_final_state, scale=1.0)
        elif self.mode == "gated":
            # Keep the second stage on standard GDN; its key is the M-wide
            # slot because route is also M-wide.
            out, ho_final = delta_stage(
                outer_query, slot, value, beta_o.to(q.dtype), g=g_o,
                initial_state=ho, output_final_state=output_final_state, scale=1.0)
        elif self.execution == "fused" and False:
            out, ho_final = chunk_gdn_key_dplr(
                outer_query, slot, value, log_gate, beta_o.to(q.dtype), initial_state=ho,
                output_final_state=output_final_state, scale=1.0)
        else:
            out, ho_final = chunk_gdn_key(
                outer_query, slot, value, scalar_gate, beta_o.to(q.dtype), initial_state=ho,
                output_final_state=output_final_state, scale=1.0,
                use_qk_l2norm_in_kernel=True)
        _debug_finite("outer", out, level)
        if valid is not None:
            out = out*valid[..., None].to(out.dtype)
        return out, route, hi_final, ho_final

    def _forward_loop(self, q, key, value, control, initial_state, output_final_state, valid,
                      controls_all=None):
        outputs, routes, his, hos = [], [], [], []
        for level in range(self.levels):
            hi0, ho0 = self._unpack_state(initial_state, level, q.shape[0])
            can_checkpoint = (
                self.activation_checkpointing
                and self.training
                and torch.is_grad_enabled()
                and not output_final_state
                and controls_all is None
            )
            if can_checkpoint:
                # Non-reentrant checkpointing supports the Triton autograd
                # functions used by both GDN stages.  Previous routes are
                # explicit inputs so every cross-level gradient is preserved.
                def run_level(q_, key_, value_, control_, hi_, ho_, *routes_, level_=level):
                    out_, route_, _, _ = self._run_level(
                        level_, q_, key_, value_, control_, list(routes_), (hi_, ho_),
                        False, valid, None)
                    return out_, route_

                out, route = checkpoint(
                    run_level, q, key, value, control, hi0, ho0, *routes,
                    use_reentrant=False,
                )
                hi = ho = None
            else:
                out, route, hi, ho = self._run_level(
                    level, q, key, value, control, routes, (hi0, ho0),
                    output_final_state, valid, controls_all)
            outputs.append(out); routes.append(route); his.append(hi); hos.append(ho)
            if level+1 < self.levels:
                removed = _scale_gradient(out, self.cross_level_grad_scale)
                if self.phase2_direct_residual:
                    key, value = key - removed, value - removed
                else:
                    key, value = self.residual_adapters[level](
                        key - removed, value - removed)
        return outputs, his, hos

    def _forward_unrolled4(self, q, key, value, control, initial_state, output_final_state, valid,
                           controls_all=None):
        # Explicit expansion is a measured baseline for Python/dispatch overhead.
        outputs, routes, his, hos = [], [], [], []
        o0,r0,hi0,ho0 = self._run_level(0,q,key,value,control,routes,initial_state,output_final_state,valid,controls_all)
        outputs.append(o0); routes.append(r0); his.append(hi0); hos.append(ho0)
        x0 = _scale_gradient(o0,self.cross_level_grad_scale)
        key,value = self.residual_adapters[0](key-x0,value-x0)
        o1,r1,hi1,ho1 = self._run_level(1,q,key,value,control,routes,initial_state,output_final_state,valid,controls_all)
        outputs.append(o1); routes.append(r1); his.append(hi1); hos.append(ho1)
        x1 = _scale_gradient(o1,self.cross_level_grad_scale)
        key,value = self.residual_adapters[1](key-x1,value-x1)
        o2,r2,hi2,ho2 = self._run_level(2,q,key,value,control,routes,initial_state,output_final_state,valid,controls_all)
        outputs.append(o2); routes.append(r2); his.append(hi2); hos.append(ho2)
        x2 = _scale_gradient(o2,self.cross_level_grad_scale)
        key,value = self.residual_adapters[2](key-x2,value-x2)
        o3,r3,hi3,ho3 = self._run_level(3,q,key,value,control,routes,initial_state,output_final_state,valid,controls_all)
        outputs.append(o3); his.append(hi3); hos.append(ho3)
        return outputs,his,hos

    def _expanded_center(self, level, dtype):
        center = self.slots.center[level]
        if self.slots.groups != 1:
            center = center.repeat_interleave(self.slots.groups, dim=1)
        return center.squeeze(0).to(dtype).contiguous()

    def _forward_phase2_fused4(self, q, key, value, initial_state,
                               output_final_state, valid, controls_all):
        """Four-level exact path with fused chunk output and level boundaries.

        The two WY state scans remain chunk parallel.  For each level one
        Triton output kernel consumes both chunk states and performs the
        inner output, route/Has-Q and outer output without materializing the
        two intermediate sequences.  The next boundary fuses residual MLPs
        and its slot projection.
        """
        beta_all, gate_all = controls_all
        outputs, routes, his, hos = [], [], [], []
        slot = fused_slot_projection(key, self._expanded_center(0, key.dtype))
        for level in range(4):
            beta_i, beta_o = beta_all[level, 0], beta_all[level, 1]
            g_i = _stabilize_transpose_gate(gate_all[level, 0])
            g_o = _stabilize_transpose_gate(gate_all[level, 1])
            if valid is not None:
                beta_i = beta_i * valid
                beta_o = beta_o * valid
            hi, ho = self._unpack_state(initial_state, level, q.shape[0])
            if self.phase2_dual_enabled:
                next_center = None
                if (self.phase2_direct_residual and self.phase2_fused_next_slot
                        and level < 3):
                    next_center = self._expanded_center(level + 1, key.dtype)
                fused_level = fused_two_stage_gdn(
                    q, key, slot, value, g_i, beta_i.to(q.dtype),
                    g_o, beta_o.to(q.dtype), hi, ho,
                    self.route_mixer.up[level].weight,
                    self.route_mixer.down[level].weight,
                    self.outer_query_bridge.route[level].weight,
                    self.outer_query_bridge.query[level].weight,
                    routes,
                    [projection.weight for projection in self.route_mixer.cross[level]],
                    temperature=self.bridge_temperature,
                    residual_scale=self.route_mixer.residual_scale,
                    query_scale=self.outer_query_bridge.query_scale,
                    cross_grad_scale=self.route_mixer.cross_grad_scale,
                    route_parameter_grad_scale=(
                        self.outer_query_bridge.route_parameter_grad_scale),
                    output_final_state=output_final_state,
                    residual_grad_scale=self.cross_level_grad_scale,
                    return_residual=(level < 3),
                    next_center=next_center,
                )
                if level < 3:
                    if next_center is not None:
                        (out, route, hi_final, ho_final, key_base,
                         value_base, next_slot) = fused_level
                    else:
                        out, route, hi_final, ho_final, key_base, value_base = fused_level
                else:
                    out, route, hi_final, ho_final = fused_level
            else:
                out, route, hi_final, ho_final = self._run_level(
                    level, q, key, value, None, routes, initial_state,
                    output_final_state, valid, controls_all)
            if valid is not None:
                out = out * valid[..., None].to(out.dtype)
            outputs.append(out); routes.append(route)
            his.append(hi_final); hos.append(ho_final)
            if level < 3:
                adapter = self.residual_adapters[level]
                if self.phase2_direct_residual and self.phase2_dual_enabled:
                    key, value = key_base, value_base
                    if next_center is not None:
                        slot = next_slot
                    else:
                        slot = fused_slot_projection(
                            key, self._expanded_center(level + 1, key.dtype))
                elif self.phase2_residual_enabled:
                    if self.phase2_dual_enabled:
                        key, value, slot = fused_residual_slot_pre_subtracted(
                            key_base, value_base,
                            self._expanded_center(level + 1, key.dtype),
                            adapter.k_up.weight, adapter.k_up.bias,
                            adapter.k_down.weight, adapter.k_down.bias,
                            adapter.v_up.weight, adapter.v_up.bias,
                            adapter.v_down.weight, adapter.v_down.bias,
                            scale=adapter.scale,
                        )
                    else:
                        key, value, slot = fused_residual_slot(
                            key, value, out,
                            self._expanded_center(level + 1, key.dtype),
                            adapter.k_up.weight, adapter.k_up.bias,
                            adapter.k_down.weight, adapter.k_down.bias,
                            adapter.v_up.weight, adapter.v_up.bias,
                            adapter.v_down.weight, adapter.v_down.bias,
                            scale=adapter.scale,
                            cross_grad_scale=self.cross_level_grad_scale,
                        )
                else:
                    removed = _scale_gradient(out, self.cross_level_grad_scale)
                    key, value = adapter(key - removed, value - removed)
                    slot = self.slots(level + 1, key)
        return outputs, his, hos

    def forward(self, q, k, v, *, initial_state=None, output_final_state=False,
                token_mask=None, control_input=None):
        bsz, query_heads, seq_len, dim = q.shape
        if dim != self.head_dim or query_heads != self.num_heads:
            raise ValueError("unexpected q shape")
        if query_heads % k.shape[1]:
            raise ValueError("query heads must be divisible by KV heads")
        if k.shape[1] != query_heads:
            groups = query_heads//k.shape[1]
            k = k.repeat_interleave(groups,dim=1); v = v.repeat_interleave(groups,dim=1)
        qt = q.transpose(1,2).contiguous()
        kt = k.transpose(1,2).contiguous()
        vt = v.transpose(1,2).contiguous()
        if initial_state is None:
            # Every inner/outer recurrence receives a trainable prefix memory.
            # This is equivalent to the klistr/vlistr parameters in the
            # Multicodebook reference, while preserving [D,M]/[M,D] layouts.
            initial_state = self.state0.materialize(
                bsz, dtype=qt.dtype, device=qt.device)
        if control_input is None:
            control_input = qt.reshape(bsz, seq_len, -1)
        if control_input.shape[:2] != (bsz, seq_len):
            raise ValueError("control_input must share q's batch and time dimensions")
        control_input = control_input.contiguous()
        valid = None if token_mask is None else token_mask[:,-seq_len:].to(qt.dtype)[:,:,None]
        controls_all = None
        if self.levels == 4 and self.execution == "fused":
            controls_all = self.controls.forward_all(
                control_input, gated=self.mode in {"gated", "gated_key"})
        if (self.levels == 4 and self.execution == "fused" and self.phase2_enabled and
                self.mode == "gated" and self.bridge == "softmax"):
            outputs,his,hos = self._forward_phase2_fused4(
                qt,kt,vt,initial_state,output_final_state,valid,controls_all)
        elif self.levels == 4 and self.execution in {"unrolled","fused"}:
            outputs,his,hos = self._forward_unrolled4(
                qt,kt,vt,control_input,initial_state,output_final_state,valid,controls_all)
        else:
            outputs,his,hos = self._forward_loop(
                qt,kt,vt,control_input,initial_state,output_final_state,valid,controls_all)
        weights = self.level_logits.softmax(0)*self.levels
        total = sum(w.to(outputs[0].dtype)*o for w,o in zip(weights,outputs))
        final = MultiLevelDeltaState(tuple(his),tuple(hos))
        return total.transpose(1,2).contiguous(),final


__all__ = ["MultiLevelDeltaState","LearnedMultiLevelDeltaState",
           "LearnedSlotProjector","MultiLevelDeltaControls","StableRouteMixer",
           "StableResidualAdapter","MultiLevelTwoStageDeltaAttention"]
