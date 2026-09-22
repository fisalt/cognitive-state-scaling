"""Qwen3.5 text model with only full-attention blocks replaced by multi-level GDN."""

from __future__ import annotations

import os
from typing import Optional

import torch
from torch import nn

import modeling_qwen3_5_cptz as base
from multi_level_two_stage_delta_attention import (
    LearnedMultiLevelDeltaState,
    LearnedSlotProjector,
    MultiLevelDeltaControls,
    MultiLevelTwoStageDeltaAttention,
    StableOuterQueryBridge,
    StableResidualAdapter,
    StableRouteMixer,
)


class Qwen3_5MultiLevelAttention(nn.Module):
    """Drop-in replacement for a Qwen3.5 full-attention token mixer.

    Projection shapes, RoPE, and Qwen3.5's output query gate are preserved so
    q/k/v/o and norm weights load directly from the pretrained full-attention
    block.  Only the quadratic attention operation is replaced.
    """

    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.head_dim = getattr(
            config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.backward_scale = float(
            getattr(config, "multi_delta_backward_scale", 1e-2))

        # The first half of q_proj is q and the second half is Qwen3.5's
        # multiplicative output gate, exactly matching Qwen3_5Attention.
        self.q_proj = nn.Linear(
            config.hidden_size, self.num_heads * self.head_dim * 2,
            bias=config.attention_bias)
        self.k_proj = nn.Linear(
            config.hidden_size, self.num_key_value_heads * self.head_dim,
            bias=config.attention_bias)
        self.v_proj = nn.Linear(
            config.hidden_size, self.num_key_value_heads * self.head_dim,
            bias=config.attention_bias)
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, config.hidden_size,
            bias=config.attention_bias)
        self.q_norm = base.Qwen3_5RMSNorm(
            self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = base.Qwen3_5RMSNorm(
            self.head_dim, eps=config.rms_norm_eps)
        self.out_norm = base.Qwen3_5RMSNorm(
            self.head_dim, eps=config.rms_norm_eps)

        levels = int(getattr(config, "multi_delta_levels", 8))
        slot_sizes = getattr(
            config, "multi_delta_slot_sizes", ",".join(["128"] * levels))
        if isinstance(slot_sizes, str):
            slot_sizes = tuple(int(item) for item in slot_sizes.split(","))
        self.multi_delta = MultiLevelTwoStageDeltaAttention(
            head_dim=self.head_dim,
            num_heads=self.num_heads,
            num_kv_heads=self.num_key_value_heads,
            levels=levels,
            slot_sizes=slot_sizes,
            mode=getattr(config, "multi_delta_mode", "gated"),
            control_dim=config.hidden_size,
            bridge=getattr(config, "multi_delta_bridge", "softmax"),
            bridge_temperature=float(
                getattr(config, "multi_delta_bridge_temperature", 1.0)),
            beta_init=float(getattr(config, "multi_delta_beta_init", 0.1)),
            beta_max=float(getattr(config, "multi_delta_beta_max", 0.9)),
            decay_scale=float(
                getattr(config, "multi_delta_decay_scale", 64.0)),
            decay_init=float(getattr(config, "multi_delta_decay_init", 0.01)),
            dynamic_scale=float(
                getattr(config, "multi_delta_dynamic_scale", 0.1)),
            state_std=float(getattr(config, "multi_delta_state_std", 0.002)),
            residual_scale=float(
                getattr(config, "multi_delta_residual_scale", 0.1)),
            cross_level_grad_scale=float(
                getattr(config, "multi_delta_cross_grad_scale", 0.1)),
            control_grad_scale=float(
                getattr(config, "multi_delta_control_grad_scale", 0.1)),
            state_grad_scale=float(
                getattr(config, "multi_delta_state_grad_scale", 0.1)),
            route_residual_scale=float(
                getattr(config, "multi_delta_route_residual_scale", 0.01)),
            execution=getattr(config, "multi_delta_execution", "loop"),
            slot_group_size=int(
                getattr(config, "multi_delta_slot_group_size", 16)),
            activation_checkpointing=bool(
                getattr(config, "multi_delta_activation_checkpointing", True)),
        )
        self.multi_delta.phase2_direct_residual = bool(
            getattr(config, "multi_delta_direct_residual", True))

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values=None,
        **kwargs,
    ):
        if past_key_values is not None and self.training:
            raise ValueError("recurrent cache must be disabled during training")
        batch, length, _ = hidden_states.shape
        projected = self.q_proj(hidden_states).view(
            batch, length, self.num_heads, self.head_dim * 2)
        q, output_gate = torch.chunk(projected, 2, dim=-1)
        output_gate = output_gate.reshape(batch, length, -1)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(
            self.k_proj(hidden_states).view(
                batch, length, self.num_key_value_heads, self.head_dim)
        ).transpose(1, 2)
        v = self.v_proj(hidden_states).view(
            batch, length, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)

        if position_embeddings is not None:
            cos, sin = position_embeddings
            q, k = base.apply_rotary_pos_emb(q, k, cos, sin)
        token_mask = attention_mask if (
            attention_mask is not None and attention_mask.ndim == 2) else None
        # Keep the two recurrent states for every level in the same cache
        # entry used by the native Qwen3.5 linear-attention blocks.  The
        # cache object is mutated in place, so the decoder layer does not
        # need to return an additional attention-specific cache value.
        initial_state = None
        if past_key_values is not None:
            # Match the proven Qwen3 implementation: replacement-layer
            # states live beside the native cache layers.  GenerationMixin
            # may construct a standard DynamicCache whose original
            # full-attention entries are DynamicLayer objects, so attaching
            # the state to those entries is not portable.
            recurrent_states = getattr(
                past_key_values, "multi_delta_recurrent_states", None
            )
            if recurrent_states is not None:
                initial_state = recurrent_states.get(self.layer_idx)

        out, final_state = self.multi_delta(
            q.contiguous(), k.contiguous(), v.contiguous(),
            initial_state=initial_state,
            output_final_state=past_key_values is not None,
            token_mask=token_mask, control_input=hidden_states,
        )
        if past_key_values is not None:
            recurrent_states = getattr(
                past_key_values, "multi_delta_recurrent_states", None
            )
            if recurrent_states is None:
                recurrent_states = {}
                setattr(
                    past_key_values,
                    "multi_delta_recurrent_states",
                    recurrent_states,
                )
            recurrent_states[self.layer_idx] = final_state
        if os.environ.get("MULTI_DELTA_DEBUG_FINITE") == "1" and not bool(
                torch.isfinite(out).all()):
            raise FloatingPointError(
                f"Qwen3.5 attention layer {self.layer_idx} is non-finite")
        out = self.out_norm(out).transpose(1, 2).reshape(batch, length, -1)
        out = out * torch.sigmoid(output_gate)
        out = self.o_proj(out.to(self.o_proj.weight.dtype))
        return out.detach() + self.backward_scale * (out - out.detach()), None


class Qwen3_5MultiLevelDecoderLayer(base.Qwen3_5DecoderLayer):
    def __init__(self, config, layer_idx: int):
        super().__init__(config, layer_idx)
        if self.block_type == "full_attention":
            self.self_attn = Qwen3_5MultiLevelAttention(config, layer_idx)


def _reset_multilevel_module(module):
    if isinstance(module, LearnedMultiLevelDeltaState):
        module.reset_parameters()
    elif isinstance(module, LearnedSlotProjector):
        module.reset_parameters()
    elif isinstance(module, MultiLevelDeltaControls):
        module.reset_parameters()
    elif isinstance(module, StableRouteMixer):
        module.reset_stable_parameters()
    elif isinstance(module, StableOuterQueryBridge):
        module.reset_stable_parameters()
    elif isinstance(module, StableResidualAdapter):
        module.reset_stable_parameters()


class Qwen3_5MultiLevelTextModel(base.Qwen3_5TextModel):
    def __init__(self, config):
        base.Qwen3_5PreTrainedModel.__init__(self, config)
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList([
            Qwen3_5MultiLevelDecoderLayer(config, layer_idx)
            for layer_idx in range(config.num_hidden_layers)
        ])
        self.norm = base.Qwen3_5RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = base.Qwen3_5TextRotaryEmbedding(config=config)
        self.gradient_checkpointing = False
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        _reset_multilevel_module(module)


class Qwen3_5MultiLevelForCausalLM(base.Qwen3_5ForCausalLM):
    def __init__(self, config):
        base.Qwen3_5PreTrainedModel.__init__(self, config)
        self.model = Qwen3_5MultiLevelTextModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        _reset_multilevel_module(module)


def freeze_except_replaced_attention(model: nn.Module):
    """Freeze native linear-attention/MLP/embedding weights exactly as requested."""
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    replaced = []
    for name, module in model.named_modules():
        if isinstance(module, Qwen3_5MultiLevelAttention):
            replaced.append(name)
            for parameter in module.parameters():
                parameter.requires_grad_(True)
    if not replaced:
        raise RuntimeError("Qwen3.5 config contains no replaced full-attention layer")
    return tuple(replaced)


__all__ = [
    "Qwen3_5MultiLevelAttention",
    "Qwen3_5MultiLevelDecoderLayer",
    "Qwen3_5MultiLevelTextModel",
    "Qwen3_5MultiLevelForCausalLM",
    "freeze_except_replaced_attention",
]
