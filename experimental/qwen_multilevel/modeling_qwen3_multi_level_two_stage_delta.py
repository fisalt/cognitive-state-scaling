"""Qwen3 with hierarchical multi-level two-stage DeltaNet attention."""

from typing import Optional
import os

import torch
from torch import nn

import modeling_qwen3c_cptz as base
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer as NativeQwen3DecoderLayer
from multi_level_two_stage_delta_attention import (
    LearnedMultiLevelDeltaState,
    LearnedSlotProjector,
    MultiLevelDeltaControls,
    MultiLevelTwoStageDeltaAttention,
    StableResidualAdapter,
    StableRouteMixer,
)


class Qwen3MultiLevelTwoStageDeltaAttention(nn.Module):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.hidden_size = config.hidden_size
        self.backward_scale = float(getattr(config, "multi_delta_backward_scale", 1e-2))

        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(
            config.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )
        self.q_norm = base.Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = base.Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.out_norm = base.Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        slot_sizes = getattr(config, "multi_delta_slot_sizes", "64,64,64,64")
        if isinstance(slot_sizes, str):
            slot_sizes = tuple(int(x.strip()) for x in slot_sizes.split(",") if x.strip())
        self.multi_delta = MultiLevelTwoStageDeltaAttention(
            head_dim=self.head_dim,
            num_heads=self.num_heads,
            num_kv_heads=self.num_key_value_heads,
            levels=int(getattr(config, "multi_delta_levels", 4)),
            slot_sizes=slot_sizes,
            mode=getattr(config, "multi_delta_mode", "gated"),
            control_dim=self.hidden_size,
            bridge=getattr(config, "multi_delta_bridge", "softmax"),
            bridge_temperature=float(getattr(config, "multi_delta_bridge_temperature", 1.0)),
            beta_init=float(getattr(config, "multi_delta_beta_init", 0.1)),
            beta_max=float(getattr(config, "multi_delta_beta_max", 1.0)),
            decay_scale=float(getattr(config, "multi_delta_decay_scale", 64.0)),
            decay_init=float(getattr(config, "multi_delta_decay_init", 0.01)),
            dynamic_scale=float(getattr(config, "multi_delta_dynamic_scale", 0.1)),
            state_std=float(getattr(config, "multi_delta_state_std", 0.002)),
            residual_scale=float(getattr(config, "multi_delta_residual_scale", 0.1)),
            cross_level_grad_scale=float(getattr(config, "multi_delta_cross_grad_scale", 0.1)),
            control_grad_scale=float(getattr(config, "multi_delta_control_grad_scale", 0.1)),
            state_grad_scale=float(getattr(config, "multi_delta_state_grad_scale", 0.1)),
            route_residual_scale=float(getattr(config, "multi_delta_route_residual_scale", 0.01)),
            execution=getattr(config, "multi_delta_execution", "fused"),
            slot_group_size=int(getattr(config, "multi_delta_slot_group_size", 16)),
            activation_checkpointing=bool(
                getattr(config, "multi_delta_activation_checkpointing", False)),
        )
        self.multi_delta.phase2_direct_residual = bool(
            getattr(config, "multi_delta_direct_residual", False))
        self.multi_delta.phase2_fused_next_slot = bool(
            getattr(config, "multi_delta_fused_next_slot", False))

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values=None,
        use_cache: bool = False,
        cache_position=None,
        **kwargs,
    ):
        bsz, q_len, _ = hidden_states.shape
        q = self.q_norm(
            self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim)
        ).transpose(1, 2)
        k = self.k_norm(
            self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim)
        ).transpose(1, 2)
        v = self.v_proj(hidden_states).view(
            bsz, q_len, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)
        if position_embeddings is not None:
            cos, sin = position_embeddings
            # Preserve Qwen3's original RoPE before either pure DeltaNet stage.
            q_rope, k_rope = base.apply_rotary_pos_emb(q, k, cos, sin)
        else:
            q_rope, k_rope = q, k

        initial_state = None
        if past_key_values is not None:
            # Native Qwen3 layers need the transformers DynamicCache layout,
            # while this replacement layer keeps a compact recurrent state.
            # Store that state beside (rather than inside) the native KV cache
            # so generation can use both cache types at once.
            recurrent_states = getattr(past_key_values, "multi_delta_recurrent_states", None)
            if recurrent_states is not None:
                initial_state = recurrent_states.get(self.layer_idx)
            elif hasattr(past_key_values, "states") and len(past_key_values.states) > self.layer_idx:
                # Backward compatibility with the repository's legacy cache.
                layer_cache = past_key_values.states[self.layer_idx]
                if isinstance(layer_cache, dict):
                    initial_state = layer_cache.get("recurrent_state")
        token_mask = attention_mask if attention_mask is not None and attention_mask.ndim == 2 else None
        try:
            out, final_state = self.multi_delta(
                q_rope.contiguous(),
                k_rope.contiguous(),
                v.contiguous(),
                initial_state=initial_state,
                output_final_state=use_cache,
                token_mask=token_mask,
                control_input=hidden_states,
            )
        except FloatingPointError as exc:
            raise FloatingPointError(f"attention layer={self.layer_idx}: {exc}") from exc
        if os.environ.get("MULTI_DELTA_DEBUG_FINITE") == "1" and not bool(torch.isfinite(out).all()):
            raise FloatingPointError(f"attention layer {self.layer_idx} produced non-finite output")
        if use_cache and past_key_values is not None:
            recurrent_states = getattr(past_key_values, "multi_delta_recurrent_states", None)
            if recurrent_states is None:
                recurrent_states = {}
                setattr(past_key_values, "multi_delta_recurrent_states", recurrent_states)
            recurrent_states[self.layer_idx] = final_state
        out = self.out_norm(out)
        out = out.transpose(1, 2).reshape(bsz, q_len, -1).contiguous()
        projected = self.o_proj(out.to(self.o_proj.weight.dtype))
        # Preserve the forward model exactly while preventing the recurrent
        # branch Jacobian from overwhelming Qwen's residual gradient path.
        projected = projected.detach() + self.backward_scale * (projected - projected.detach())
        return projected, None


class Qwen3MultiLevelTwoStageDeltaDecoderLayer(base.GradientCheckpointingLayer):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Qwen3MultiLevelTwoStageDeltaAttention(config, layer_idx)
        self.mlp = base.Qwen3MLP(config)
        self.input_layernorm = base.Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = base.Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    forward = base.Qwen3DecoderLayer.forward


def _reset_multilevel_module(module):
    if isinstance(module, LearnedMultiLevelDeltaState):
        module.reset_parameters()
    elif isinstance(module, LearnedSlotProjector):
        module.reset_parameters()
    elif isinstance(module, MultiLevelDeltaControls):
        module.reset_parameters()
    elif isinstance(module, StableRouteMixer):
        module.reset_stable_parameters()
    elif isinstance(module, StableResidualAdapter):
        module.reset_stable_parameters()


class Qwen3MultiLevelTwoStageDeltaModel(base.Qwen3Model):
    def __init__(self, config):
        base.Qwen3PreTrainedModel.__init__(self, config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        replace_layers = getattr(config, "multi_delta_replace_layers", None)
        if replace_layers is None:
            # Backwards compatibility: old checkpoints replaced every layer.
            selected = set(range(config.num_hidden_layers))
        elif isinstance(replace_layers, str):
            selected = {
                (config.num_hidden_layers + int(item) if int(item) < 0 else int(item))
                for item in replace_layers.split(",") if item.strip()
            }
        else:
            selected = {
                (config.num_hidden_layers + int(item) if int(item) < 0 else int(item))
                for item in replace_layers
            }
        invalid = selected.difference(range(config.num_hidden_layers))
        if invalid:
            raise ValueError(f"invalid multi_delta_replace_layers: {sorted(invalid)}")
        self.multi_delta_replace_layers = tuple(sorted(selected))
        self.layers = nn.ModuleList([
            (Qwen3MultiLevelTwoStageDeltaDecoderLayer(config, i)
             if i in selected else NativeQwen3DecoderLayer(config, i))
            for i in range(config.num_hidden_layers)
        ])
        self.norm = base.Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = base.Qwen3RotaryEmbedding(config=config)
        self.gradient_checkpointing = True
        self.has_sliding_layers = "sliding_attention" in config.layer_types
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        _reset_multilevel_module(module)


class Qwen3MultiLevelTwoStageDeltaForCausalLM(base.Qwen3ForCausalLM):
    def __init__(self, config):
        base.Qwen3PreTrainedModel.__init__(self, config)
        self.model = Qwen3MultiLevelTwoStageDeltaModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        _reset_multilevel_module(module)


__all__ = [
    "Qwen3MultiLevelTwoStageDeltaAttention",
    "Qwen3MultiLevelTwoStageDeltaDecoderLayer",
    "Qwen3MultiLevelTwoStageDeltaModel",
    "Qwen3MultiLevelTwoStageDeltaForCausalLM",
]
