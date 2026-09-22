"""Qwen3 with true current-state-query RSA backed by custom Triton kernels."""

from typing import Optional

import torch
from torch import nn

import modeling_qwen3c_cptz as base
from linear_state_attention_triton_v4 import triton_true_chunkwise_rsa


class LearnedRSAState(nn.Module):
    def __init__(self, num_heads: int, num_slots: int, head_dim: int, std: float):
        super().__init__()
        self.num_heads = num_heads
        self.num_slots = num_slots
        self.head_dim = head_dim
        self.weight = nn.Parameter(torch.empty(num_heads * num_slots, head_dim))
        nn.init.normal_(self.weight, mean=0.0, std=std)

    def forward(self):
        return self.weight.view(1, self.num_heads, self.num_slots, self.head_dim)


class Qwen3TrueRSAAttention(nn.Module):
    """Qwen attention projections with tied K/V recurrent state attention."""

    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.hidden_size = config.hidden_size
        self.num_slots = int(getattr(config, "rsa_num_slots", 64))
        self.routing_beta = float(getattr(config, "rsa_routing_beta", 1.0))
        self.chunk_size = int(getattr(config, "rsa_chunk_size", 128))
        self.route_grad_scale = float(getattr(config, "rsa_route_grad_scale", 1.0))

        self.q_proj = nn.Linear(
            config.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )
        self.q_norm = base.Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = base.Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.out_norm = base.Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)

        # The requested K=V setting uses one learned S0 for both states.
        self.state0 = LearnedRSAState(
            self.num_heads,
            self.num_slots,
            self.head_dim,
            std=getattr(config, "initializer_range", 0.02),
        )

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
        q_shape = (bsz, q_len, self.num_heads, self.head_dim)
        kv_shape = (bsz, q_len, self.num_key_value_heads, self.head_dim)
        q = self.q_norm(self.q_proj(hidden_states).view(q_shape)).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).view(kv_shape)).transpose(1, 2)

        if position_embeddings is not None:
            cos, sin = position_embeddings
            q, k = base.apply_rotary_pos_emb(q, k, cos, sin)
        k = base.repeat_kv(k, self.num_key_value_groups)

        state = self.state0().expand(bsz, -1, -1, -1)
        l0 = None
        if past_key_values is not None and len(past_key_values) > self.layer_idx:
            cached = past_key_values[self.layer_idx].get("recurrent_state")
            if cached is not None:
                state, _, l0 = cached

        # K and V are deliberately tied as requested.
        out, final = triton_true_chunkwise_rsa(
            q, k, k, state, state, l0,
            chunk_size=self.chunk_size,
            routing_beta=self.routing_beta,
            route_grad_scale=self.route_grad_scale,
        )
        if use_cache and past_key_values is not None:
            past_key_values.update(
                recurrent_state=(final.sk, final.sv, final.l),
                cache_position=cache_position,
                layer_idx=self.layer_idx,
                offset=q_len,
            )
        out = self.out_norm(out)
        out = out.transpose(1, 2).reshape(bsz, q_len, -1).contiguous()
        return self.o_proj(out.to(self.o_proj.weight.dtype)), None


class Qwen3TrueRSADecoderLayer(base.GradientCheckpointingLayer):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Qwen3TrueRSAAttention(config, layer_idx)
        self.mlp = base.Qwen3MLP(config)
        self.input_layernorm = base.Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = base.Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    forward = base.Qwen3DecoderLayer.forward


class Qwen3TrueRSAModel(base.Qwen3Model):
    def __init__(self, config):
        base.Qwen3PreTrainedModel.__init__(self, config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [Qwen3TrueRSADecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = base.Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = base.Qwen3RotaryEmbedding(config=config)
        self.gradient_checkpointing = True
        self.has_sliding_layers = "sliding_attention" in config.layer_types
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        # from_pretrained initializes missing keys by their owning leaf module;
        # initialize the leaf explicitly so meta-loading never leaves garbage.
        if isinstance(module, LearnedRSAState):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=getattr(self.config, "initializer_range", 0.02),
            )


class Qwen3TrueRSAForCausalLM(base.Qwen3ForCausalLM):
    def __init__(self, config):
        base.Qwen3PreTrainedModel.__init__(self, config)
        self.model = Qwen3TrueRSAModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, LearnedRSAState):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=getattr(self.config, "initializer_range", 0.02),
            )


__all__ = [
    "Qwen3TrueRSAAttention",
    "Qwen3TrueRSADecoderLayer",
    "Qwen3TrueRSAModel",
    "Qwen3TrueRSAForCausalLM",
]
