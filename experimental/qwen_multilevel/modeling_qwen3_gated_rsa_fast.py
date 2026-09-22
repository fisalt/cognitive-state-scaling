"""Qwen3 with dynamically gated recurrent-state attention and FLA ABC scans."""

import math
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

import modeling_qwen3c_cptz as base
from linear_state_attention_chunk import fast_static_abc_state_attention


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


class RSADecayGate(nn.Module):
    """Gated-DeltaNet-style input-dependent per-head log decay."""

    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.a_proj = nn.Linear(hidden_size, num_heads, bias=False)
        self.A_log = nn.Parameter(torch.empty(num_heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.empty(num_heads, dtype=torch.float32))
        self.A_log._no_weight_decay = True
        self.dt_bias._no_weight_decay = True

    @torch.no_grad()
    def reset_decay_parameters(self):
        if self.A_log.device.type == "meta":
            return
        A = torch.empty_like(self.A_log).uniform_(0.0, 16.0).clamp_min_(1e-4)
        self.A_log.copy_(A.log())
        dt = torch.exp(
            torch.rand_like(self.dt_bias) * (math.log(0.1) - math.log(0.001))
            + math.log(0.001)
        ).clamp_min_(1e-4)
        self.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        dt = F.softplus(self.a_proj(hidden_states).float() + self.dt_bias)
        return -self.A_log.float().exp()[None, None, :] * dt


class Qwen3GatedRSAFastAttention(nn.Module):
    """Qwen projections with tied K/V RSA and input-dependent state decay."""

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
        self.decay_gate = RSADecayGate(config.hidden_size, self.num_heads)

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
        log_decay = self.decay_gate(hidden_states).transpose(1, 2).contiguous()

        state = self.state0().expand(bsz, -1, -1, -1)
        l0 = None
        if past_key_values is not None and len(past_key_values) > self.layer_idx:
            cached = past_key_values[self.layer_idx].get("recurrent_state")
            if cached is not None:
                state, _, l0 = cached

        # K and V are deliberately tied as requested.
        out, final = fast_static_abc_state_attention(
            q, k, k, state, state, l0,
            log_decay=log_decay,
            routing_beta=self.routing_beta,
            output_final_state=use_cache,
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


class Qwen3GatedRSAFastDecoderLayer(base.GradientCheckpointingLayer):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Qwen3GatedRSAFastAttention(config, layer_idx)
        self.mlp = base.Qwen3MLP(config)
        self.input_layernorm = base.Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = base.Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    forward = base.Qwen3DecoderLayer.forward


class Qwen3GatedRSAFastModel(base.Qwen3Model):
    def __init__(self, config):
        base.Qwen3PreTrainedModel.__init__(self, config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [Qwen3GatedRSAFastDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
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
        elif isinstance(module, RSADecayGate):
            module.reset_decay_parameters()


class Qwen3GatedRSAFastForCausalLM(base.Qwen3ForCausalLM):
    def __init__(self, config):
        base.Qwen3PreTrainedModel.__init__(self, config)
        self.model = Qwen3GatedRSAFastModel(config)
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
        elif isinstance(module, RSADecayGate):
            module.reset_decay_parameters()


__all__ = [
    "RSADecayGate",
    "Qwen3GatedRSAFastAttention",
    "Qwen3GatedRSAFastDecoderLayer",
    "Qwen3GatedRSAFastModel",
    "Qwen3GatedRSAFastForCausalLM",
]
