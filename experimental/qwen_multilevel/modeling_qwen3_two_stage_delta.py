"""Qwen3 using two-stage (Gated) DeltaNet attention."""

import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

import modeling_qwen3c_cptz as base
from two_stage_delta_attention import two_stage_delta_attention


def _inv_softplus(x: float) -> float:
    return math.log(math.expm1(x))


class LearnedTwoStageState(nn.Module):
    """Learned FLA-layout states H=[K,V]; external RSA states are H^T."""

    def __init__(self, num_heads: int, head_dim: int, std: float):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.inner = nn.Parameter(torch.empty(num_heads, head_dim, head_dim))
        self.outer = nn.Parameter(torch.empty(num_heads, head_dim, head_dim))
        nn.init.normal_(self.inner, mean=0.0, std=std)
        nn.init.normal_(self.outer, mean=0.0, std=std)

    def forward(self, batch_size: int):
        return (
            self.inner.unsqueeze(0).expand(batch_size, -1, -1, -1),
            self.outer.unsqueeze(0).expand(batch_size, -1, -1, -1),
        )


class StableDeltaControls(nn.Module):
    """Bounded write strengths and strictly contractive dynamic decay."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        beta_init: float,
        beta_max: float,
        decay_init: float,
        dynamic_scale: float,
    ):
        super().__init__()
        if not 0 < beta_init < beta_max <= 1:
            raise ValueError("require 0 < beta_init < beta_max <= 1")
        if not 0 < decay_init < 1:
            raise ValueError("decay_init is the positive rate -log(alpha)")
        self.beta_max = beta_max
        self.dynamic_scale = dynamic_scale
        self.beta_init = beta_init
        self.decay_init = decay_init
        self.beta_inner_proj = nn.Linear(hidden_size, num_heads, bias=True)
        self.beta_outer_proj = nn.Linear(hidden_size, num_heads, bias=True)
        self.decay_inner_proj = nn.Linear(hidden_size, num_heads, bias=False)
        self.decay_outer_proj = nn.Linear(hidden_size, num_heads, bias=False)
        self.A_log = nn.Parameter(torch.zeros(2, num_heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(
            torch.full((2, num_heads), _inv_softplus(decay_init), dtype=torch.float32)
        )
        self.A_log._no_weight_decay = True
        self.dt_bias._no_weight_decay = True

        self.reset_parameters()

    def reset_parameters(self):
        beta_logit = math.log(self.beta_init / (self.beta_max - self.beta_init))
        nn.init.zeros_(self.beta_inner_proj.weight)
        nn.init.zeros_(self.beta_outer_proj.weight)
        nn.init.constant_(self.beta_inner_proj.bias, beta_logit)
        nn.init.constant_(self.beta_outer_proj.bias, beta_logit)
        nn.init.zeros_(self.decay_inner_proj.weight)
        nn.init.zeros_(self.decay_outer_proj.weight)
        with torch.no_grad():
            self.A_log.zero_()
            self.dt_bias.fill_(_inv_softplus(self.decay_init))

    def forward(self, x: torch.Tensor, gated_inner: bool, gated_outer: bool):
        beta_inner = self.beta_inner_proj(x).float().sigmoid() * self.beta_max
        beta_outer = self.beta_outer_proj(x).float().sigmoid() * self.beta_max
        g_inner = g_outer = None
        if gated_inner:
            dt = self.dt_bias[0] + self.dynamic_scale * self.decay_inner_proj(x).float()
            g_inner = -self.A_log[0].exp() * F.softplus(dt)
        if gated_outer:
            dt = self.dt_bias[1] + self.dynamic_scale * self.decay_outer_proj(x).float()
            g_outer = -self.A_log[1].exp() * F.softplus(dt)
        return beta_inner, beta_outer, g_inner, g_outer


class Qwen3TwoStageDeltaAttention(nn.Module):
    """DeltaNet(softmax(DeltaNet(q,k,k)), k, v), with optional decay."""

    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.hidden_size = config.hidden_size
        self.mode = getattr(config, "two_stage_delta_mode", "gated")
        self.bridge = getattr(config, "two_stage_delta_bridge", "softmax")
        self.bridge_temperature = float(getattr(config, "two_stage_delta_bridge_temperature", 1.0))
        if self.mode not in {"delta", "gated", "inner_gated", "outer_gated"}:
            raise ValueError(f"unsupported two_stage_delta_mode={self.mode}")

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

        self.state0 = LearnedTwoStageState(
            self.num_heads,
            self.head_dim,
            std=float(getattr(config, "two_stage_delta_state_std", 0.002)),
        )
        self.delta_controls = StableDeltaControls(
            config.hidden_size,
            self.num_heads,
            beta_init=float(getattr(config, "two_stage_delta_beta_init", 0.1)),
            beta_max=float(getattr(config, "two_stage_delta_beta_max", 1.0)),
            decay_init=float(getattr(config, "two_stage_delta_decay_init", 0.01)),
            dynamic_scale=float(getattr(config, "two_stage_delta_dynamic_scale", 0.1)),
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
        v = self.v_proj(hidden_states).view(kv_shape).transpose(1, 2)
        if position_embeddings is not None:
            cos, sin = position_embeddings
            q, k = base.apply_rotary_pos_emb(q, k, cos, sin)
        k = base.repeat_kv(k, self.num_key_value_groups)
        v = base.repeat_kv(v, self.num_key_value_groups)

        # FLA kernels use [B,T,H,D]. Their state H=[K,V] equals RSA S^T.
        q, k, v = (x.transpose(1, 2).contiguous() for x in (q, k, v))
        beta_inner, beta_outer, g_inner, g_outer = self.delta_controls(
            hidden_states,
            gated_inner=self.mode in {"gated", "inner_gated"},
            gated_outer=self.mode in {"gated", "outer_gated"},
        )
        if attention_mask is not None and attention_mask.ndim == 2:
            valid = attention_mask[:, -q_len:, None].to(beta_inner.dtype)
            beta_inner = beta_inner * valid
            beta_outer = beta_outer * valid

        initial_inner, initial_outer = self.state0(bsz)
        if past_key_values is not None and len(past_key_values) > self.layer_idx:
            cached = past_key_values[self.layer_idx].get("recurrent_state")
            if cached is not None:
                initial_inner, initial_outer = cached

        out, final = two_stage_delta_attention(
            q,
            k,
            v,
            beta_inner.to(q.dtype),
            beta_outer.to(q.dtype),
            g_inner=g_inner,
            g_outer=g_outer,
            initial_inner=initial_inner.to(q.dtype),
            initial_outer=initial_outer.to(q.dtype),
            bridge=self.bridge,
            bridge_temperature=self.bridge_temperature,
            scale=1.0,
            output_final_state=use_cache,
        )
        if use_cache and past_key_values is not None:
            past_key_values.update(
                recurrent_state=(final.inner, final.outer),
                cache_position=cache_position,
                layer_idx=self.layer_idx,
                offset=q_len,
            )
        out = self.out_norm(out)
        out = out.reshape(bsz, q_len, -1).contiguous()
        return self.o_proj(out.to(self.o_proj.weight.dtype)), None


class Qwen3TwoStageDeltaDecoderLayer(base.GradientCheckpointingLayer):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Qwen3TwoStageDeltaAttention(config, layer_idx)
        self.mlp = base.Qwen3MLP(config)
        self.input_layernorm = base.Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = base.Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    forward = base.Qwen3DecoderLayer.forward


class Qwen3TwoStageDeltaModel(base.Qwen3Model):
    def __init__(self, config):
        base.Qwen3PreTrainedModel.__init__(self, config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [Qwen3TwoStageDeltaDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = base.Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = base.Qwen3RotaryEmbedding(config=config)
        self.gradient_checkpointing = True
        self.has_sliding_layers = "sliding_attention" in config.layer_types
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, LearnedTwoStageState):
            std = float(getattr(self.config, "two_stage_delta_state_std", 0.002))
            nn.init.normal_(module.inner, mean=0.0, std=std)
            nn.init.normal_(module.outer, mean=0.0, std=std)
        elif isinstance(module, StableDeltaControls):
            # Restore the stability-specific initialization after HF post_init.
            module.reset_parameters()


class Qwen3TwoStageDeltaForCausalLM(base.Qwen3ForCausalLM):
    def __init__(self, config):
        base.Qwen3PreTrainedModel.__init__(self, config)
        self.model = Qwen3TwoStageDeltaModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, LearnedTwoStageState):
            std = float(getattr(self.config, "two_stage_delta_state_std", 0.002))
            nn.init.normal_(module.inner, mean=0.0, std=std)
            nn.init.normal_(module.outer, mean=0.0, std=std)
        elif isinstance(module, StableDeltaControls):
            module.reset_parameters()


__all__ = [
    "Qwen3TwoStageDeltaAttention",
    "Qwen3TwoStageDeltaDecoderLayer",
    "Qwen3TwoStageDeltaModel",
    "Qwen3TwoStageDeltaForCausalLM",
]
