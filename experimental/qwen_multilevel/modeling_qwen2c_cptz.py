# coding=utf-8
# Copyright 2024 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# -*- coding: utf-8 -*-

from __future__ import annotations
import math
from typing import List, Optional, Tuple, Union

import torch
import torch.utils.checkpoint
from torch import nn
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss, MSELoss

from transformers.activations import ACT2FN
# from transformers.cache_utils import  DynamicCache, SlidingWindowCache, Cache
# from utils import Cache
from transformers.generation import GenerationMixin
from transformers.modeling_attn_mask_utils import AttentionMaskConverter
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
    QuestionAnsweringModelOutput,
    SequenceClassifierOutputWithPast,
    TokenClassifierOutput,
)
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS

from transformers.modeling_utils import PreTrainedModel
from transformers.utils import (
    add_start_docstrings,
    add_start_docstrings_to_model_forward,
    is_flash_attn_2_available,
    is_flash_attn_greater_or_equal_2_10,
    is_torchdynamo_compiling,
    logging,
    replace_return_docstrings,
)
from transformers.models.qwen2.configuration_qwen2 import Qwen2Config


if is_flash_attn_2_available():
    from transformers.modeling_flash_attention_utils import _flash_attention_forward


logger = logging.get_logger(__name__)


_CHECKPOINT_FOR_DOC = "Qwen/Qwen2-7B-beta"
_CONFIG_FOR_DOC = "Qwen2Config"


from typing import Any, Dict, List, Optional, Tuple

import torch
import transformers


class Cache(transformers.cache_utils.Cache):
    """
    A cache used for storing hidden states produced by flash linear attention models.

    It stores the states of each layer as the tensor of shape `[batch_size, key_dim, value_dim]`.
    """

    def __init__(
        self,
        seen_tokens: int = 0
    ) -> Cache:

        self.states: List[Dict[str, Any]] = []

        self._seen_tokens = seen_tokens  # Used in `generate` to keep tally of how many tokens the cache has seen

    def __getitem__(self, layer_idx: int) -> Dict[str, Any]:
        if layer_idx < len(self):
            return self.states[layer_idx]
        else:
            raise KeyError(f"Cache only has {len(self)} layers, attempted to access layer with index {layer_idx}")

    def __iter__(self):
        for state in self.states:
            yield state

    def __len__(self):
        return len(self.states)

    def update(
        self,
        recurrent_state: torch.Tensor = None,
        cache_position = None,
        attn_state: Tuple[torch.Tensor, torch.Tensor] = None,
        conv_state: Tuple[torch.Tensor] = None,
        ffn_state: torch.Tensor = None,
        layer_idx: int = 0,
        offset: Optional[int] = 1,
        cache_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Updates the cache with the new `recurrent_state`/`attn_state`/`conv_state` for the layer `layer_idx`.

        Args:
            recurrent_state (`torch.Tensor`, `optional`):
                The new recurrent state to cache.
            attn_state (`Tuple[torch.Tensor, torch.Tensor]`, `optional`):
                The new attention key/value states to cache.
            conv_state (`Tuple[torch.Tensor]`, `optional`):
                The new convolution state to cache.
            layer_idx (`int`, defaults to 0):
                The index of the layer to cache the states for.
            offset (`int`, `optional`, defaults to 1):
                The number of new tokens being processed.
            cache_kwargs (`Dict[str, Any]`, `optional`):
                Additional arguments for the cache subclass.

        Return:
            Dictionary of the updated state.
        """

        # Update the number of seen tokens
        if layer_idx == 0:
            self._seen_tokens += offset

        if attn_state is not None:
            input_size = attn_state[0].shape[-2]
            window_size = cache_kwargs.get('window_size', None)
            if not isinstance(attn_state, Tuple) or len(attn_state) != 2:
                raise ValueError("`attn_state` must be a tuple of two tensors for key/value states")
        if len(self.states) <= layer_idx:
            if attn_state is not None:
                if window_size is not None and input_size > window_size:
                    attn_state = (attn_state[0][..., -window_size:, :].contiguous(),
                                  attn_state[1][..., -window_size:, :].contiguous())
            state = dict(
                recurrent_state=recurrent_state,
                cache_position=cache_position,
                attn_state=attn_state,
                conv_state=conv_state,
                ffn_state=ffn_state
            )
            self.states.append(state)
        else:
            state = self.states[layer_idx]
            if recurrent_state is not None:
                state['recurrent_state'] = recurrent_state
            if attn_state is not None:
                key_state, value_state = state['attn_state']
                if window_size is not None and key_state.shape[-2] == window_size:
                    # DO NOT allocate new memory if the cache is full
                    # roll the key/value states to the left by `input_size`
                    key_state = key_state.roll(-input_size, -2)
                    value_state = value_state.roll(-input_size, -2)
                    # replace the last `input_size` tokens with the new key/value states
                    key_state[..., -input_size:, :] = attn_state[0]
                    value_state[..., -input_size:, :] = attn_state[1]
                    attn_state = (key_state, value_state)
                else:
                    attn_state = (torch.cat([key_state, attn_state[0]], -2),
                                  torch.cat([value_state, attn_state[1]], -2),)
                state['attn_state'] = attn_state
            if conv_state is not None:
                state['conv_state'] = conv_state
            if ffn_state is not None:
                state['ffn_state'] = ffn_state
            if cache_position is not None:
                state['cache_position'] = cache_position

        return state

    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        """Returns the sequence length of the cached states. A layer index can be optionally passed."""
        if len(self.states) <= layer_idx:
            return 0
        return self._seen_tokens

    def get_max_length(self) -> Optional[int]:
        """Returns the maximum sequence length of the cached states. Cache does not have a maximum length."""
        return None

    def to_legacy_cache(self) -> Tuple:
        return tuple(self.states)

    @classmethod
    def from_legacy_cache(
        cls,
        past_key_values: Optional[Tuple] = None,
        seen_tokens: int = 0
    ) -> Cache:
        """Converts a cache in the legacy cache format into an equivalent `Cache`."""

        cache = cls(seen_tokens)
        if past_key_values is not None:
            for layer_idx in range(len(past_key_values)):
                cache.states.append(past_key_values[layer_idx])
        return cache

# Copied from transformers.models.llama.modeling_llama._prepare_4d_causal_attention_mask_with_cache_position
def _prepare_4d_causal_attention_mask_with_cache_position(
    attention_mask: torch.Tensor,
    sequence_length: int,
    target_length: int,
    dtype: torch.dtype,
    device: torch.device,
    min_dtype: float,
    cache_position: torch.Tensor,
    batch_size: int,
):
    """
    Creates a causal 4D mask of shape `(batch_size, 1, query_length, key_value_length)` from a 2D mask of shape
    `(batch_size, key_value_length)`, or if the input `attention_mask` is already 4D, do nothing.

    Args:
        attention_mask (`torch.Tensor`):
            A 2D attention mask of shape `(batch_size, key_value_length)` or a 4D attention mask of shape `(batch_size, 1, query_length, key_value_length)`.
        sequence_length (`int`):
            The sequence length being processed.
        target_length (`int`):
            The target length: when generating with static cache, the mask should be as long as the static cache, to account for the 0 padding, the part of the cache that is not filled yet.
        dtype (`torch.dtype`):
            The dtype to use for the 4D attention mask.
        device (`torch.device`):
            The device to plcae the 4D attention mask on.
        min_dtype (`float`):
            The minimum value representable with the dtype `dtype`.
        cache_position (`torch.Tensor`):
            Indices depicting the position of the input sequence tokens in the sequence.
        batch_size (`torch.Tensor`):
            Batch size.
    """
    if attention_mask is not None and attention_mask.dim() == 4:
        # In this case we assume that the mask comes already in inverted form and requires no inversion or slicing.
        causal_mask = attention_mask
    else:
        causal_mask = torch.full((sequence_length, target_length), fill_value=min_dtype, dtype=dtype, device=device)
        if sequence_length != 1:
            causal_mask = torch.triu(causal_mask, diagonal=1)
        causal_mask *= torch.arange(target_length, device=device) > cache_position.reshape(-1, 1)
        causal_mask = causal_mask[None, None, :, :].expand(batch_size, 1, -1, -1)
        if attention_mask is not None:
            causal_mask = causal_mask.clone()  # copy to contiguous memory for in-place edit
            mask_length = attention_mask.shape[-1]
            padding_mask = causal_mask[:, :, :, :mask_length] + attention_mask[:, None, None, :]
            padding_mask = padding_mask == 0
            causal_mask[:, :, :, :mask_length] = causal_mask[:, :, :, :mask_length].masked_fill(
                padding_mask, min_dtype
            )

    return causal_mask


# Copied from transformers.models.llama.modeling_llama.LlamaRMSNorm with Llama->Qwen2
class Qwen2RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        """
        Qwen2RMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


# Copied from transformers.models.llama.modeling_llama.LlamaRotaryEmbedding with Llama->Qwen2
class Qwen2RotaryEmbedding(nn.Module):
    def __init__(
        self,
        dim=None,
        max_position_embeddings=2048,
        base=10000,
        device=None,
        scaling_factor=1.0,
        rope_type="default",
        config: Optional[Qwen2Config] = None,
    ):
        super().__init__()
        # TODO (joao): remove the `if` below, only used for BC
        self.rope_kwargs = {}
        if config is None:
            logger.warning_once(
                "`Qwen2RotaryEmbedding` can now be fully parameterized by passing the model config through the "
                "`config` argument. All other arguments will be removed in v4.46"
            )
            self.rope_kwargs = {
                "rope_type": rope_type,
                "factor": scaling_factor,
                "dim": dim,
                "base": base,
                "max_position_embeddings": max_position_embeddings,
            }
            self.rope_type = rope_type
            self.max_seq_len_cached = max_position_embeddings
            self.original_max_seq_len = max_position_embeddings
        else:
            # BC: "rope_type" was originally "type"
            # if config.rope_scaling is not None:
            #     self.rope_type = config.rope_scaling.get("rope_type", config.rope_scaling.get("type"))
            # else:
            #     self.rope_type = "default"
            self.rope_type = "default"
            self.max_seq_len_cached = config.max_position_embeddings
            self.original_max_seq_len = config.max_position_embeddings

        self.config = config
        self.rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]

        inv_freq, self.attention_scaling = self.rope_init_fn(self.config, device, **self.rope_kwargs)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.original_inv_freq = self.inv_freq

    def _dynamic_frequency_update(self, position_ids, device):
        """
        dynamic RoPE layers should recompute `inv_freq` in the following situations:
        1 - growing beyond the cached sequence length (allow scaling)
        2 - the current sequence length is in the original scale (avoid losing precision with small sequences)
        """
        seq_len = torch.max(position_ids) + 1
        if seq_len > self.max_seq_len_cached:  # growth
            inv_freq, self.attention_scaling = self.rope_init_fn(
                self.config, device, seq_len=seq_len, **self.rope_kwargs
            )
            self.register_buffer("inv_freq", inv_freq, persistent=False)  # TODO joao: may break with compilation
            self.max_seq_len_cached = seq_len

        if seq_len < self.original_max_seq_len and self.max_seq_len_cached > self.original_max_seq_len:  # reset
            self.register_buffer("inv_freq", self.original_inv_freq, persistent=False)
            self.max_seq_len_cached = self.original_max_seq_len

    @torch.no_grad()
    def forward(self, x, position_ids):
        if "dynamic" in self.rope_type:
            self._dynamic_frequency_update(position_ids, device=x.device)

        # Core RoPE block
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        position_ids_expanded = position_ids[:, None, :].float()
        # Force float32 (see https://github.com/huggingface/transformers/pull/29285)
        device_type = x.device.type
        device_type = device_type if isinstance(device_type, str) and device_type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()
            sin = emb.sin()

        # Advanced RoPE types (e.g. yarn) apply a post-processing scaling factor, equivalent to scaling attention
        cos = cos * self.attention_scaling
        sin = sin * self.attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


# Copied from transformers.models.llama.modeling_llama.rotate_half
def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


# Copied from transformers.models.llama.modeling_llama.apply_rotary_pos_emb
def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors.

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        position_ids (`torch.Tensor`, *optional*):
            Deprecated and unused.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


# Copied from transformers.models.mistral.modeling_mistral.MistralMLP with Mistral->Qwen2
class Qwen2MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_state):
        return self.down_proj(self.act_fn(self.gate_proj(hidden_state)) * self.up_proj(hidden_state))


# Copied from transformers.models.llama.modeling_llama.repeat_kv
def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


class Qwen2Attention(nn.Module):
    """
    Multi-headed attention from 'Attention Is All You Need' paper. Modified to use sliding window attention: Longformer
    and "Generating Long Sequences with Sparse Transformers".
    """

    def __init__(self, config: Qwen2Config, layer_idx: Optional[int] = None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        if layer_idx is None:
            logger.warning_once(
                f"Instantiating {self.__class__.__name__} without passing `layer_idx` is not recommended and will "
                "to errors during the forward call, if caching is used. Please make sure to provide a `layer_idx` "
                "when creating this class."
            )

        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        self.rope_theta = config.rope_theta
        self.is_causal = True
        self.attention_dropout = config.attention_dropout

        if (self.head_dim * self.num_heads) != self.hidden_size:
            raise ValueError(
                f"hidden_size must be divisible by num_heads (got `hidden_size`: {self.hidden_size}"
                f" and `num_heads`: {self.num_heads})."
            )
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

        self.rotary_emb = Qwen2RotaryEmbedding(config=self.config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # will become mandatory in v4.46
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        if position_embeddings is None:
            logger.warning_once(
                "The attention layers in this model are transitioning from computing the RoPE embeddings internally "
                "through `position_ids` (2D tensor with the indexes of the tokens), to using externally computed "
                "`position_embeddings` (Tuple of tensors, containing cos and sin). In v4.46 `position_ids` will be "
                "removed and `position_embeddings` will be mandatory."
            )
            cos, sin = self.rotary_emb(value_states, position_ids)
        else:
            cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}  # Specific to RoPE models
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        # repeat k/v heads if n_kv_heads < n_heads
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)
        if attention_mask is not None:  # no matter the length, we just slice it
            causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
            attn_weights = attn_weights + causal_mask

        # upcast attention to fp32
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = nn.functional.dropout(attn_weights, p=self.attention_dropout, training=self.training)
        attn_output = torch.matmul(attn_weights, value_states)

        if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
            raise ValueError(
                f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is"
                f" {attn_output.size()}"
            )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)

        attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value

# from mss_transformer_LM import MulticodebookR_out_ac6H_PL4_PLAfromMVA    
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
def apply_rotary_pos_embpla(q, k, cos, sin, position_ids):
    # The first two dimensions of cos and sin are always 1, so we can `squeeze` them.
    cos = cos.squeeze(1).squeeze(0)  # [seq_len, dim]
    sin = sin.squeeze(1).squeeze(0)  # [seq_len, dim]
    # print(position_ids.shape,cos.shape)
    cos = cos.unsqueeze(0).unsqueeze(0)  # [bs, 1, seq_len, dim]
    sin = sin.unsqueeze(0).unsqueeze(0)  # [bs, 1, seq_len, dim]
    # print(q.shape,cos.shape)
    cos = cos.to(k.dtype)
    sin = sin.to(k.dtype)
    # k_embed = (k * cos)
    q_embed = (q * cos[...,:k.shape[-2],:]) + (rotate_half(q) * sin[...,:k.shape[-2],:])
    k_embed = (k * cos[...,:k.shape[-2],:]) + (rotate_half(k) * sin[...,:k.shape[-2],:])
    return q_embed, k_embed
from fla.ops.gsa.chunk_gla_transpose_old import chunk_gla_transpose,chunk_gla_v,chunk_gsa
# from fla.ops.gsa.chunk_gla_transpose_new import chunk_gla_transpose,chunk_gla_v,chunk_gsa
import torch.nn.functional as F

class MulticodebookR_RLA_noflashcluster_relationXindependent_Z_nometala3_hasresidual_useq_kvz_gla_hasrelation(nn.Module):
    def __init__(self, input_dim, output_dim, center_len=[64,64,64], center_dim=[128,128,128], nheads=8, recurr=8, toplist=[2,2,64], mergep=16, num_groups=4, chunksize=512):
        super().__init__()
        # self.seq_len = seq_len
        self.dim = input_dim
        # self.head_dim = input_dim//nheads
        self.head_dim = input_dim
        self.chunksize=chunksize
        
        self.scale=self.head_dim**0.5
        
        # self.kanc=Mlp1(output_dim, output_dim, hidden_dim)
        self.center=nn.ModuleList()
        self.center=nn.ParameterList()
        self.center1=nn.ParameterList()
        self.threshold_w=nn.ParameterList()
        self.codeup_proj=nn.ModuleList()
        self.qcodeup_proj=nn.ModuleList()
        self.kcodeup_proj=nn.ModuleList()
        self.ccup_proj=nn.ModuleList()
        self.qokrup_proj=nn.ModuleList()
        self.qksup_proj=nn.ModuleList()
        self.qkrsup_proj=nn.ModuleList()
        self.kvupdim=nn.ModuleList()
        self.kvdowndim=nn.ModuleList()
        self.vupdim=nn.ModuleList()
        self.vdowndim=nn.ModuleList()
        self.posdelta=nn.ModuleList()
        self.posdeltaqkv=nn.ModuleList()
        self.realted_book_proj=nn.ModuleList()
        self.memmap=[]
        self.K_Mem=[]
        self.V_Mem=[]
        self.Slsek=[]
        self.Slsev=[]
        requires_grad=True
        self.decay_scale=16

        for i in range(len(center_len)):
            self.qkrsup_proj.append(nn.ModuleList())
            self.center.append(nn.Parameter(torch.rand(1,nheads,center_len[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad))
            self.threshold_w.append(nn.Parameter(torch.rand(1,nheads*num_groups,1, center_len[i]).to(torch.bfloat16),requires_grad=requires_grad))
            # self.center1.append(nn.Parameter(torch.rand(1,nheads,center_dim[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad))
            # self.center.append(nn.Parameter(torch.rand(1,nheads,center_len[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad))
            # self.qcodeup_proj.append(nn.Linear(center_dim[i], center_len[i], bias=True))
            self.kvupdim.append(nn.Linear(center_dim[i], 2*center_dim[i], bias=True))
            self.kvdowndim.append(nn.Linear(2*center_dim[i], center_dim[i], bias=True))
            self.vupdim.append(nn.Linear(center_dim[i], 2*center_dim[i], bias=True))
            self.vdowndim.append(nn.Linear(2*center_dim[i], center_dim[i], bias=True))
            self.qksup_proj.append(nn.Linear(center_len[i], center_len[i], bias=True))
            # if i<len(center_len)-1:
            for j in range(len(center_len)):
                self.qkrsup_proj[i].append(nn.Linear(center_len[i], center_len[j], bias=True))
            # self.center.append(Codebook_MultiH_KV(center_len[i],center_dim[i],center_dim[i],nheads))
            # nn.Parameter(torch.rand(1,nheads,center_len[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad)

        
        self.coords=[]
        self.memsize=center_len
        self.center_len=center_len
        self.center_dim=center_dim
        

        self.initt=0
        self.recurr=recurr
        self.topk=toplist
        self.mergep=mergep
        self.NormL=nn.LayerNorm(center_dim[0])
        # self.multi_proj=nn.Linear(sum(center_dim),center_dim[0])
        print("MulticodebookR_RLA")
        

    
        
    def forward(self, q, k_pos, v, k, seg_len=16,
                use_cache = False,
                past_key_value_s = None,
                # past_key_values: Optional[Cache] = None,
                ):


        use_cache = False
        b,h,n,d=k.shape


        ki=k
        # k = k_pos
        vi=v
        qi=q
        out=[]
        outk=[]
        outv=[]
        topq=None
        
        # q = F.normalize(q,dim=-1)
        # k = F.normalize(k,dim=-1)
        # v = F.normalize(v,dim=-1)
        
        klistr=[]
        vlistr=[]
        delatr=[]
        cclistr=[]
        rlistr=[]
        for i in range(0,len(self.center_len)):
            klistr.append(None)
            vlistr.append(None)
            delatr.append(None)
            cclistr.append(None)
            rlistr.append(None)
            
        flist=[]
        slist=[]
        chdy=0
        b,h,n,d=ki.shape
        if past_key_value_s is not None:
            klistr,vlistr,delatr,cclistr,rlistr=past_key_value_s[0],past_key_value_s[1],past_key_value_s[2],past_key_value_s[3],past_key_value_s[4]
              


        
        mk = repeat(self.center[0], '1 h n d -> b h n d', b=b, h=h)
        ck=F.logsigmoid(mk@(k).transpose(-1,-2)).transpose(-1,-2)/(self.decay_scale)
        ckw=((1-ck.float().exp())).to(vi.dtype)
        ok, ks = chunk_gla_transpose(q, k, ckw, ck, initial_state=klistr[0], output_final_state=use_cache)
        qok=F.sigmoid(ok)
        qok=self.qksup_proj[0](qok)
        qok = F.relu(qok-self.threshold_w[0])+self.threshold_w[0]/self.center_len[0]
        qok=self.qkrsup_proj[0][0]((qok))
        o, vs = chunk_gla_v(
            qok,
            ckw.to(vi.dtype),
            v,
            ck,
            initial_state=vlistr[0],
            output_final_state=use_cache,
            scale=1
        )
        ckw = repeat(ckw[:,:,None], 'b h 1 n d -> b (h g) n d', g = q.shape[1]//h) 
        ck = repeat(ck[:,:,None], 'b h 1 n d -> b (h g) n d', g = q.shape[1]//h) 
        k = repeat(k[:,:,None], 'b h 1 n d -> b (h g) n d', g = q.shape[1]//h) 
        v = repeat(v[:,:,None], 'b h 1 n d -> b (h g) n d', g = q.shape[1]//h) 
        k1 = k-o
        v1 = v-o
        k1 =self.kvdowndim[0](F.gelu(self.kvupdim[0]((k1))))
        v1 =self.vdowndim[0](F.gelu(self.vupdim[0]((v1))))
        
        
        # mk1 = repeat(self.center[1], '1 h n d -> b h n d', b=b, h=h)
        mk1 = repeat(self.center[1][:,:,None], '1 h 1 n d -> b (h g) n d',  b=b,g = q.shape[1]//h) 
        ck1=F.logsigmoid(mk1@(k1).transpose(-1,-2)).transpose(-1,-2)/self.decay_scale
        ckw1=((1-ck1.float().exp())).to(vi.dtype)
        ok1, ks1 = chunk_gla_transpose(q, k1, ckw1, ck1, initial_state=klistr[1], output_final_state=use_cache)
        qok1=F.sigmoid(ok1)
        qok1=self.qksup_proj[1](qok1)
        qok1 = F.relu(qok1-self.threshold_w[1])+self.threshold_w[1]/self.center_len[1]
        qokr01,_ = chunk_gla_v(qok, ckw.to(vi.dtype), ckw1, ck, scale=1)
        qok1=F.gelu(self.qkrsup_proj[1][0]((qokr01)))*self.qkrsup_proj[1][1]((qok1))
        o1, vs1 = chunk_gla_v(
            qok1,
            ckw1.to(vi.dtype),
            v1,
            ck1,
            initial_state=vlistr[1],
            output_final_state=use_cache,
            scale=1
        )
        k2 = k1 - o1
        # v2 = repeat(v[:,:,None], 'b h 1 n d -> b (h g) n d', g = q.shape[1]//h) 
        v2 = v1-o1
        k2 =self.kvdowndim[1](F.gelu(self.kvupdim[1]((k2))))
        v2 =self.vdowndim[1](F.gelu(self.vupdim[1]((v2))))
        

        # mk2 = repeat(self.center[2], '1 h n d -> b h n d', b=b, h=h)
        mk2 = repeat(self.center[2][:,:,None], '1 h 1 n d -> b (h g) n d',  b=b,g = q.shape[1]//h) 
        ck2=F.logsigmoid(mk2@(k2).transpose(-1,-2)).transpose(-1,-2)/self.decay_scale
        ckw2=((1-ck2.float().exp())).to(vi.dtype)
        ok2, ks2 = chunk_gla_transpose(q, k2, ckw2, ck2, initial_state=klistr[2], output_final_state=use_cache)
        qok2=F.sigmoid(ok2)
        qok2=self.qksup_proj[2](qok2)
        qok2 = F.relu(qok2-self.threshold_w[2])+self.threshold_w[2]/self.center_len[2]
        qokr12,_ = chunk_gla_v(qok1, ckw1.to(vi.dtype), ckw2, ck1, scale=1)
        # qok2=F.gelu(self.qkrsup_proj[2][0]((qokr12)))*F.gelu(self.qkrsup_proj[2][1]((qokr01)))*self.qkrsup_proj[2][2]((qok2))
        qok2=F.gelu(self.qkrsup_proj[2][0]((qokr12)))*self.qkrsup_proj[2][2]((qok2))
        o2, vs2 = chunk_gla_v(
            qok2,
            ckw2.to(vi.dtype),
            v2,
            ck2,
            initial_state=vlistr[2],
            output_final_state=use_cache,
            scale=1
        )
        k3 = k2 - o2
        # v3 = repeat(v[:,:,None], 'b h 1 n d -> b (h g) n d', g = q.shape[1]//h) 
        v3 = v2 - o2
        k3 =self.kvdowndim[2](F.gelu(self.kvupdim[2]((k3))))
        v3 =self.vdowndim[2](F.gelu(self.vupdim[2]((v3))))
        
        # mk3 = repeat(self.center[3], '1 h n d -> b h n d', b=b, h=h)
        mk3 = repeat(self.center[3][:,:,None], '1 h 1 n d -> b (h g) n d',  b=b,g = q.shape[1]//h) 
        ck3=F.logsigmoid(mk3@(k3).transpose(-1,-2)).transpose(-1,-2)/self.decay_scale
        ckw3=((1-ck3.float().exp())).to(vi.dtype)
        ok3, ks3 = chunk_gla_transpose(q, k3, ckw3, ck3, initial_state=klistr[3], output_final_state=use_cache)
        qok3=F.sigmoid(ok3)
        qok3=self.qksup_proj[3](qok3)
        qok3 = F.relu(qok3-self.threshold_w[3])+self.threshold_w[3]/self.center_len[3]
        qokr23,_ = chunk_gla_v(qok2, ckw2.to(vi.dtype), ckw3, ck2, scale=1)
        # qok3=F.gelu(self.qkrsup_proj[3][0]((qokr12)))*F.gelu(self.qkrsup_proj[3][1]((qokr01)))*F.gelu(self.qkrsup_proj[3][2]((qokr02)))*self.qkrsup_proj[3][3]((qok3))
        qok3=F.gelu(self.qkrsup_proj[3][0]((qokr23)))*self.qkrsup_proj[3][3]((qok3))
        o3, vs3 = chunk_gla_v(
            qok3,
            ckw3.to(vi.dtype),
            v3,
            ck3,
            initial_state=vlistr[3],
            output_final_state=use_cache,
            scale=1
        )

        
        # qok=self.qkrsup_proj[0][0](qok)*(self.qkrsup_proj[0][1](qok1))*(self.qkrsup_proj[0][2](qok2))* (self.qkrsup_proj[0][3](qok3))
        # qok1=(self.qkrsup_proj[1][0](qok))*self.qkrsup_proj[1][1](qok1)*(self.qkrsup_proj[1][2](qok2))* (self.qkrsup_proj[1][3](qok3))
        # qok2=(self.qkrsup_proj[2][0](qok))*(self.qkrsup_proj[2][1](qok1))*self.qkrsup_proj[2][2](qok2)* (self.qkrsup_proj[2][3](qok3))
        # qok3=(self.qkrsup_proj[3][0](qok))*(self.qkrsup_proj[3][1](qok1))*(self.qkrsup_proj[3][2](qok2))*self.qkrsup_proj[3][3](qok3)
        
        # qok=self.qkrsup_proj[0][0]((qok))
        # qok1=F.gelu(self.qkrsup_proj[1][0]((qok)))*self.qkrsup_proj[1][1]((qok1))
        # qok2=F.gelu(self.qkrsup_proj[2][0]((qok)))*F.gelu(self.qkrsup_proj[2][1]((qok1)))*self.qkrsup_proj[2][2]((qok2))
        # qok3=F.gelu(self.qkrsup_proj[3][0]((qok)))*F.gelu(self.qkrsup_proj[3][1]((qok1)))*F.gelu(self.qkrsup_proj[3][2]((qok2)))*self.qkrsup_proj[3][3]((qok3))


        
        qoks=qok
        qoks1=qok1
        qoks2=qok2
        qoks3=qok3


        # qoksum=torch.logsumexp(qoks,dim=-1).detach()
        # qok1sum=torch.logsumexp(qoks1,dim=-1).detach()
        # qok2sum=torch.logsumexp(qoks2,dim=-1).detach()
        # qok3sum=torch.logsumexp(qoks3,dim=-1).detach()
        # flist.append(qoksum[...,None])
        # flist.append(qok1sum[...,None])
        # flist.append(qok2sum[...,None])
        # flist.append(qok3sum[...,None])


        # outweight = torch.cat(flist,dim=-1)
        # outweight = torch.logsumexp(outweight.detach(),dim=-1)[...,None]

        # o = o * (flist[0]-outweight).exp()
        # o1 = o1 * (flist[1]-outweight).exp()
        # o2 = o2 * (flist[2]-outweight).exp()
        # o3 = o3 * (flist[3]-outweight).exp()

        out = o + o1 + o2 + o3
        if use_cache:
            klistr[0]=(ks)
            vlistr[0]=(vs)
            klistr[1]=(ks1)
            vlistr[1]=(vs1)
            klistr[2]=(ks2)
            vlistr[2]=(vs2)
            klistr[3]=(ks3)
            vlistr[3]=(vs3)
            # cclistr[0]=(ccs)
            # cclistr[1]=(cc1s)
            # rlistr[0]=(rrs)
            # rlistr[1]=(rr1s)


        
        
        if use_cache:
            delatr[0]=(deltakv)
            # delatr[1]=(deltakv)
        # qi,ki,vi=self.posdeltaqkv[i](qi,ki,vi,None,mk,None,topq)
        if use_cache:    
            past_key_value_s=(klistr,vlistr,delatr,cclistr,rlistr)
            
 

        # out=o+o1

        return out, past_key_value_s

from fla.ops.gsa.chunk_gla_transpose_old import chunk_gla_transpose,chunk_gla_v,chunk_gsa
class MulticodebookR_RLA_noflashcluster_relationXindependent_Z_nometala3_hasresidual_useq_kvz_gla_norelation_nothresholdz(nn.Module):
    def __init__(self, input_dim, output_dim, center_len=[64,64,64], center_dim=[128,128,128], nheads=8, recurr=8, toplist=[2,2,64], mergep=16, num_groups=4, chunksize=512):
        super().__init__()
        # self.seq_len = seq_len
        self.dim = input_dim
        # self.head_dim = input_dim//nheads
        self.head_dim = input_dim
        self.chunksize=chunksize
        
        self.scale=self.head_dim**0.5
        
        # self.kanc=Mlp1(output_dim, output_dim, hidden_dim)
        self.center=nn.ModuleList()
        self.center=nn.ParameterList()
        self.center1=nn.ParameterList()
        self.threshold_w=nn.ParameterList()
        self.codeup_proj=nn.ModuleList()
        self.qcodeup_proj=nn.ModuleList()
        self.kcodeup_proj=nn.ModuleList()
        self.ccup_proj=nn.ModuleList()
        self.qokrup_proj=nn.ModuleList()
        self.qksup_proj=nn.ModuleList()
        self.qkrsup_proj=nn.ModuleList()
        self.kvupdim=nn.ModuleList()
        self.kvdowndim=nn.ModuleList()
        self.vupdim=nn.ModuleList()
        self.vdowndim=nn.ModuleList()
        self.posdelta=nn.ModuleList()
        self.posdeltaqkv=nn.ModuleList()
        self.realted_book_proj=nn.ModuleList()
        self.memmap=[]
        self.K_Mem=[]
        self.V_Mem=[]
        self.Slsek=[]
        self.Slsev=[]
        self.coords=[]
        self.memsize=center_len
        self.center_len=center_len
        self.center_dim=center_dim
        

        self.initt=0
        self.recurr=recurr
        self.topk=toplist
        self.mergep=mergep
        self.NormL=nn.LayerNorm(center_dim[0])
        requires_grad=True
        self.decay_scale=16

        for i in range(len(center_len)):
            self.center.append(nn.Parameter(torch.rand(1,nheads,center_len[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad))
            self.threshold_w.append(nn.Parameter(torch.rand(1,nheads*num_groups,1, center_len[i]).to(torch.bfloat16),requires_grad=requires_grad))
            # self.center1.append(nn.Parameter(torch.rand(1,nheads,center_dim[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad))
            # self.center.append(nn.Parameter(torch.rand(1,nheads,center_len[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad))
            # self.qcodeup_proj.append(nn.Linear(center_dim[i], center_len[i], bias=True))
            self.kvupdim.append(nn.Linear(center_dim[i], 2*center_dim[i], bias=True))
            self.kvdowndim.append(nn.Linear(2*center_dim[i], center_dim[i], bias=True))
            self.vupdim.append(nn.Linear(center_dim[i], 2*center_dim[i], bias=True))
            self.vdowndim.append(nn.Linear(2*center_dim[i], center_dim[i], bias=True))
            self.qksup_proj.append(nn.Linear(center_len[i], center_len[i], bias=True))
            self.qkrsup_proj.append(nn.ModuleList())
            for j in range(len(center_len)):
                self.qkrsup_proj[i].append(nn.Linear(center_len[i], center_len[j], bias=True))
        
    
        
    def forward(self, q, k_pos, v, k, seg_len=16,
                use_cache = False,
                past_key_value_s = None,
                # past_key_values: Optional[Cache] = None,
                ):


        # use_cache = False
        b,h,n,d=k.shape


        ki=k
        # k = k_pos
        vi=v
        qi=q
        out=[]
        outk=[]
        outv=[]
        topq=None
        
        
        klistr=[]
        vlistr=[]
        delatr=[]
        cclistr=[]
        rlistr=[]
        for i in range(0,len(self.center_len)):
            klistr.append(None)
            vlistr.append(None)
            delatr.append(None)
            cclistr.append(None)
            rlistr.append(None)
            
        flist=[]
        slist=[]
        chdy=0
        b,h,n,d=ki.shape
        if past_key_value_s is not None:
            klistr,vlistr,delatr,cclistr,rlistr=past_key_value_s[0],past_key_value_s[1],past_key_value_s[2],past_key_value_s[3],past_key_value_s[4]
              


        
        # ov, hkt, hvt, ov1, hkt1, hvt1, ov2, hkt2, hvt2, ov3, hkt3, hvt3
        mk = repeat(self.center[0], '1 h n d -> b h n d', b=b, h=h)
        ck=F.logsigmoid(mk@(k).transpose(-1,-2)).transpose(-1,-2)/(self.decay_scale)
        ckw=((1-ck.float().exp())).to(vi.dtype)
        ok, ks = chunk_gla_transpose(q, k, ckw, ck, initial_state=klistr[0], output_final_state=use_cache)
        qok=F.sigmoid(ok)
        qok=self.qksup_proj[0](qok)
        qok = F.gelu(qok)
        qok=self.qkrsup_proj[0][0]((qok))
        o, vs = chunk_gla_v(
            qok,
            ckw.to(vi.dtype),
            v,
            ck,
            initial_state=vlistr[0],
            output_final_state=use_cache,
            scale=1
        )
        ckw = repeat(ckw[:,:,None], 'b h 1 n d -> b (h g) n d', g = q.shape[1]//h) 
        ck = repeat(ck[:,:,None], 'b h 1 n d -> b (h g) n d', g = q.shape[1]//h) 
        k = repeat(k[:,:,None], 'b h 1 n d -> b (h g) n d', g = q.shape[1]//h) 
        v = repeat(v[:,:,None], 'b h 1 n d -> b (h g) n d', g = q.shape[1]//h) 
        k1 = k-o
        v1 = v-o
        k1 =self.kvdowndim[0](F.gelu(self.kvupdim[0]((k1))))
        v1 =self.vdowndim[0](F.gelu(self.vupdim[0]((v1))))
        
        
        # mk1 = repeat(self.center[1], '1 h n d -> b h n d', b=b, h=h)
        mk1 = repeat(self.center[1][:,:,None], '1 h 1 n d -> b (h g) n d',  b=b,g = q.shape[1]//h) 
        ck1=F.logsigmoid(mk1@(k1).transpose(-1,-2)).transpose(-1,-2)/self.decay_scale
        ckw1=((1-ck1.float().exp())).to(vi.dtype)
        ok1, ks1 = chunk_gla_transpose(q, k1, ckw1, ck1, initial_state=klistr[1], output_final_state=use_cache)
        qok1=F.sigmoid(ok1)
        qok1=self.qksup_proj[1](qok1)
        qok1 = F.gelu(qok1)
        qok1=F.gelu(self.qkrsup_proj[1][0]((qok)))*self.qkrsup_proj[1][1]((qok1))
        o1, vs1 = chunk_gla_v(
            qok1,
            ckw1.to(vi.dtype),
            v1,
            ck1,
            initial_state=vlistr[1],
            output_final_state=use_cache,
            scale=1
        )
        k2 = k1 - o1
        # v2 = repeat(v[:,:,None], 'b h 1 n d -> b (h g) n d', g = q.shape[1]//h) 
        v2 = v1 - o1
        k2 =self.kvdowndim[1](F.gelu(self.kvupdim[1]((k2))))
        v2 =self.vdowndim[1](F.gelu(self.vupdim[1]((v2))))
        

        # mk2 = repeat(self.center[2], '1 h n d -> b h n d', b=b, h=h)
        mk2 = repeat(self.center[2][:,:,None], '1 h 1 n d -> b (h g) n d',  b=b,g = q.shape[1]//h) 
        ck2=F.logsigmoid(mk2@(k2).transpose(-1,-2)).transpose(-1,-2)/self.decay_scale
        ckw2=((1-ck2.float().exp())).to(vi.dtype)
        ok2, ks2 = chunk_gla_transpose(q, k2, ckw2, ck2, initial_state=klistr[2], output_final_state=use_cache)
        qok2=F.sigmoid(ok2)
        qok2=self.qksup_proj[2](qok2)
        # qok2 = F.relu(qok2-self.threshold_w[2])+self.threshold_w[2]/self.center_len[2]
        qok2 = F.gelu(qok2)
        qok2=F.gelu(self.qkrsup_proj[2][0]((qok)))*F.gelu(self.qkrsup_proj[2][1]((qok1)))*self.qkrsup_proj[2][2]((qok2))
        o2, vs2 = chunk_gla_v(
            qok2,
            ckw2.to(vi.dtype),
            v2,
            ck2,
            initial_state=vlistr[2],
            output_final_state=use_cache,
            scale=1
        )
        k3 = k2 - o2
        # v3 = repeat(v[:,:,None], 'b h 1 n d -> b (h g) n d', g = q.shape[1]//h) 
        v3 = v2 - o2
        k3 =self.kvdowndim[2](F.gelu(self.kvupdim[2]((k3))))
        v3 =self.vdowndim[2](F.gelu(self.vupdim[2]((v3))))
        
        # mk3 = repeat(self.center[3], '1 h n d -> b h n d', b=b, h=h)
        mk3 = repeat(self.center[3][:,:,None], '1 h 1 n d -> b (h g) n d',  b=b,g = q.shape[1]//h) 
        ck3=F.logsigmoid(mk3@(k3).transpose(-1,-2)).transpose(-1,-2)/self.decay_scale
        ckw3=((1-ck3.float().exp())).to(vi.dtype)
        ok3, ks3 = chunk_gla_transpose(q, k3, ckw3, ck3, initial_state=klistr[3], output_final_state=use_cache)
        qok3=F.sigmoid(ok3)
        qok3=self.qksup_proj[3](qok3)
        # qok3 = F.relu(qok3-self.threshold_w[3])+self.threshold_w[3]/self.center_len[3]
        qok3 = F.gelu(qok3)
        qok3=F.gelu(self.qkrsup_proj[3][0]((qok)))*F.gelu(self.qkrsup_proj[3][1]((qok1)))*F.gelu(self.qkrsup_proj[3][2]((qok2)))*self.qkrsup_proj[3][3]((qok3))
        o3, vs3 = chunk_gla_v(
            qok3,
            ckw3.to(vi.dtype),
            v3,
            ck3,
            initial_state=vlistr[3],
            output_final_state=use_cache,
            scale=1
        )

        

        out = o + o1 + o2 + o3
        if use_cache:
            klistr[0]=(ks)
            vlistr[0]=(vs)
            klistr[1]=(ks1)
            vlistr[1]=(vs1)
            klistr[2]=(ks2)
            vlistr[2]=(vs2)
            klistr[3]=(ks3)
            vlistr[3]=(vs3)
            # cclistr[0]=(ccs)
            # cclistr[1]=(cc1s)
            # rlistr[0]=(rrs)
            # rlistr[1]=(rr1s)


        
        
        if use_cache:
            delatr[0]=None
            # delatr[1]=(deltakv)
        # qi,ki,vi=self.posdeltaqkv[i](qi,ki,vi,None,mk,None,topq)
        if use_cache:    
            past_key_value_s=(klistr,vlistr,delatr,cclistr,rlistr)
            
 

        # out=o+o1

        return out, past_key_value_s



from fla.ops.delta_rule import chunk_delta_rule
class MulticodebookR_DeltaRule_haspos(nn.Module):
    def __init__(self, input_dim, output_dim, center_len=[64,64,64], center_dim=[128,128,128], nheads=8, recurr=8, toplist=[2,2,64], mergep=16, num_groups=4, chunksize=512):
        super().__init__()
        # self.seq_len = seq_len
        self.dim = input_dim
        # self.head_dim = input_dim//nheads
        self.head_dim = input_dim
        self.chunksize=chunksize
        
        self.scale=self.head_dim**0.5
        
        # self.kanc=Mlp1(output_dim, output_dim, hidden_dim)
        self.center=nn.ModuleList()
        self.center=nn.ParameterList()
        self.center1=nn.ParameterList()
        self.threshold_w=nn.ParameterList()
        self.codeup_proj=nn.ModuleList()
        self.qcodeup_proj=nn.ModuleList()
        self.kcodeup_proj=nn.ModuleList()
        self.ccup_proj=nn.ModuleList()
        self.qokrup_proj=nn.ModuleList()
        self.qksup_proj=nn.ModuleList()
        self.qkrsup_proj=nn.ModuleList()
        self.kvupdim=nn.ModuleList()
        self.kvdowndim=nn.ModuleList()
        self.vupdim=nn.ModuleList()
        self.vdowndim=nn.ModuleList()
        self.posdelta=nn.ModuleList()
        self.posdeltaqkv=nn.ModuleList()
        self.realted_book_proj=nn.ModuleList()
        self.memmap=[]
        self.K_Mem=[]
        self.V_Mem=[]
        self.Slsek=[]
        self.Slsev=[]
        self.coords=[]
        self.memsize=center_len
        self.center_len=center_len
        self.center_dim=center_dim
        

        self.initt=0
        self.recurr=recurr
        self.topk=toplist
        self.mergep=mergep
        self.NormL=nn.LayerNorm(center_dim[0])
        requires_grad=True
        self.decay_scale=16

        for i in range(len(center_len)):
            self.center.append(nn.Parameter(torch.rand(1,nheads,center_len[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad))
            self.threshold_w.append(nn.Parameter(torch.rand(1,nheads*num_groups,1, center_len[i]).to(torch.bfloat16),requires_grad=requires_grad))
            # self.center1.append(nn.Parameter(torch.rand(1,nheads,center_dim[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad))
            # self.center.append(nn.Parameter(torch.rand(1,nheads,center_len[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad))
            # self.qcodeup_proj.append(nn.Linear(center_dim[i], center_len[i], bias=True))
            self.kvupdim.append(nn.Linear(center_dim[i], 2*center_dim[i], bias=True))
            self.kvdowndim.append(nn.Linear(2*center_dim[i], center_dim[i], bias=True))
            self.vupdim.append(nn.Linear(center_dim[i], 2*center_dim[i], bias=True))
            self.vdowndim.append(nn.Linear(2*center_dim[i], center_dim[i], bias=True))
            self.qksup_proj.append(nn.Linear(center_len[i], center_len[i], bias=True))
            self.qkrsup_proj.append(nn.ModuleList())
            for j in range(len(center_len)):
                self.qkrsup_proj[i].append(nn.Linear(center_len[i], center_len[j], bias=True))
        
    
        
    def forward(self, q, k_pos, v, k, seg_len=16,
                use_cache = False,
                past_key_value_s = None,
                # past_key_values: Optional[Cache] = None,
                ):


        # use_cache = False
        b,h,n,d=k.shape


        ki=k
        # k = k_pos
        vi=v
        qi=q
        out=[]
        outk=[]
        outv=[]
        topq=None
        
        
        klistr=[]
        vlistr=[]
        delatr=[]
        cclistr=[]
        rlistr=[]
        for i in range(0,len(self.center_len)):
            klistr.append(None)
            vlistr.append(None)
            delatr.append(None)
            cclistr.append(None)
            rlistr.append(None)
            
        flist=[]
        slist=[]
        chdy=0
        b,h,n,d=ki.shape
        if past_key_value_s is not None:
            klistr,vlistr,delatr,cclistr,rlistr=past_key_value_s[0],past_key_value_s[1],past_key_value_s[2],past_key_value_s[3],past_key_value_s[4]
              


        k = repeat(k[:,:,None], 'b h 1 n d -> b (h g) n d', g = q.shape[1]//h) 
        v = repeat(v[:,:,None], 'b h 1 n d -> b (h g) n d', g = q.shape[1]//h)
        # ov, hkt, hvt, ov1, hkt1, hvt1, ov2, hkt2, hvt2, ov3, hkt3, hvt3
        mk = repeat(self.center[0], '1 h n d -> b h n d', b=b, h=h)
        # ck=F.logsigmoid(mk@(k).transpose(-1,-2)).transpose(-1,-2)/(self.decay_scale)
        # ckw=((1-ck.float().exp())).to(vi.dtype)
        ck=(mk@(k).transpose(-1,-2)).transpose(-1,-2)/(self.decay_scale)
        ck = repeat(ck[:,:,None], 'b h 1 n d -> b (h g) n d', g = q.shape[1]//h) 
        beta=torch.ones_like(ck[...,0])
        ok, ks = chunk_delta_rule(q, ck, k, beta=beta, initial_state=klistr[0], output_final_state=use_cache, head_first=True)
        qok=F.sigmoid(ok)
        qok=self.qksup_proj[0](qok)
        qok = F.gelu(qok)
        qok=self.qkrsup_proj[0][0]((qok))
        o, vs = chunk_delta_rule(
            qok,
            ck.to(vi.dtype),
            v,
            beta=beta,
            # ck,
            initial_state=vlistr[0],
            output_final_state=use_cache,
            scale=1,
            head_first=True
        )
        # ckw = repeat(ckw[:,:,None], 'b h 1 n d -> b (h g) n d', g = q.shape[1]//h) 
        # ck = repeat(ck[:,:,None], 'b h 1 n d -> b (h g) n d', g = q.shape[1]//h) 
        # k = repeat(k[:,:,None], 'b h 1 n d -> b (h g) n d', g = q.shape[1]//h) 
        # v = repeat(v[:,:,None], 'b h 1 n d -> b (h g) n d', g = q.shape[1]//h) 
        k1 = k-o
        v1 = v-o
        k1 =self.kvdowndim[0](F.gelu(self.kvupdim[0]((k1))))
        v1 =self.vdowndim[0](F.gelu(self.vupdim[0]((v1))))
        
        
        # mk1 = repeat(self.center[1], '1 h n d -> b h n d', b=b, h=h)
        mk1 = repeat(self.center[1][:,:,None], '1 h 1 n d -> b (h g) n d',  b=b,g = q.shape[1]//h) 
        ck1=(mk1@(k1).transpose(-1,-2)).transpose(-1,-2)/self.decay_scale
        # ck1=F.logsigmoid(mk1@(k1).transpose(-1,-2)).transpose(-1,-2)/self.decay_scale
        # ckw1=((1-ck1.float().exp())).to(vi.dtype)
        ok1, ks1 = chunk_delta_rule(q, k1, ck1, beta=beta, initial_state=klistr[1], output_final_state=use_cache, head_first=True)
        qok1=F.sigmoid(ok1)
        qok1=self.qksup_proj[1](qok1)
        qok1 = F.gelu(qok1)
        qok1=F.gelu(self.qkrsup_proj[1][0]((qok)))*self.qkrsup_proj[1][1]((qok1))
        o1, vs1 = chunk_delta_rule(
            qok1,
            ck1.to(vi.dtype),
            v1,
            beta=beta,
            # ck1,
            initial_state=vlistr[1],
            output_final_state=use_cache,
            scale=1,
            head_first=True
        )
        k2 = k1 - o1
        # v2 = repeat(v[:,:,None], 'b h 1 n d -> b (h g) n d', g = q.shape[1]//h) 
        v2 = v1 - o1
        k2 =self.kvdowndim[1](F.gelu(self.kvupdim[1]((k2))))
        v2 =self.vdowndim[1](F.gelu(self.vupdim[1]((v2))))
        

        # mk2 = repeat(self.center[2], '1 h n d -> b h n d', b=b, h=h)
        mk2 = repeat(self.center[2][:,:,None], '1 h 1 n d -> b (h g) n d',  b=b,g = q.shape[1]//h) 
        # ck2=F.logsigmoid(mk2@(k2).transpose(-1,-2)).transpose(-1,-2)/self.decay_scale
        ck2=(mk2@(k2).transpose(-1,-2)).transpose(-1,-2)/self.decay_scale
        ckw2=((1-ck2.float().exp())).to(vi.dtype)
        ok2, ks2 = chunk_delta_rule(q, k2, ck2, beta=beta, initial_state=klistr[2], output_final_state=use_cache, head_first=True)
        qok2=F.sigmoid(ok2)
        qok2=self.qksup_proj[2](qok2)
        # qok2 = F.relu(qok2-self.threshold_w[2])+self.threshold_w[2]/self.center_len[2]
        qok2 = F.gelu(qok2)
        qok2=F.gelu(self.qkrsup_proj[2][0]((qok)))*F.gelu(self.qkrsup_proj[2][1]((qok1)))*self.qkrsup_proj[2][2]((qok2))
        o2, vs2 = chunk_delta_rule(
            qok2,
            ck2.to(vi.dtype),
            v2,
            beta=beta,
            # ck2,
            initial_state=vlistr[2],
            output_final_state=use_cache,
            scale=1,
            head_first=True
        )
        k3 = k2 - o2
        # v3 = repeat(v[:,:,None], 'b h 1 n d -> b (h g) n d', g = q.shape[1]//h) 
        v3 = v2 - o2
        k3 =self.kvdowndim[2](F.gelu(self.kvupdim[2]((k3))))
        v3 =self.vdowndim[2](F.gelu(self.vupdim[2]((v3))))
        
        # mk3 = repeat(self.center[3], '1 h n d -> b h n d', b=b, h=h)
        mk3 = repeat(self.center[3][:,:,None], '1 h 1 n d -> b (h g) n d',  b=b,g = q.shape[1]//h) 
        ck3=(mk3@(k3).transpose(-1,-2)).transpose(-1,-2)/self.decay_scale
        # ck3=F.logsigmoid(mk3@(k3).transpose(-1,-2)).transpose(-1,-2)/self.decay_scale
        # ckw3=((1-ck3.float().exp())).to(vi.dtype)
        ok3, ks3 = chunk_delta_rule(q, k3, ck3, beta=beta, initial_state=klistr[3], output_final_state=use_cache, head_first=True)
        qok3=F.sigmoid(ok3)
        qok3=self.qksup_proj[3](qok3)
        # qok3 = F.relu(qok3-self.threshold_w[3])+self.threshold_w[3]/self.center_len[3]
        qok3 = F.gelu(qok3)
        qok3=F.gelu(self.qkrsup_proj[3][0]((qok)))*F.gelu(self.qkrsup_proj[3][1]((qok1)))*F.gelu(self.qkrsup_proj[3][2]((qok2)))*self.qkrsup_proj[3][3]((qok3))
        o3, vs3 = chunk_delta_rule(
            qok3,
            ck3.to(vi.dtype),
            v3,
            beta=beta,
            # ck3,
            initial_state=vlistr[3],
            output_final_state=use_cache,
            scale=1,
            head_first=True
        )

        

        out = o + o1 + o2 + o3
        if use_cache:
            klistr[0]=(ks)
            vlistr[0]=(vs)
            klistr[1]=(ks1)
            vlistr[1]=(vs1)
            klistr[2]=(ks2)
            vlistr[2]=(vs2)
            klistr[3]=(ks3)
            vlistr[3]=(vs3)
            # cclistr[0]=(ccs)
            # cclistr[1]=(cc1s)
            # rlistr[0]=(rrs)
            # rlistr[1]=(rr1s)


        
        
        if use_cache:
            delatr[0]=None
            # delatr[1]=(deltakv)
        # qi,ki,vi=self.posdeltaqkv[i](qi,ki,vi,None,mk,None,topq)
        if use_cache:    
            past_key_value_s=(klistr,vlistr,delatr,cclistr,rlistr)
            
 

        # out=o+o1

        return out, past_key_value_s



# from fla.ops.gsa.chunk_gla_transpose_old_fused import chunk_rsa_4
class MulticodebookR_RLA_noflashcluster_relationXindependent_Z_nometala3_hasresidual_useq_kvz_rsa_test(nn.Module):
    def __init__(self, input_dim, output_dim, center_len=[64,64,64], center_dim=[128,128,128], nheads=8, recurr=8, toplist=[2,2,64], mergep=16, num_groups=4, chunksize=512):
        super().__init__()
        # self.seq_len = seq_len
        self.dim = input_dim
        # self.head_dim = input_dim//nheads
        self.head_dim = input_dim
        self.chunksize=chunksize
        
        self.scale=self.head_dim**0.5
        
        # self.kanc=Mlp1(output_dim, output_dim, hidden_dim)
        self.center=nn.ModuleList()
        self.center=nn.ParameterList()
        self.center1=nn.ParameterList()
        self.threshold_w=nn.ParameterList()
        self.codeup_proj=nn.ModuleList()
        self.qcodeup_proj=nn.ModuleList()
        self.kcodeup_proj=nn.ModuleList()
        self.ccup_proj=nn.ModuleList()
        self.qokrup_proj=nn.ModuleList()
        self.qksup_proj=nn.ModuleList()
        self.qkrsup_proj=nn.ModuleList()
        self.kvupdim=nn.ModuleList()
        self.kvdowndim=nn.ModuleList()
        self.vupdim=nn.ModuleList()
        self.vdowndim=nn.ModuleList()
        self.posdelta=nn.ModuleList()
        self.posdeltaqkv=nn.ModuleList()
        self.realted_book_proj=nn.ModuleList()
        self.memmap=[]
        self.K_Mem=[]
        self.V_Mem=[]
        self.Slsek=[]
        self.Slsev=[]
        requires_grad=True
        self.decay_scale=16

        for i in range(len(center_len)):
            self.qkrsup_proj.append(nn.ModuleList())
            self.center.append(nn.Parameter(torch.rand(1,nheads,center_len[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad))
            self.threshold_w.append(nn.Parameter(torch.rand(1,nheads*num_groups,1, center_len[i]).to(torch.bfloat16),requires_grad=requires_grad))
            # self.center1.append(nn.Parameter(torch.rand(1,nheads,center_dim[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad))
            # self.center.append(nn.Parameter(torch.rand(1,nheads,center_len[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad))
            # self.qcodeup_proj.append(nn.Linear(center_dim[i], center_len[i], bias=True))
            self.kvupdim.append(nn.Linear(center_dim[i], 2*center_dim[i], bias=True))
            self.kvdowndim.append(nn.Linear(2*center_dim[i], center_dim[i], bias=True))
            self.vupdim.append(nn.Linear(center_dim[i], 2*center_dim[i], bias=True))
            self.vdowndim.append(nn.Linear(2*center_dim[i], center_dim[i], bias=True))
            self.qksup_proj.append(nn.Linear(center_len[i], center_len[i], bias=True))
            # if i<len(center_len)-1:
            for j in range(len(center_len)):
                self.qkrsup_proj[i].append(nn.Linear(center_len[i], center_len[j], bias=True))
            # self.center.append(Codebook_MultiH_KV(center_len[i],center_dim[i],center_dim[i],nheads))
            # nn.Parameter(torch.rand(1,nheads,center_len[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad)

        
        self.coords=[]
        self.memsize=center_len
        self.center_len=center_len
        self.center_dim=center_dim
        

        self.initt=0
        self.recurr=recurr
        self.topk=toplist
        self.mergep=mergep
        self.NormL=nn.LayerNorm(center_dim[0])
        # self.multi_proj=nn.Linear(sum(center_dim),center_dim[0])
        print("MulticodebookR_RLA")
        

    
        
    def forward(self, q, k_pos, v, k, seg_len=16,
                use_cache = False,
                past_key_value_s = None,
                # past_key_values: Optional[Cache] = None,
                ):


        # use_cache = False
        b,h,n,d=k.shape


        ki=k
        # k = k_pos
        vi=v
        qi=q
        out=[]
        outk=[]
        outv=[]
        topq=None
        
        # q = F.normalize(q,dim=-1)
        # k = F.normalize(k,dim=-1)
        # v = F.normalize(v,dim=-1)
        
        klistr=[]
        vlistr=[]
        delatr=[]
        cclistr=[]
        rlistr=[]
        for i in range(0,len(self.center_len)):
            klistr.append(None)
            vlistr.append(None)
            delatr.append(None)
            cclistr.append(None)
            rlistr.append(None)
            
        flist=[]
        slist=[]
        chdy=0
        b,h,n,d=ki.shape
        if past_key_value_s is not None:
            klistr,vlistr,delatr,cclistr,rlistr=past_key_value_s[0],past_key_value_s[1],past_key_value_s[2],past_key_value_s[3],past_key_value_s[4]
              


        
        # ov, hkt, hvt, ov1, hkt1, hvt1, ov2, hkt2, hvt2, ov3, hkt3, hvt3
        mk = repeat(self.center[0], '1 h n d -> b h n d', b=b, h=h)
        ck=F.logsigmoid(mk@(k).transpose(-1,-2)).transpose(-1,-2)/(self.decay_scale)
        ckw=((1-ck.float().exp())).to(vi.dtype)
        o, ks, vs, o1, ks1, vs1, o2, ks2, vs2, o3, ks3, vs3=chunk_rsa_4(q=q,k=k,v=v,
                                                                                    s=ckw,g=ck,
                                                                                    s1=ckw,g1=ck,
                                                                                    s2=ckw,g2=ck,
                                                                                    s3=ckw,g3=ck,
                                                                                    hk0=klistr[0],hv0=vlistr[0],
                                                                                    hk1=klistr[1],hv1=vlistr[1],
                                                                                    hk2=klistr[2],hv2=vlistr[2],
                                                                                    hk3=klistr[3],hv3=vlistr[3],
                                                                                    output_final_state=use_cache
                                                                                    )
        
        

        out = o + o1 + o2 + o3
        if use_cache:
            klistr[0]=(ks)
            vlistr[0]=(vs)
            klistr[1]=(ks1)
            vlistr[1]=(vs1)
            klistr[2]=(ks2)
            vlistr[2]=(vs2)
            klistr[3]=(ks3)
            vlistr[3]=(vs3)
            # cclistr[0]=(ccs)
            # cclistr[1]=(cc1s)
            # rlistr[0]=(rrs)
            # rlistr[1]=(rr1s)


        
        
        if use_cache:
            delatr[0]=None
            # delatr[1]=(deltakv)
        # qi,ki,vi=self.posdeltaqkv[i](qi,ki,vi,None,mk,None,topq)
        if use_cache:    
            past_key_value_s=(klistr,vlistr,delatr,cclistr,rlistr)
            
 

        # out=o+o1

        return out, past_key_value_s



from fla.ops.gsa.chunk_gla_transpose_old import chunk_gsa, chunk_gla_transpose, chunk_gla_v
class MulticodebookR_RLA_noflashcluster_relationXindependent_Z_nometala3_hasresidual_useq_kvz_GSA(nn.Module):
    def __init__(self, input_dim, output_dim, center_len=[64,64,64], center_dim=[128,128,128], nheads=8, recurr=8, toplist=[2,2,64], mergep=16, num_groups=4, chunksize=512):
        super().__init__()
        # self.seq_len = seq_len
        self.dim = input_dim
        # self.head_dim = input_dim//nheads
        self.head_dim = input_dim
        self.chunksize=chunksize
        
        self.scale=self.head_dim**0.5
        
        # self.kanc=Mlp1(output_dim, output_dim, hidden_dim)
        self.center=nn.ModuleList()
        self.center=nn.ParameterList()
        self.center1=nn.ParameterList()
        self.threshold_w=nn.ParameterList()
        self.codeup_proj=nn.ModuleList()
        self.qcodeup_proj=nn.ModuleList()
        self.kcodeup_proj=nn.ModuleList()
        self.ccup_proj=nn.ModuleList()
        self.qokrup_proj=nn.ModuleList()
        self.qksup_proj=nn.ModuleList()
        self.qkrsup_proj=nn.ModuleList()
        self.kvupdim=nn.ModuleList()
        self.kvdowndim=nn.ModuleList()
        self.vupdim=nn.ModuleList()
        self.vdowndim=nn.ModuleList()
        self.posdelta=nn.ModuleList()
        self.posdeltaqkv=nn.ModuleList()
        self.realted_book_proj=nn.ModuleList()
        self.memmap=[]
        self.K_Mem=[]
        self.V_Mem=[]
        self.Slsek=[]
        self.Slsev=[]
        requires_grad=True
        self.decay_scale=16

        self.center.append(nn.Parameter(torch.rand(1,nheads,center_len[0], center_dim[0]).to(torch.bfloat16),requires_grad=requires_grad))
        # for i in range(len(center_len)):
        #     self.qkrsup_proj.append(nn.ModuleList())
        #     self.center.append(nn.Parameter(torch.rand(1,nheads,center_len[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad))
        #     self.threshold_w.append(nn.Parameter(torch.rand(1,nheads*num_groups,1, center_len[i]).to(torch.bfloat16),requires_grad=requires_grad))
        #     # self.center1.append(nn.Parameter(torch.rand(1,nheads,center_dim[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad))
        #     # self.center.append(nn.Parameter(torch.rand(1,nheads,center_len[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad))
        #     # self.qcodeup_proj.append(nn.Linear(center_dim[i], center_len[i], bias=True))
        #     self.kvupdim.append(nn.Linear(center_dim[i], 2*center_dim[i], bias=True))
        #     self.kvdowndim.append(nn.Linear(2*center_dim[i], center_dim[i], bias=True))
        #     self.vupdim.append(nn.Linear(center_dim[i], 2*center_dim[i], bias=True))
        #     self.vdowndim.append(nn.Linear(2*center_dim[i], center_dim[i], bias=True))
        #     self.qksup_proj.append(nn.Linear(center_len[i], center_len[i], bias=True))
        #     # if i<len(center_len)-1:
        #     for j in range(len(center_len)):
        #         self.qkrsup_proj[i].append(nn.Linear(center_len[i], center_len[j], bias=True))
        #     # self.center.append(Codebook_MultiH_KV(center_len[i],center_dim[i],center_dim[i],nheads))
        #     # nn.Parameter(torch.rand(1,nheads,center_len[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad)

        
        self.coords=[]
        self.memsize=center_len
        self.center_len=center_len
        self.center_dim=center_dim
        

        self.initt=0
        self.recurr=recurr
        self.topk=toplist
        self.mergep=mergep
        self.NormL=nn.LayerNorm(center_dim[0])
        # self.multi_proj=nn.Linear(sum(center_dim),center_dim[0])
        print("MulticodebookR_RLA")
        

    
        
    def forward(self, q, k_pos, v, k, seg_len=16,
                use_cache = False,
                past_key_value_s = None,
                # past_key_values: Optional[Cache] = None,
                ):


        # use_cache = False
        b,h,n,d=k.shape


        ki=k
        # k = k_pos
        vi=v
        qi=q
        out=[]
        outk=[]
        outv=[]
        topq=None
        
        # q = F.normalize(q,dim=-1)
        # k = F.normalize(k,dim=-1)
        # v = F.normalize(v,dim=-1)
        
        klistr=[]
        vlistr=[]
        delatr=[]
        cclistr=[]
        rlistr=[]
        for i in range(0,len(self.center_len)):
            klistr.append(None)
            vlistr.append(None)
            delatr.append(None)
            cclistr.append(None)
            rlistr.append(None)
            
        flist=[]
        slist=[]
        chdy=0
        b,h,n,d=ki.shape
        if past_key_value_s is not None:
            klistr,vlistr,delatr,cclistr,rlistr=past_key_value_s[0],past_key_value_s[1],past_key_value_s[2],past_key_value_s[3],past_key_value_s[4]
              


        
        mk = repeat(self.center[0], '1 h n d -> b h n d', b=b, h=h)
        ck=F.logsigmoid(mk@(k).transpose(-1,-2)).transpose(-1,-2)/(self.decay_scale)
        ckw=((1-ck.float().exp())).to(vi.dtype)
        # ok, ks = chunk_gla_transpose(q, k, ckw, ck, initial_state=klistr[0], output_final_state=use_cache)
        # qok=F.softmax(ok,dim=-1)
        # # qok=F.sigmoid(ok)
        # # qok=self.qksup_proj[0](qok)
        # # qok = F.gelu(qok)
        # # qok=self.qkrsup_proj[0][0]((qok))
        # o, vs = chunk_gla_v(
        #     qok,
        #     ckw.to(vi.dtype),
        #     v,
        #     ck,
        #     initial_state=vlistr[0],
        #     output_final_state=use_cache,
        #     scale=1
        # )
        o,ks = chunk_gsa(q, k, v, ckw, ck, initial_state=klistr[0], output_final_state=use_cache)
        vs=None

        # qoksum=torch.logsumexp(qoks,dim=-1).detach()
        # qok1sum=torch.logsumexp(qoks1,dim=-1).detach()
        # qok2sum=torch.logsumexp(qoks2,dim=-1).detach()
        # qok3sum=torch.logsumexp(qoks3,dim=-1).detach()
        # flist.append(qoksum[...,None])
        # flist.append(qok1sum[...,None])
        # flist.append(qok2sum[...,None])
        # flist.append(qok3sum[...,None])


        # outweight = torch.cat(flist,dim=-1)
        # outweight = torch.logsumexp(outweight.detach(),dim=-1)[...,None]

        # o = o * (flist[0]-outweight).exp()
        # o1 = o1 * (flist[1]-outweight).exp()
        # o2 = o2 * (flist[2]-outweight).exp()
        # o3 = o3 * (flist[3]-outweight).exp()

        out = o
        if use_cache:
            klistr[0]=(ks)
            vlistr[0]=(vs)
            # cclistr[0]=(ccs)
            # cclistr[1]=(cc1s)
            # rlistr[0]=(rrs)
            # rlistr[1]=(rr1s)


        
        
        if use_cache:
            delatr[0]=None
            # delatr[1]=(deltakv)
        # qi,ki,vi=self.posdeltaqkv[i](qi,ki,vi,None,mk,None,topq)
        if use_cache:    
            past_key_value_s=(klistr,vlistr,delatr,cclistr,rlistr)
            
 

        # out=o+o1

        return out, past_key_value_s


class MulticodebookR_RLA_noflashcluster_relationXindependent_Z_nometala3_hasresidual_useq_kvz_MoM(nn.Module):
    def __init__(self, input_dim, output_dim, center_len=[64,64,64], center_dim=[128,128,128], nheads=8, recurr=8, toplist=[2,2,64], mergep=16, num_groups=4, chunksize=512):
        super().__init__()
        # self.seq_len = seq_len
        self.dim = input_dim
        # self.head_dim = input_dim//nheads
        self.head_dim = input_dim
        self.chunksize=chunksize
        
        self.scale=self.head_dim**0.5
        
        # self.kanc=Mlp1(output_dim, output_dim, hidden_dim)
        self.center=nn.ModuleList()
        self.center=nn.ParameterList()
        self.center1=nn.ParameterList()
        self.threshold_w=nn.ParameterList()
        self.codeup_proj=nn.ModuleList()
        self.qcodeup_proj=nn.ModuleList()
        self.kcodeup_proj=nn.ModuleList()
        self.ccup_proj=nn.ModuleList()
        self.qokrup_proj=nn.ModuleList()
        self.qksup_proj=nn.ModuleList()
        self.qkrsup_proj=nn.ModuleList()
        self.kvupdim=nn.ModuleList()
        self.kvdowndim=nn.ModuleList()
        self.vupdim=nn.ModuleList()
        self.vdowndim=nn.ModuleList()
        self.posdelta=nn.ModuleList()
        self.posdeltaqkv=nn.ModuleList()
        self.realted_book_proj=nn.ModuleList()
        self.memmap=[]
        self.K_Mem=[]
        self.V_Mem=[]
        self.Slsek=[]
        self.Slsev=[]
        requires_grad=True
        self.decay_scale=16

        self.center.append(nn.Parameter(torch.rand(1,nheads,center_len[0], center_dim[0]).to(torch.bfloat16),requires_grad=requires_grad))
        # for i in range(len(center_len)):
        #     self.qkrsup_proj.append(nn.ModuleList())
        #     self.center.append(nn.Parameter(torch.rand(1,nheads,center_len[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad))
        #     self.threshold_w.append(nn.Parameter(torch.rand(1,nheads*num_groups,1, center_len[i]).to(torch.bfloat16),requires_grad=requires_grad))
        #     # self.center1.append(nn.Parameter(torch.rand(1,nheads,center_dim[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad))
        #     # self.center.append(nn.Parameter(torch.rand(1,nheads,center_len[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad))
        #     # self.qcodeup_proj.append(nn.Linear(center_dim[i], center_len[i], bias=True))
        #     self.kvupdim.append(nn.Linear(center_dim[i], 2*center_dim[i], bias=True))
        #     self.kvdowndim.append(nn.Linear(2*center_dim[i], center_dim[i], bias=True))
        #     self.vupdim.append(nn.Linear(center_dim[i], 2*center_dim[i], bias=True))
        #     self.vdowndim.append(nn.Linear(2*center_dim[i], center_dim[i], bias=True))
        #     self.qksup_proj.append(nn.Linear(center_len[i], center_len[i], bias=True))
        #     # if i<len(center_len)-1:
        #     for j in range(len(center_len)):
        #         self.qkrsup_proj[i].append(nn.Linear(center_len[i], center_len[j], bias=True))
        #     # self.center.append(Codebook_MultiH_KV(center_len[i],center_dim[i],center_dim[i],nheads))
        #     # nn.Parameter(torch.rand(1,nheads,center_len[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad)

        
        self.coords=[]
        self.memsize=center_len
        self.center_len=center_len
        self.center_dim=center_dim
        

        self.initt=0
        self.recurr=recurr
        self.topk=toplist
        self.mergep=mergep
        self.NormL=nn.LayerNorm(center_dim[0])
        # self.multi_proj=nn.Linear(sum(center_dim),center_dim[0])
        print("MulticodebookR_RLA")
        

    
        
    def forward(self, q, k_pos, v, k, seg_len=16,
                use_cache = False,
                past_key_value_s = None,
                # past_key_values: Optional[Cache] = None,
                ):


        # use_cache = False
        b,h,n,d=k.shape


        ki=k
        # k = k_pos
        vi=v
        qi=q
        out=[]
        outk=[]
        outv=[]
        topq=None
        
        # q = F.normalize(q,dim=-1)
        # k = F.normalize(k,dim=-1)
        # v = F.normalize(v,dim=-1)
        
        klistr=[]
        vlistr=[]
        delatr=[]
        cclistr=[]
        rlistr=[]
        for i in range(0,len(self.center_len)):
            klistr.append(None)
            vlistr.append(None)
            delatr.append(None)
            cclistr.append(None)
            rlistr.append(None)
            
        flist=[]
        slist=[]
        chdy=0
        b,h,n,d=ki.shape
        if past_key_value_s is not None:
            klistr,vlistr,delatr,cclistr,rlistr=past_key_value_s[0],past_key_value_s[1],past_key_value_s[2],past_key_value_s[3],past_key_value_s[4]
              


        
        mk = repeat(self.center[0], '1 h n d -> b h n d', b=b, h=h)
        ck=F.logsigmoid(mk@(k).transpose(-1,-2)).transpose(-1,-2)/(self.decay_scale)
        ckw=((1-ck.float().exp())).to(vi.dtype)
        # ok, ks = chunk_gla_transpose(q, k, ckw, ck, initial_state=klistr[0], output_final_state=use_cache)
        # qok=F.softmax(ok,dim=-1)
        # # qok=F.sigmoid(ok)
        # # qok=self.qksup_proj[0](qok)
        # # qok = F.gelu(qok)
        # # qok=self.qkrsup_proj[0][0]((qok))
        # o, vs = chunk_gla_v(
        #     qok,
        #     ckw.to(vi.dtype),
        #     v,
        #     ck,
        #     initial_state=vlistr[0],
        #     output_final_state=use_cache,
        #     scale=1
        # )
        o,ks = chunk_gsa(q, k, v, ckw, ck, initial_state=klistr[0], output_final_state=use_cache)
        vs=None

        # qoksum=torch.logsumexp(qoks,dim=-1).detach()
        # qok1sum=torch.logsumexp(qoks1,dim=-1).detach()
        # qok2sum=torch.logsumexp(qoks2,dim=-1).detach()
        # qok3sum=torch.logsumexp(qoks3,dim=-1).detach()
        # flist.append(qoksum[...,None])
        # flist.append(qok1sum[...,None])
        # flist.append(qok2sum[...,None])
        # flist.append(qok3sum[...,None])


        # outweight = torch.cat(flist,dim=-1)
        # outweight = torch.logsumexp(outweight.detach(),dim=-1)[...,None]

        # o = o * (flist[0]-outweight).exp()
        # o1 = o1 * (flist[1]-outweight).exp()
        # o2 = o2 * (flist[2]-outweight).exp()
        # o3 = o3 * (flist[3]-outweight).exp()

        out = o
        if use_cache:
            klistr[0]=(ks)
            vlistr[0]=(vs)
            # cclistr[0]=(ccs)
            # cclistr[1]=(cc1s)
            # rlistr[0]=(rrs)
            # rlistr[1]=(rr1s)


        
        
        if use_cache:
            delatr[0]=None
            # delatr[1]=(deltakv)
        # qi,ki,vi=self.posdeltaqkv[i](qi,ki,vi,None,mk,None,topq)
        if use_cache:    
            past_key_value_s=(klistr,vlistr,delatr,cclistr,rlistr)
            
 

        # out=o+o1

        return out, past_key_value_s


class MulticodebookR_RLA_noflashcluster_relationXindependent_Z_nometala3_hasresidual_useq_kvz_GLA(nn.Module):
    def __init__(self, input_dim, output_dim, center_len=[64,64,64], center_dim=[128,128,128], nheads=8, recurr=8, toplist=[2,2,64], mergep=16, num_groups=4, chunksize=512):
        super().__init__()
        # self.seq_len = seq_len
        self.dim = input_dim
        # self.head_dim = input_dim//nheads
        self.head_dim = input_dim
        self.chunksize=chunksize
        
        self.scale=self.head_dim**0.5
        
        # self.kanc=Mlp1(output_dim, output_dim, hidden_dim)
        self.center=nn.ModuleList()
        self.center=nn.ParameterList()
        self.centerq=nn.ParameterList()
        self.center1=nn.ParameterList()
        self.threshold_w=nn.ParameterList()
        self.codeup_proj=nn.ModuleList()
        self.qcodeup_proj=nn.ModuleList()
        self.kcodeup_proj=nn.ModuleList()
        self.ccup_proj=nn.ModuleList()
        self.qokrup_proj=nn.ModuleList()
        self.qksup_proj=nn.ModuleList()
        self.qkrsup_proj=nn.ModuleList()
        self.kvupdim=nn.ModuleList()
        self.kvdowndim=nn.ModuleList()
        self.vupdim=nn.ModuleList()
        self.vdowndim=nn.ModuleList()
        self.posdelta=nn.ModuleList()
        self.posdeltaqkv=nn.ModuleList()
        self.realted_book_proj=nn.ModuleList()
        self.memmap=[]
        self.K_Mem=[]
        self.V_Mem=[]
        self.Slsek=[]
        self.Slsev=[]
        requires_grad=True
        self.decay_scale=16

        self.centerq.append(nn.Parameter(torch.rand(1,nheads,center_len[0], center_dim[0]).to(torch.bfloat16),requires_grad=requires_grad))
        self.center.append(nn.Parameter(torch.rand(1,nheads,center_len[0], center_dim[0]).to(torch.bfloat16),requires_grad=requires_grad))
        # for i in range(len(center_len)):
        #     self.qkrsup_proj.append(nn.ModuleList())
        #     self.center.append(nn.Parameter(torch.rand(1,nheads,center_len[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad))
        #     self.threshold_w.append(nn.Parameter(torch.rand(1,nheads*num_groups,1, center_len[i]).to(torch.bfloat16),requires_grad=requires_grad))
        #     # self.center1.append(nn.Parameter(torch.rand(1,nheads,center_dim[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad))
        #     # self.center.append(nn.Parameter(torch.rand(1,nheads,center_len[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad))
        #     # self.qcodeup_proj.append(nn.Linear(center_dim[i], center_len[i], bias=True))
        #     self.kvupdim.append(nn.Linear(center_dim[i], 2*center_dim[i], bias=True))
        #     self.kvdowndim.append(nn.Linear(2*center_dim[i], center_dim[i], bias=True))
        #     self.vupdim.append(nn.Linear(center_dim[i], 2*center_dim[i], bias=True))
        #     self.vdowndim.append(nn.Linear(2*center_dim[i], center_dim[i], bias=True))
        #     self.qksup_proj.append(nn.Linear(center_len[i], center_len[i], bias=True))
        #     # if i<len(center_len)-1:
        #     for j in range(len(center_len)):
        #         self.qkrsup_proj[i].append(nn.Linear(center_len[i], center_len[j], bias=True))
        #     # self.center.append(Codebook_MultiH_KV(center_len[i],center_dim[i],center_dim[i],nheads))
        #     # nn.Parameter(torch.rand(1,nheads,center_len[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad)

        
        self.coords=[]
        self.memsize=center_len
        self.center_len=center_len
        self.center_dim=center_dim
        

        self.initt=0
        self.recurr=recurr
        self.topk=toplist
        self.mergep=mergep
        self.NormL=nn.LayerNorm(center_dim[0])
        # self.multi_proj=nn.Linear(sum(center_dim),center_dim[0])
        print("MulticodebookR_RLA")
        

    
        
    def forward(self, q, k_pos, v, k, seg_len=16,
                use_cache = False,
                past_key_value_s = None,
                # past_key_values: Optional[Cache] = None,
                ):


        # use_cache = False
        b,h,n,d=k.shape


        ki=k
        # k = k_pos
        vi=v
        qi=q
        out=[]
        outk=[]
        outv=[]
        topq=None
        
        # q = F.normalize(q,dim=-1)
        # k = F.normalize(k,dim=-1)
        # v = F.normalize(v,dim=-1)
        
        klistr=[]
        vlistr=[]
        delatr=[]
        cclistr=[]
        rlistr=[]
        for i in range(0,len(self.center_len)):
            klistr.append(None)
            vlistr.append(None)
            delatr.append(None)
            cclistr.append(None)
            rlistr.append(None)
            
        flist=[]
        slist=[]
        chdy=0
        b,h,n,d=ki.shape
        if past_key_value_s is not None:
            klistr,vlistr,delatr,cclistr,rlistr=past_key_value_s[0],past_key_value_s[1],past_key_value_s[2],past_key_value_s[3],past_key_value_s[4]
              


        
        mk = repeat(self.center[0], '1 h n d -> b h n d', b=b, h=h)
        mq = repeat(self.center[0], '1 h n d -> b h n d', b=b, h=h)
        cq=(mq@(q).transpose(-1,-2)).transpose(-1,-2)/(self.decay_scale)
        ck=F.logsigmoid(mk@(k).transpose(-1,-2)).transpose(-1,-2)/(self.decay_scale)
        ckw=((1-ck.float().exp())).to(vi.dtype)
        # ok, ks = chunk_gla_transpose(q, k, ckw, ck, initial_state=klistr[0], output_final_state=use_cache)
        # qok=F.softmax(ok,dim=-1)
        # qok=F.sigmoid(ok)
        # qok=self.qksup_proj[0](qok)
        # qok = F.gelu(qok)
        # qok=self.qkrsup_proj[0][0]((qok))
        o, vs = chunk_gla_v(
            cq,
            ckw.to(vi.dtype),
            v,
            ck,
            initial_state=vlistr[0],
            output_final_state=use_cache,
            scale=1
        )


        # qoksum=torch.logsumexp(qoks,dim=-1).detach()
        # qok1sum=torch.logsumexp(qoks1,dim=-1).detach()
        # qok2sum=torch.logsumexp(qoks2,dim=-1).detach()
        # qok3sum=torch.logsumexp(qoks3,dim=-1).detach()
        # flist.append(qoksum[...,None])
        # flist.append(qok1sum[...,None])
        # flist.append(qok2sum[...,None])
        # flist.append(qok3sum[...,None])


        # outweight = torch.cat(flist,dim=-1)
        # outweight = torch.logsumexp(outweight.detach(),dim=-1)[...,None]

        # o = o * (flist[0]-outweight).exp()
        # o1 = o1 * (flist[1]-outweight).exp()
        # o2 = o2 * (flist[2]-outweight).exp()
        # o3 = o3 * (flist[3]-outweight).exp()

        out = o
        if use_cache:
            # klistr[0]=(ks)
            vlistr[0]=(vs)
            # cclistr[0]=(ccs)
            # cclistr[1]=(cc1s)
            # rlistr[0]=(rrs)
            # rlistr[1]=(rr1s)


        
        
        if use_cache:
            delatr[0]=None
            # delatr[1]=(deltakv)
        # qi,ki,vi=self.posdeltaqkv[i](qi,ki,vi,None,mk,None,topq)
        if use_cache:    
            past_key_value_s=(klistr,vlistr,delatr,cclistr,rlistr)
            
 

        # out=o+o1

        return out, past_key_value_s

from fla.ops.gated_delta_rule import chunk_gated_delta_rule
class MulticodebookR_RLA_noflashcluster_relationXindependent_Z_nometala3_hasresidual_useq_kvz_GDN(nn.Module):
    def __init__(self, input_dim, output_dim, center_len=[64,64,64], center_dim=[128,128,128], nheads=8, recurr=8, toplist=[2,2,64], mergep=16, num_groups=4, chunksize=512):
        super().__init__()
        # self.seq_len = seq_len
        self.dim = input_dim
        # self.head_dim = input_dim//nheads
        self.head_dim = input_dim
        self.chunksize=chunksize
        
        self.scale=self.head_dim**0.5
        
        # self.kanc=Mlp1(output_dim, output_dim, hidden_dim)
        self.center=nn.ModuleList()
        self.center=nn.ParameterList()
        self.centerq=nn.ParameterList()
        self.center1=nn.ParameterList()
        self.threshold_w=nn.ParameterList()
        self.codeup_proj=nn.ModuleList()
        self.qcodeup_proj=nn.ModuleList()
        self.kcodeup_proj=nn.ModuleList()
        self.ccup_proj=nn.ModuleList()
        self.qokrup_proj=nn.ModuleList()
        self.qksup_proj=nn.ModuleList()
        self.qkrsup_proj=nn.ModuleList()
        self.kvupdim=nn.ModuleList()
        self.kvdowndim=nn.ModuleList()
        self.vupdim=nn.ModuleList()
        self.vdowndim=nn.ModuleList()
        self.posdelta=nn.ModuleList()
        self.posdeltaqkv=nn.ModuleList()
        self.realted_book_proj=nn.ModuleList()
        self.memmap=[]
        self.K_Mem=[]
        self.V_Mem=[]
        self.Slsek=[]
        self.Slsev=[]
        requires_grad=True
        self.decay_scale=16

        self.centerq.append(nn.Parameter(torch.rand(1,nheads,center_len[0], center_dim[0]).to(torch.bfloat16),requires_grad=requires_grad))
        self.center.append(nn.Parameter(torch.rand(1,nheads,center_len[0], center_dim[0]).to(torch.bfloat16),requires_grad=requires_grad))
        # for i in range(len(center_len)):
        #     self.qkrsup_proj.append(nn.ModuleList())
        #     self.center.append(nn.Parameter(torch.rand(1,nheads,center_len[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad))
        #     self.threshold_w.append(nn.Parameter(torch.rand(1,nheads*num_groups,1, center_len[i]).to(torch.bfloat16),requires_grad=requires_grad))
        #     # self.center1.append(nn.Parameter(torch.rand(1,nheads,center_dim[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad))
        #     # self.center.append(nn.Parameter(torch.rand(1,nheads,center_len[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad))
        #     # self.qcodeup_proj.append(nn.Linear(center_dim[i], center_len[i], bias=True))
        #     self.kvupdim.append(nn.Linear(center_dim[i], 2*center_dim[i], bias=True))
        #     self.kvdowndim.append(nn.Linear(2*center_dim[i], center_dim[i], bias=True))
        #     self.vupdim.append(nn.Linear(center_dim[i], 2*center_dim[i], bias=True))
        #     self.vdowndim.append(nn.Linear(2*center_dim[i], center_dim[i], bias=True))
        #     self.qksup_proj.append(nn.Linear(center_len[i], center_len[i], bias=True))
        #     # if i<len(center_len)-1:
        #     for j in range(len(center_len)):
        #         self.qkrsup_proj[i].append(nn.Linear(center_len[i], center_len[j], bias=True))
        #     # self.center.append(Codebook_MultiH_KV(center_len[i],center_dim[i],center_dim[i],nheads))
        #     # nn.Parameter(torch.rand(1,nheads,center_len[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad)

        
        self.coords=[]
        self.memsize=center_len
        self.center_len=center_len
        self.center_dim=center_dim
        

        self.initt=0
        self.recurr=recurr
        self.topk=toplist
        self.mergep=mergep
        self.NormL=nn.LayerNorm(center_dim[0])
        # self.multi_proj=nn.Linear(sum(center_dim),center_dim[0])
        print("MulticodebookR_RLA")
        

    
        
    def forward(self, q, k_pos, v, k, seg_len=16,
                use_cache = False,
                past_key_value_s = None,
                # past_key_values: Optional[Cache] = None,
                ):


        # use_cache = False
        b,h,n,d=k.shape


        ki=k
        # k = k_pos
        vi=v
        qi=q
        out=[]
        outk=[]
        outv=[]
        topq=None
        
        # q = F.normalize(q,dim=-1)
        # k = F.normalize(k,dim=-1)
        # v = F.normalize(v,dim=-1)
        
        klistr=[]
        vlistr=[]
        delatr=[]
        cclistr=[]
        rlistr=[]
        for i in range(0,len(self.center_len)):
            klistr.append(None)
            vlistr.append(None)
            delatr.append(None)
            cclistr.append(None)
            rlistr.append(None)
            
        flist=[]
        slist=[]
        chdy=0
        b,h,n,d=ki.shape
        if past_key_value_s is not None:
            klistr,vlistr,delatr,cclistr,rlistr=past_key_value_s[0],past_key_value_s[1],past_key_value_s[2],past_key_value_s[3],past_key_value_s[4]
              


        
        mk = repeat(self.center[0], '1 h n d -> b h n d', b=b, h=h)
        mq = repeat(self.center[0], '1 h n d -> b h n d', b=b, h=h)
        cq=(mq@(q).transpose(-1,-2)).transpose(-1,-2)/(self.decay_scale)
        ck=F.logsigmoid(mk@(k).transpose(-1,-2)).transpose(-1,-2)/(self.decay_scale)
        ckw=(mk@(k).transpose(-1,-2)).transpose(-1,-2)/(self.decay_scale)
        cq = cq.transpose(1,2)
        ckw = ckw.transpose(1,2)
        v = v.transpose(1,2)
        # ok, ks = chunk_gla_transpose(q, k, ckw, ck, initial_state=klistr[0], output_final_state=use_cache)
        # qok=F.softmax(ok,dim=-1)
        # qok=F.sigmoid(ok)
        # qok=self.qksup_proj[0](qok)
        # qok = F.gelu(qok)
        # qok=self.qkrsup_proj[0][0]((qok))
        # chunk_gated_delta_rule(cq,ckw,v,vk)
        o, vs = chunk_gated_delta_rule(
            cq,
            ckw.to(vi.dtype),
            v,
            ck,
            beta=torch.ones_like(cq[...,0]),
            initial_state=vlistr[0],
            output_final_state=use_cache,
            scale=1
        )


        # qoksum=torch.logsumexp(qoks,dim=-1).detach()
        # qok1sum=torch.logsumexp(qoks1,dim=-1).detach()
        # qok2sum=torch.logsumexp(qoks2,dim=-1).detach()
        # qok3sum=torch.logsumexp(qoks3,dim=-1).detach()
        # flist.append(qoksum[...,None])
        # flist.append(qok1sum[...,None])
        # flist.append(qok2sum[...,None])
        # flist.append(qok3sum[...,None])


        # outweight = torch.cat(flist,dim=-1)
        # outweight = torch.logsumexp(outweight.detach(),dim=-1)[...,None]

        # o = o * (flist[0]-outweight).exp()
        # o1 = o1 * (flist[1]-outweight).exp()
        # o2 = o2 * (flist[2]-outweight).exp()
        # o3 = o3 * (flist[3]-outweight).exp()

        out = o.transpose(1,2)
        if use_cache:
            # klistr[0]=(ks)
            vlistr[0]=(vs)
            # cclistr[0]=(ccs)
            # cclistr[1]=(cc1s)
            # rlistr[0]=(rrs)
            # rlistr[1]=(rr1s)


        
        
        if use_cache:
            delatr[0]=None
            # delatr[1]=(deltakv)
        # qi,ki,vi=self.posdeltaqkv[i](qi,ki,vi,None,mk,None,topq)
        if use_cache:    
            past_key_value_s=(klistr,vlistr,delatr,cclistr,rlistr)
            
 

        # out=o+o1

        return out, past_key_value_s




class MulticodebookR_RLA_noflashcluster_relationXindependent_Z_hasresidual_useq_kvz_gla_norelation_nothresholdz_hasmetala(nn.Module):
    def __init__(self, input_dim, output_dim, center_len=[64,64,64], center_dim=[128,128,128], nheads=8, recurr=8, toplist=[2,2,64], mergep=16, num_groups=4, chunksize=512):
        super().__init__()
        # self.seq_len = seq_len
        self.dim = input_dim
        # self.head_dim = input_dim//nheads
        self.head_dim = input_dim
        self.chunksize=chunksize
        
        self.scale=self.head_dim**0.5
        
        # self.kanc=Mlp1(output_dim, output_dim, hidden_dim)
        self.center=nn.ModuleList()
        self.center=nn.ParameterList()
        self.center1=nn.ParameterList()
        self.threshold_w=nn.ParameterList()
        self.codeup_proj=nn.ModuleList()
        self.qcodeup_proj=nn.ModuleList()
        self.kcodeup_proj=nn.ModuleList()
        self.ccup_proj=nn.ModuleList()
        self.qokrup_proj=nn.ModuleList()
        self.qksup_proj=nn.ModuleList()
        self.qkrsup_proj=nn.ModuleList()
        self.kvupdim=nn.ModuleList()
        self.kvdowndim=nn.ModuleList()
        self.vupdim=nn.ModuleList()
        self.vdowndim=nn.ModuleList()
        self.posdelta=nn.ModuleList()
        self.posdeltaqkv=nn.ModuleList()
        self.realted_book_proj=nn.ModuleList()
        self.memmap=[]
        self.K_Mem=[]
        self.V_Mem=[]
        self.Slsek=[]
        self.Slsev=[]
        requires_grad=True
        self.decay_scale=16

        for i in range(len(center_len)):
            self.qkrsup_proj.append(nn.ModuleList())
            self.center.append(nn.Parameter(torch.rand(1,nheads,center_len[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad))
            self.threshold_w.append(nn.Parameter(torch.rand(1,nheads*num_groups,1, center_len[i]).to(torch.bfloat16),requires_grad=requires_grad))
            # self.center1.append(nn.Parameter(torch.rand(1,nheads,center_dim[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad))
            # self.center.append(nn.Parameter(torch.rand(1,nheads,center_len[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad))
            self.qcodeup_proj.append(nn.Linear(center_dim[i], center_len[i], bias=True))
            self.kvupdim.append(nn.Linear(center_dim[i], 2*center_dim[i], bias=True))
            self.kvdowndim.append(nn.Linear(2*center_dim[i], center_dim[i], bias=True))
            self.vupdim.append(nn.Linear(center_dim[i], 2*center_dim[i], bias=True))
            self.vdowndim.append(nn.Linear(2*center_dim[i], center_dim[i], bias=True))
            self.qksup_proj.append(nn.Linear(center_len[i], center_len[i], bias=True))
            # if i<len(center_len)-1:
            for j in range(len(center_len)):
                self.qkrsup_proj[i].append(nn.Linear(center_len[i], center_len[j], bias=True))
            # self.center.append(Codebook_MultiH_KV(center_len[i],center_dim[i],center_dim[i],nheads))
            # nn.Parameter(torch.rand(1,nheads,center_len[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad)

        
        self.coords=[]
        self.memsize=center_len
        self.center_len=center_len
        self.center_dim=center_dim
        

        self.initt=0
        self.recurr=recurr
        self.topk=toplist
        self.mergep=mergep
        self.NormL=nn.LayerNorm(center_dim[0])
        # self.multi_proj=nn.Linear(sum(center_dim),center_dim[0])
        print("MulticodebookR_RLA")
        

    
        
    def forward(self, q, k_pos, v, k, seg_len=16,
                use_cache = False,
                past_key_value_s = None,
                # past_key_values: Optional[Cache] = None,
                ):


        # use_cache = False
        b,h,n,d=k.shape


        ki=k
        # k = k_pos
        vi=v
        qi=q
        out=[]
        outk=[]
        outv=[]
        topq=None
        
        # q = F.normalize(q,dim=-1)
        # k = F.normalize(k,dim=-1)
        # v = F.normalize(v,dim=-1)
        
        klistr=[]
        vlistr=[]
        delatr=[]
        cclistr=[]
        rlistr=[]
        for i in range(0,len(self.center_len)):
            klistr.append(None)
            vlistr.append(None)
            delatr.append(None)
            cclistr.append(None)
            rlistr.append(None)
            
        flist=[]
        slist=[]
        chdy=0
        b,h,n,d=ki.shape
        if past_key_value_s is not None:
            klistr,vlistr,delatr,cclistr,rlistr=past_key_value_s[0],past_key_value_s[1],past_key_value_s[2],past_key_value_s[3],past_key_value_s[4]
              


        
        mk = repeat(self.center[0], '1 h n d -> b h n d', b=b, h=h)
        ck=F.logsigmoid(mk@(k).transpose(-1,-2)).transpose(-1,-2)/(self.decay_scale)
        ckw=((1-ck.float().exp())).to(vi.dtype)
        ok, ks = chunk_gla_transpose(q, k, ckw, ck, initial_state=klistr[0], output_final_state=use_cache)
        qok=F.sigmoid(ok)
        qok=self.qksup_proj[0](qok)+self.qcodeup_proj[0](q/16)
        qok = F.gelu(qok)
        qok=self.qkrsup_proj[0][0]((qok))
        o, vs = chunk_gla_v(
            qok,
            ckw.to(vi.dtype),
            v,
            ck,
            initial_state=vlistr[0],
            output_final_state=use_cache,
            scale=1
        )
        ckw = repeat(ckw[:,:,None], 'b h 1 n d -> b (h g) n d', g = q.shape[1]//h) 
        ck = repeat(ck[:,:,None], 'b h 1 n d -> b (h g) n d', g = q.shape[1]//h) 
        k = repeat(k[:,:,None], 'b h 1 n d -> b (h g) n d', g = q.shape[1]//h) 
        v = repeat(v[:,:,None], 'b h 1 n d -> b (h g) n d', g = q.shape[1]//h) 
        k1 = k-o
        v1 = v-o
        k1 =self.kvdowndim[0](F.gelu(self.kvupdim[0]((k1))))
        v1 =self.vdowndim[0](F.gelu(self.vupdim[0]((v1))))
        
        
        # mk1 = repeat(self.center[1], '1 h n d -> b h n d', b=b, h=h)
        mk1 = repeat(self.center[1][:,:,None], '1 h 1 n d -> b (h g) n d',  b=b,g = q.shape[1]//h) 
        ck1=F.logsigmoid(mk1@(k1).transpose(-1,-2)).transpose(-1,-2)/self.decay_scale
        ckw1=((1-ck1.float().exp())).to(vi.dtype)
        ok1, ks1 = chunk_gla_transpose(q, k1, ckw1, ck1, initial_state=klistr[1], output_final_state=use_cache)
        qok1=F.sigmoid(ok1)
        qok1=self.qksup_proj[1](qok1)+self.qcodeup_proj[1](q/16)
        qok1 = F.gelu(qok1)
        # qokr01,_ = chunk_gla_v(qok, ckw.to(vi.dtype), ckw1, ck, scale=1)
        # qok1=F.gelu(self.qkrsup_proj[1][0]((qokr01)))*self.qkrsup_proj[1][1]((qok1))
        qok1=F.gelu(self.qkrsup_proj[1][0]((qok)))*self.qkrsup_proj[1][1]((qok1))
        o1, vs1 = chunk_gla_v(
            qok1,
            ckw1.to(vi.dtype),
            v1,
            ck1,
            initial_state=vlistr[1],
            output_final_state=use_cache,
            scale=1
        )
        k2 = k1 - o1
        # v2 = repeat(v[:,:,None], 'b h 1 n d -> b (h g) n d', g = q.shape[1]//h) 
        v2 = v1-o1
        k2 =self.kvdowndim[1](F.gelu(self.kvupdim[1]((k2))))
        v2 =self.vdowndim[1](F.gelu(self.vupdim[1]((v2))))
        

        # mk2 = repeat(self.center[2], '1 h n d -> b h n d', b=b, h=h)
        mk2 = repeat(self.center[2][:,:,None], '1 h 1 n d -> b (h g) n d',  b=b,g = q.shape[1]//h) 
        ck2=F.logsigmoid(mk2@(k2).transpose(-1,-2)).transpose(-1,-2)/self.decay_scale
        ckw2=((1-ck2.float().exp())).to(vi.dtype)
        ok2, ks2 = chunk_gla_transpose(q, k2, ckw2, ck2, initial_state=klistr[2], output_final_state=use_cache)
        qok2=F.sigmoid(ok2)
        qok2=self.qksup_proj[2](qok2)+self.qcodeup_proj[2](q/16)
        # qok2 = F.relu(qok2-self.threshold_w[2])+self.threshold_w[2]/self.center_len[2]
        qok2 = F.gelu(qok2)
        # qokr12,_ = chunk_gla_v(qok1, ckw1.to(vi.dtype), ckw2, ck1, scale=1)
        # qok2=F.gelu(self.qkrsup_proj[2][0]((qokr12)))*F.gelu(self.qkrsup_proj[2][1]((qokr01)))*self.qkrsup_proj[2][2]((qok2))
        # qok2=F.gelu(self.qkrsup_proj[2][0]((qokr12)))*self.qkrsup_proj[2][2]((qok2))
        qok2=F.gelu(self.qkrsup_proj[2][0]((qok)))*F.gelu(self.qkrsup_proj[2][1]((qok1)))*self.qkrsup_proj[2][2]((qok2))
        o2, vs2 = chunk_gla_v(
            qok2,
            ckw2.to(vi.dtype),
            v2,
            ck2,
            initial_state=vlistr[2],
            output_final_state=use_cache,
            scale=1
        )
        k3 = k2 - o2
        # v3 = repeat(v[:,:,None], 'b h 1 n d -> b (h g) n d', g = q.shape[1]//h) 
        v3 = v2 - o2
        k3 =self.kvdowndim[2](F.gelu(self.kvupdim[2]((k3))))
        v3 =self.vdowndim[2](F.gelu(self.vupdim[2]((v3))))
        
        # mk3 = repeat(self.center[3], '1 h n d -> b h n d', b=b, h=h)
        mk3 = repeat(self.center[3][:,:,None], '1 h 1 n d -> b (h g) n d',  b=b,g = q.shape[1]//h) 
        ck3=F.logsigmoid(mk3@(k3).transpose(-1,-2)).transpose(-1,-2)/self.decay_scale
        ckw3=((1-ck3.float().exp())).to(vi.dtype)
        ok3, ks3 = chunk_gla_transpose(q, k3, ckw3, ck3, initial_state=klistr[3], output_final_state=use_cache)
        qok3=F.sigmoid(ok3)
        qok3=self.qksup_proj[3](qok3)+self.qcodeup_proj[3](q/16)
        # qok3 = F.relu(qok3-self.threshold_w[3])+self.threshold_w[3]/self.center_len[3]
        qok3 = F.gelu(qok3)
        # qokr23,_ = chunk_gla_v(qok2, ckw2.to(vi.dtype), ckw3, ck2, scale=1)
        # qok3=F.gelu(self.qkrsup_proj[3][0]((qokr12)))*F.gelu(self.qkrsup_proj[3][1]((qokr01)))*F.gelu(self.qkrsup_proj[3][2]((qokr02)))*self.qkrsup_proj[3][3]((qok3))
        # qok3=F.gelu(self.qkrsup_proj[3][0]((qokr23)))*self.qkrsup_proj[3][3]((qok3))
        qok3=F.gelu(self.qkrsup_proj[3][0]((qok)))*F.gelu(self.qkrsup_proj[3][1]((qok1)))*F.gelu(self.qkrsup_proj[3][2]((qok2)))*self.qkrsup_proj[3][3]((qok3))
        o3, vs3 = chunk_gla_v(
            qok3,
            ckw3.to(vi.dtype),
            v3,
            ck3,
            initial_state=vlistr[3],
            output_final_state=use_cache,
            scale=1
        )

        
        # qok=self.qkrsup_proj[0][0](qok)*(self.qkrsup_proj[0][1](qok1))*(self.qkrsup_proj[0][2](qok2))* (self.qkrsup_proj[0][3](qok3))
        # qok1=(self.qkrsup_proj[1][0](qok))*self.qkrsup_proj[1][1](qok1)*(self.qkrsup_proj[1][2](qok2))* (self.qkrsup_proj[1][3](qok3))
        # qok2=(self.qkrsup_proj[2][0](qok))*(self.qkrsup_proj[2][1](qok1))*self.qkrsup_proj[2][2](qok2)* (self.qkrsup_proj[2][3](qok3))
        # qok3=(self.qkrsup_proj[3][0](qok))*(self.qkrsup_proj[3][1](qok1))*(self.qkrsup_proj[3][2](qok2))*self.qkrsup_proj[3][3](qok3)
        
        # qok=self.qkrsup_proj[0][0]((qok))
        # qok1=F.gelu(self.qkrsup_proj[1][0]((qok)))*self.qkrsup_proj[1][1]((qok1))
        # qok2=F.gelu(self.qkrsup_proj[2][0]((qok)))*F.gelu(self.qkrsup_proj[2][1]((qok1)))*self.qkrsup_proj[2][2]((qok2))
        # qok3=F.gelu(self.qkrsup_proj[3][0]((qok)))*F.gelu(self.qkrsup_proj[3][1]((qok1)))*F.gelu(self.qkrsup_proj[3][2]((qok2)))*self.qkrsup_proj[3][3]((qok3))


        
        qoks=qok
        qoks1=qok1
        qoks2=qok2
        qoks3=qok3


        # qoksum=torch.logsumexp(qoks,dim=-1).detach()
        # qok1sum=torch.logsumexp(qoks1,dim=-1).detach()
        # qok2sum=torch.logsumexp(qoks2,dim=-1).detach()
        # qok3sum=torch.logsumexp(qoks3,dim=-1).detach()
        # flist.append(qoksum[...,None])
        # flist.append(qok1sum[...,None])
        # flist.append(qok2sum[...,None])
        # flist.append(qok3sum[...,None])


        # outweight = torch.cat(flist,dim=-1)
        # outweight = torch.logsumexp(outweight.detach(),dim=-1)[...,None]

        # o = o * (flist[0]-outweight).exp()
        # o1 = o1 * (flist[1]-outweight).exp()
        # o2 = o2 * (flist[2]-outweight).exp()
        # o3 = o3 * (flist[3]-outweight).exp()

        out = o + o1 + o2 + o3
        if use_cache:
            klistr[0]=(ks)
            vlistr[0]=(vs)
            klistr[1]=(ks1)
            vlistr[1]=(vs1)
            klistr[2]=(ks2)
            vlistr[2]=(vs2)
            klistr[3]=(ks3)
            vlistr[3]=(vs3)
            # cclistr[0]=(ccs)
            # cclistr[1]=(cc1s)
            # rlistr[0]=(rrs)
            # rlistr[1]=(rr1s)


        
        
        if use_cache:
            delatr[0]=None
            # delatr[1]=(deltakv)
        # qi,ki,vi=self.posdeltaqkv[i](qi,ki,vi,None,mk,None,topq)
        if use_cache:    
            past_key_value_s=(klistr,vlistr,delatr,cclistr,rlistr)
            
 

        # out=o+o1

        return out, past_key_value_s



class MulticodebookR_RLA_noflashcluster_relationXindependent_Z_nometala3_hasresidual_useq_kvz_gla_norelation_hasthreshold_norm(nn.Module):
    def __init__(self, input_dim, output_dim, center_len=[64,64,64], center_dim=[128,128,128], nheads=8, recurr=8, toplist=[2,2,64], mergep=16, num_groups=4, chunksize=512):
        super().__init__()
        # self.seq_len = seq_len
        self.dim = input_dim
        # self.head_dim = input_dim//nheads
        self.head_dim = input_dim
        self.chunksize=chunksize
        
        self.scale=self.head_dim**0.5
        
        # self.kanc=Mlp1(output_dim, output_dim, hidden_dim)
        self.center=nn.ModuleList()
        self.center=nn.ParameterList()
        self.center1=nn.ParameterList()
        self.threshold_w=nn.ParameterList()
        self.threshold_w2=nn.ParameterList()
        self.codeup_proj=nn.ModuleList()
        self.qcodeup_proj=nn.ModuleList()
        self.kcodeup_proj=nn.ModuleList()
        self.ccup_proj=nn.ModuleList()
        self.qokrup_proj=nn.ModuleList()
        self.qksup_proj=nn.ModuleList()
        self.qkrsup_proj=nn.ModuleList()
        self.kvupdim=nn.ModuleList()
        self.kvdowndim=nn.ModuleList()
        self.vupdim=nn.ModuleList()
        self.vdowndim=nn.ModuleList()
        self.normkv=nn.ModuleList()
        self.normq=nn.ModuleList()
        self.posdelta=nn.ModuleList()
        self.posdeltaqkv=nn.ModuleList()
        self.realted_book_proj=nn.ModuleList()
        self.memmap=[]
        self.K_Mem=[]
        self.V_Mem=[]
        self.Slsek=[]
        self.Slsev=[]
        requires_grad=True
        self.decay_scale=16

        for i in range(len(center_len)):
            self.qkrsup_proj.append(nn.ModuleList())
            self.center.append(nn.Parameter(torch.rand(1,nheads,center_len[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad))
            self.threshold_w.append(nn.Parameter(torch.rand(1,nheads*num_groups,1, center_len[i]).to(torch.bfloat16),requires_grad=requires_grad))
            self.threshold_w2.append(nn.Parameter(torch.rand(1,nheads*num_groups,1, center_len[i]).to(torch.bfloat16),requires_grad=requires_grad))
            # self.center1.append(nn.Parameter(torch.rand(1,nheads,center_dim[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad))
            # self.center.append(nn.Parameter(torch.rand(1,nheads,center_len[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad))
            # self.qcodeup_proj.append(nn.Linear(center_dim[i], center_len[i], bias=True))
            self.kvupdim.append(nn.Linear(center_dim[i], 2*center_dim[i], bias=True))
            self.kvdowndim.append(nn.Linear(2*center_dim[i], center_dim[i], bias=True))
            self.vupdim.append(nn.Linear(center_dim[i], 2*center_dim[i], bias=True))
            self.vdowndim.append(nn.Linear(2*center_dim[i], center_dim[i], bias=True))
            self.qksup_proj.append(nn.Linear(center_len[i], center_len[i], bias=True))
            self.normkv.append(nn.LayerNorm(center_dim[i]))
            self.normq.append(nn.LayerNorm(center_dim[i]))
            # if i<len(center_len)-1:
            for j in range(len(center_len)):
                self.qkrsup_proj[i].append(nn.Linear(center_len[i], center_len[j], bias=True))
            # self.center.append(Codebook_MultiH_KV(center_len[i],center_dim[i],center_dim[i],nheads))
            # nn.Parameter(torch.rand(1,nheads,center_len[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad)

        
        self.coords=[]
        self.memsize=center_len
        self.center_len=center_len
        self.center_dim=center_dim
        

        self.initt=0
        self.recurr=recurr
        self.topk=toplist
        self.mergep=mergep
        self.NormL=nn.LayerNorm(center_dim[0])
        # self.multi_proj=nn.Linear(sum(center_dim),center_dim[0])
        print("MulticodebookR_RLA")
        

    
        
    def forward(self, q, k_pos, v, k, seg_len=16,
                use_cache = False,
                past_key_value_s = None,
                # past_key_values: Optional[Cache] = None,
                ):


        use_cache = False
        b,h,n,d=k.shape


        ki=k
        # k = k_pos
        vi=v
        qi=q
        out=[]
        outk=[]
        outv=[]
        topq=None
        
        # q = self.normq[0](q)
        k = self.normkv[0](k)
        v = self.normkv[0](v)
        
        klistr=[]
        vlistr=[]
        delatr=[]
        cclistr=[]
        rlistr=[]
        for i in range(0,len(self.center_len)):
            klistr.append(None)
            vlistr.append(None)
            delatr.append(None)
            cclistr.append(None)
            rlistr.append(None)
            
        flist=[]
        slist=[]
        chdy=0
        b,h,n,d=ki.shape
        if past_key_value_s is not None:
            klistr,vlistr,delatr,cclistr,rlistr=past_key_value_s[0],past_key_value_s[1],past_key_value_s[2],past_key_value_s[3],past_key_value_s[4]
              


        
        mk = repeat(self.center[0], '1 h n d -> b h n d', b=b, h=h)
        ck=F.logsigmoid(mk@(k).transpose(-1,-2)).transpose(-1,-2)/(self.decay_scale)
        ckw=((1-ck.float().exp())).to(vi.dtype)
        ok, ks = chunk_gla_transpose(q, k, ckw, ck, initial_state=klistr[0], output_final_state=use_cache)
        qok=F.sigmoid(ok)
        qok=self.qksup_proj[0](qok)
        qok = F.gelu(qok-self.threshold_w[0])+self.threshold_w2[0]
        qok=self.qkrsup_proj[0][0]((qok))
        o, vs = chunk_gla_v(
            qok,
            ckw.to(vi.dtype),
            v,
            ck,
            initial_state=vlistr[0],
            output_final_state=use_cache,
            scale=1
        )
        ckw = repeat(ckw[:,:,None], 'b h 1 n d -> b (h g) n d', g = q.shape[1]//h) 
        ck = repeat(ck[:,:,None], 'b h 1 n d -> b (h g) n d', g = q.shape[1]//h) 
        k = repeat(k[:,:,None], 'b h 1 n d -> b (h g) n d', g = q.shape[1]//h) 
        v = repeat(v[:,:,None], 'b h 1 n d -> b (h g) n d', g = q.shape[1]//h) 
        k1 = k-o
        v1 = v-o
        k1 = self.normkv[1](k1)
        v1 = self.normkv[1](v1)
        k1 =self.kvdowndim[0](F.gelu(self.kvupdim[0]((k1))))
        v1 =self.vdowndim[0](F.gelu(self.vupdim[0]((v1))))
        
        
        # mk1 = repeat(self.center[1], '1 h n d -> b h n d', b=b, h=h)
        mk1 = repeat(self.center[1][:,:,None], '1 h 1 n d -> b (h g) n d',  b=b,g = q.shape[1]//h) 
        ck1=F.logsigmoid(mk1@(k1).transpose(-1,-2)).transpose(-1,-2)/self.decay_scale
        ckw1=((1-ck1.float().exp())).to(vi.dtype)
        ok1, ks1 = chunk_gla_transpose(q, k1, ckw1, ck1, initial_state=klistr[1], output_final_state=use_cache)
        qok1=F.sigmoid(ok1)
        qok1=self.qksup_proj[1](qok1)
        qok1 = F.gelu(qok1-self.threshold_w[1])+self.threshold_w2[1]
        # qok1 = F.gelu(qok1)
        # qokr01,_ = chunk_gla_v(qok, ckw.to(vi.dtype), ckw1, ck, scale=1)
        # qok1=F.gelu(self.qkrsup_proj[1][0]((qokr01)))*self.qkrsup_proj[1][1]((qok1))
        qok1=F.gelu(self.qkrsup_proj[1][0]((qok)))*self.qkrsup_proj[1][1]((qok1))
        o1, vs1 = chunk_gla_v(
            qok1,
            ckw1.to(vi.dtype),
            v1,
            ck1,
            initial_state=vlistr[1],
            output_final_state=use_cache,
            scale=1
        )
        k2 = k1 - o1
        # v2 = repeat(v[:,:,None], 'b h 1 n d -> b (h g) n d', g = q.shape[1]//h) 
        v2 = v1-o1
        k2 = self.normkv[2](k2)
        v2 = self.normkv[2](v2)
        k2 =self.kvdowndim[1](F.gelu(self.kvupdim[1]((k2))))
        v2 =self.vdowndim[1](F.gelu(self.vupdim[1]((v2))))
        

        # mk2 = repeat(self.center[2], '1 h n d -> b h n d', b=b, h=h)
        mk2 = repeat(self.center[2][:,:,None], '1 h 1 n d -> b (h g) n d',  b=b,g = q.shape[1]//h) 
        ck2=F.logsigmoid(mk2@(k2).transpose(-1,-2)).transpose(-1,-2)/self.decay_scale
        ckw2=((1-ck2.float().exp())).to(vi.dtype)
        ok2, ks2 = chunk_gla_transpose(q, k2, ckw2, ck2, initial_state=klistr[2], output_final_state=use_cache)
        qok2=F.sigmoid(ok2)
        qok2=self.qksup_proj[2](qok2)
        # qok2 = F.relu(qok2-self.threshold_w[2])+self.threshold_w[2]/self.center_len[2]
        qok2 = F.gelu(qok2-self.threshold_w[2])+self.threshold_w2[2]
        # qokr12,_ = chunk_gla_v(qok1, ckw1.to(vi.dtype), ckw2, ck1, scale=1)
        # qok2=F.gelu(self.qkrsup_proj[2][0]((qokr12)))*F.gelu(self.qkrsup_proj[2][1]((qokr01)))*self.qkrsup_proj[2][2]((qok2))
        # qok2=F.gelu(self.qkrsup_proj[2][0]((qokr12)))*self.qkrsup_proj[2][2]((qok2))
        qok2=F.gelu(self.qkrsup_proj[2][0]((qok)))*F.gelu(self.qkrsup_proj[2][1]((qok1)))*self.qkrsup_proj[2][2]((qok2))
        o2, vs2 = chunk_gla_v(
            qok2,
            ckw2.to(vi.dtype),
            v2,
            ck2,
            initial_state=vlistr[2],
            output_final_state=use_cache,
            scale=1
        )
        k3 = k2 - o2
        # v3 = repeat(v[:,:,None], 'b h 1 n d -> b (h g) n d', g = q.shape[1]//h) 
        v3 = v2 - o2
        k3 = self.normkv[3](k3)
        v3 = self.normkv[3](v3)
        k3 =self.kvdowndim[2](F.gelu(self.kvupdim[2]((k3))))
        v3 =self.vdowndim[2](F.gelu(self.vupdim[2]((v3))))
        
        # mk3 = repeat(self.center[3], '1 h n d -> b h n d', b=b, h=h)
        mk3 = repeat(self.center[3][:,:,None], '1 h 1 n d -> b (h g) n d',  b=b,g = q.shape[1]//h) 
        ck3=F.logsigmoid(mk3@(k3).transpose(-1,-2)).transpose(-1,-2)/self.decay_scale
        ckw3=((1-ck3.float().exp())).to(vi.dtype)
        ok3, ks3 = chunk_gla_transpose(q, k3, ckw3, ck3, initial_state=klistr[3], output_final_state=use_cache)
        qok3=F.sigmoid(ok3)
        qok3=self.qksup_proj[3](qok3)
        # qok3 = F.relu(qok3-self.threshold_w[3])+self.threshold_w[3]/self.center_len[3]
        qok3 = F.gelu(qok3-self.threshold_w[3])+self.threshold_w2[3]
        # qokr23,_ = chunk_gla_v(qok2, ckw2.to(vi.dtype), ckw3, ck2, scale=1)
        # qok3=F.gelu(self.qkrsup_proj[3][0]((qokr12)))*F.gelu(self.qkrsup_proj[3][1]((qokr01)))*F.gelu(self.qkrsup_proj[3][2]((qokr02)))*self.qkrsup_proj[3][3]((qok3))
        # qok3=F.gelu(self.qkrsup_proj[3][0]((qokr23)))*self.qkrsup_proj[3][3]((qok3))
        qok3=F.gelu(self.qkrsup_proj[3][0]((qok)))*F.gelu(self.qkrsup_proj[3][1]((qok1)))*F.gelu(self.qkrsup_proj[3][2]((qok2)))*self.qkrsup_proj[3][3]((qok3))
        o3, vs3 = chunk_gla_v(
            qok3,
            ckw3.to(vi.dtype),
            v3,
            ck3,
            initial_state=vlistr[3],
            output_final_state=use_cache,
            scale=1
        )

        
        # qok=self.qkrsup_proj[0][0](qok)*(self.qkrsup_proj[0][1](qok1))*(self.qkrsup_proj[0][2](qok2))* (self.qkrsup_proj[0][3](qok3))
        # qok1=(self.qkrsup_proj[1][0](qok))*self.qkrsup_proj[1][1](qok1)*(self.qkrsup_proj[1][2](qok2))* (self.qkrsup_proj[1][3](qok3))
        # qok2=(self.qkrsup_proj[2][0](qok))*(self.qkrsup_proj[2][1](qok1))*self.qkrsup_proj[2][2](qok2)* (self.qkrsup_proj[2][3](qok3))
        # qok3=(self.qkrsup_proj[3][0](qok))*(self.qkrsup_proj[3][1](qok1))*(self.qkrsup_proj[3][2](qok2))*self.qkrsup_proj[3][3](qok3)
        
        # qok=self.qkrsup_proj[0][0]((qok))
        # qok1=F.gelu(self.qkrsup_proj[1][0]((qok)))*self.qkrsup_proj[1][1]((qok1))
        # qok2=F.gelu(self.qkrsup_proj[2][0]((qok)))*F.gelu(self.qkrsup_proj[2][1]((qok1)))*self.qkrsup_proj[2][2]((qok2))
        # qok3=F.gelu(self.qkrsup_proj[3][0]((qok)))*F.gelu(self.qkrsup_proj[3][1]((qok1)))*F.gelu(self.qkrsup_proj[3][2]((qok2)))*self.qkrsup_proj[3][3]((qok3))


        
        qoks=qok
        qoks1=qok1
        qoks2=qok2
        qoks3=qok3


        # qoksum=torch.logsumexp(qoks,dim=-1).detach()
        # qok1sum=torch.logsumexp(qoks1,dim=-1).detach()
        # qok2sum=torch.logsumexp(qoks2,dim=-1).detach()
        # qok3sum=torch.logsumexp(qoks3,dim=-1).detach()
        # flist.append(qoksum[...,None])
        # flist.append(qok1sum[...,None])
        # flist.append(qok2sum[...,None])
        # flist.append(qok3sum[...,None])


        # outweight = torch.cat(flist,dim=-1)
        # outweight = torch.logsumexp(outweight.detach(),dim=-1)[...,None]

        # o = o * (flist[0]-outweight).exp()
        # o1 = o1 * (flist[1]-outweight).exp()
        # o2 = o2 * (flist[2]-outweight).exp()
        # o3 = o3 * (flist[3]-outweight).exp()

        out = o + o1 + o2 + o3
        if use_cache:
            klistr[0]=(ks)
            vlistr[0]=(vs)
            klistr[1]=(ks1)
            vlistr[1]=(vs1)
            klistr[2]=(ks2)
            vlistr[2]=(vs2)
            klistr[3]=(ks3)
            vlistr[3]=(vs3)
            # cclistr[0]=(ccs)
            # cclistr[1]=(cc1s)
            # rlistr[0]=(rrs)
            # rlistr[1]=(rr1s)


        
        
        if use_cache:
            delatr[0]=(deltakv)
            # delatr[1]=(deltakv)
        # qi,ki,vi=self.posdeltaqkv[i](qi,ki,vi,None,mk,None,topq)
        if use_cache:    
            past_key_value_s=(klistr,vlistr,delatr,cclistr,rlistr)
            
 

        # out=o+o1

        return out, past_key_value_s


    
class MulticodebookR_RLA_noflashcluster_relationXindependent_Z_nometala3_hasresidual_useq_kvz_gla_norelation_nothreshold(nn.Module):
    def __init__(self, input_dim, output_dim, center_len=[64,64,64], center_dim=[128,128,128], nheads=8, recurr=8, toplist=[2,2,64], mergep=16, num_groups=4, chunksize=512):
        super().__init__()
        # self.seq_len = seq_len
        self.dim = input_dim
        # self.head_dim = input_dim//nheads
        self.head_dim = input_dim
        self.chunksize=chunksize
        
        self.scale=self.head_dim**0.5
        
        # self.kanc=Mlp1(output_dim, output_dim, hidden_dim)
        self.center=nn.ModuleList()
        self.center=nn.ParameterList()
        self.center1=nn.ParameterList()
        self.threshold_w=nn.ParameterList()
        self.codeup_proj=nn.ModuleList()
        self.qcodeup_proj=nn.ModuleList()
        self.kcodeup_proj=nn.ModuleList()
        self.ccup_proj=nn.ModuleList()
        self.qokrup_proj=nn.ModuleList()
        self.qksup_proj=nn.ModuleList()
        self.qkrsup_proj=nn.ModuleList()
        self.kvupdim=nn.ModuleList()
        self.kvdowndim=nn.ModuleList()
        self.vupdim=nn.ModuleList()
        self.vdowndim=nn.ModuleList()
        self.posdelta=nn.ModuleList()
        self.posdeltaqkv=nn.ModuleList()
        self.realted_book_proj=nn.ModuleList()
        self.memmap=[]
        self.K_Mem=[]
        self.V_Mem=[]
        self.Slsek=[]
        self.Slsev=[]
        requires_grad=True
        self.decay_scale=16

        for i in range(len(center_len)):
            self.qkrsup_proj.append(nn.ModuleList())
            self.center.append(nn.Parameter(torch.rand(1,nheads,center_len[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad))
            self.threshold_w.append(nn.Parameter(torch.rand(1,nheads*num_groups,1, center_len[i]).to(torch.bfloat16),requires_grad=requires_grad))
            # self.center1.append(nn.Parameter(torch.rand(1,nheads,center_dim[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad))
            # self.center.append(nn.Parameter(torch.rand(1,nheads,center_len[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad))
            # self.qcodeup_proj.append(nn.Linear(center_dim[i], center_len[i], bias=True))
            self.kvupdim.append(nn.Linear(center_dim[i], 2*center_dim[i], bias=True))
            self.kvdowndim.append(nn.Linear(2*center_dim[i], center_dim[i], bias=True))
            self.vupdim.append(nn.Linear(center_dim[i], 2*center_dim[i], bias=True))
            self.vdowndim.append(nn.Linear(2*center_dim[i], center_dim[i], bias=True))
            self.qksup_proj.append(nn.Linear(center_len[i], center_len[i], bias=True))
            # if i<len(center_len)-1:
            for j in range(len(center_len)):
                self.qkrsup_proj[i].append(nn.Linear(center_len[i], center_len[j], bias=True))
            # self.center.append(Codebook_MultiH_KV(center_len[i],center_dim[i],center_dim[i],nheads))
            # nn.Parameter(torch.rand(1,nheads,center_len[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad)

        
        self.coords=[]
        self.memsize=center_len
        self.center_len=center_len
        self.center_dim=center_dim
        

        self.initt=0
        self.recurr=recurr
        self.topk=toplist
        self.mergep=mergep
        self.NormL=nn.LayerNorm(center_dim[0])
        # self.multi_proj=nn.Linear(sum(center_dim),center_dim[0])
        print("MulticodebookR_RLA")
        

    
        
    def forward(self, q, k_pos, v, k, seg_len=16,
                use_cache = False,
                past_key_value_s = None,
                # past_key_values: Optional[Cache] = None,
                ):


        use_cache = False
        b,h,n,d=k.shape


        ki=k
        # k = k_pos
        vi=v
        qi=q
        out=[]
        outk=[]
        outv=[]
        topq=None
        
        # q = F.normalize(q,dim=-1)
        # k = F.normalize(k,dim=-1)
        # v = F.normalize(v,dim=-1)
        
        klistr=[]
        vlistr=[]
        delatr=[]
        cclistr=[]
        rlistr=[]
        for i in range(0,len(self.center_len)):
            klistr.append(None)
            vlistr.append(None)
            delatr.append(None)
            cclistr.append(None)
            rlistr.append(None)
            
        flist=[]
        slist=[]
        chdy=0
        b,h,n,d=ki.shape
        if past_key_value_s is not None:
            klistr,vlistr,delatr,cclistr,rlistr=past_key_value_s[0],past_key_value_s[1],past_key_value_s[2],past_key_value_s[3],past_key_value_s[4]
              


        
        mk = repeat(self.center[0], '1 h n d -> b h n d', b=b, h=h)
        ck=F.logsigmoid(mk@(k).transpose(-1,-2)).transpose(-1,-2)/(self.decay_scale)
        ckw=((1-ck.float().exp())).to(vi.dtype)
        ok, ks = chunk_gla_transpose(q, k, ckw, ck, initial_state=klistr[0], output_final_state=use_cache)
        qok=F.sigmoid(ok)
        qok=self.qksup_proj[0](qok)
        # qok = F.relu(qok-self.threshold_w[0])+self.threshold_w[0]/self.center_len[0]
        qok = F.gelu(qok)
        qok=self.qkrsup_proj[0][0]((qok))
        o, vs = chunk_gla_v(
            qok,
            ckw.to(vi.dtype),
            v,
            ck,
            initial_state=vlistr[0],
            output_final_state=use_cache,
            scale=1
        )
        ckw = repeat(ckw[:,:,None], 'b h 1 n d -> b (h g) n d', g = q.shape[1]//h) 
        ck = repeat(ck[:,:,None], 'b h 1 n d -> b (h g) n d', g = q.shape[1]//h) 
        k = repeat(k[:,:,None], 'b h 1 n d -> b (h g) n d', g = q.shape[1]//h) 
        v = repeat(v[:,:,None], 'b h 1 n d -> b (h g) n d', g = q.shape[1]//h) 
        k1 = k-o
        v1 = v-o
        k1 =self.kvdowndim[0](F.gelu(self.kvupdim[0]((k1))))
        v1 =self.vdowndim[0](F.gelu(self.vupdim[0]((v1))))
        
        
        # mk1 = repeat(self.center[1], '1 h n d -> b h n d', b=b, h=h)
        mk1 = repeat(self.center[1][:,:,None], '1 h 1 n d -> b (h g) n d',  b=b,g = q.shape[1]//h) 
        ck1=F.logsigmoid(mk1@(k1).transpose(-1,-2)).transpose(-1,-2)/self.decay_scale
        ckw1=((1-ck1.float().exp())).to(vi.dtype)
        ok1, ks1 = chunk_gla_transpose(q, k1, ckw1, ck1, initial_state=klistr[1], output_final_state=use_cache)
        qok1=F.sigmoid(ok1)
        qok1=self.qksup_proj[1](qok1)
        # qok1 = F.relu(qok1-self.threshold_w[1])+self.threshold_w[1]/self.center_len[1]
        qok1 = F.gelu(qok1)
        # qokr01,_ = chunk_gla_v(qok, ckw.to(vi.dtype), ckw1, ck, scale=1)
        qok1=(self.qkrsup_proj[1][0](F.gelu(qok1)))*(self.qkrsup_proj[1][1]((qok1)))
        o1, vs1 = chunk_gla_v(
            qok1,
            ckw1.to(vi.dtype),
            v1,
            ck1,
            initial_state=vlistr[1],
            output_final_state=use_cache,
            scale=1
        )
        k2 = k1 - o1
        # v2 = repeat(v[:,:,None], 'b h 1 n d -> b (h g) n d', g = q.shape[1]//h) 
        v2 = v1-o1
        k2 =self.kvdowndim[1](F.gelu(self.kvupdim[1]((k2))))
        v2 =self.vdowndim[1](F.gelu(self.vupdim[1]((v2))))
        

        # mk2 = repeat(self.center[2], '1 h n d -> b h n d', b=b, h=h)
        mk2 = repeat(self.center[2][:,:,None], '1 h 1 n d -> b (h g) n d',  b=b,g = q.shape[1]//h) 
        ck2=F.logsigmoid(mk2@(k2).transpose(-1,-2)).transpose(-1,-2)/self.decay_scale
        ckw2=((1-ck2.float().exp())).to(vi.dtype)
        ok2, ks2 = chunk_gla_transpose(q, k2, ckw2, ck2, initial_state=klistr[2], output_final_state=use_cache)
        qok2=F.sigmoid(ok2)
        qok2=self.qksup_proj[2](qok2)
        # qok2 = F.relu(qok2-self.threshold_w[2])+self.threshold_w[2]/self.center_len[2]
        qok2 = F.gelu(qok2)
        # qokr12,_ = chunk_gla_v(qok1, ckw1.to(vi.dtype), ckw2, ck1, scale=1)
        # qok2=F.gelu(self.qkrsup_proj[2][0]((qokr12)))*F.gelu(self.qkrsup_proj[2][1]((qokr01)))*self.qkrsup_proj[2][2]((qok2))
        qok2=F.gelu(self.qkrsup_proj[2][0]((qok)))*F.gelu(self.qkrsup_proj[2][1]((qok1)))*(self.qkrsup_proj[2][2]((qok2)))
        o2, vs2 = chunk_gla_v(
            qok2,
            ckw2.to(vi.dtype),
            v2,
            ck2,
            initial_state=vlistr[2],
            output_final_state=use_cache,
            scale=1
        )
        k3 = k2 - o2
        # v3 = repeat(v[:,:,None], 'b h 1 n d -> b (h g) n d', g = q.shape[1]//h) 
        v3 = v2 - o2
        k3 =self.kvdowndim[2](F.gelu(self.kvupdim[2]((k3))))
        v3 =self.vdowndim[2](F.gelu(self.vupdim[2]((v3))))
        
        # mk3 = repeat(self.center[3], '1 h n d -> b h n d', b=b, h=h)
        mk3 = repeat(self.center[3][:,:,None], '1 h 1 n d -> b (h g) n d',  b=b,g = q.shape[1]//h) 
        ck3=F.logsigmoid(mk3@(k3).transpose(-1,-2)).transpose(-1,-2)/self.decay_scale
        ckw3=((1-ck3.float().exp())).to(vi.dtype)
        ok3, ks3 = chunk_gla_transpose(q, k3, ckw3, ck3, initial_state=klistr[3], output_final_state=use_cache)
        qok3=F.sigmoid(ok3)
        qok3=self.qksup_proj[3](qok3)
        # qok3 = F.relu(qok3-self.threshold_w[3])+self.threshold_w[3]/self.center_len[3]
        # qokr23,_ = chunk_gla_v(qok2, ckw2.to(vi.dtype), ckw3, ck2, scale=1)
        qok3 = F.gelu(qok3)
        # qok3=F.gelu(self.qkrsup_proj[3][0]((qokr12)))*F.gelu(self.qkrsup_proj[3][1]((qokr01)))*F.gelu(self.qkrsup_proj[3][2]((qokr02)))*self.qkrsup_proj[3][3]((qok3))
        qok3=F.gelu(self.qkrsup_proj[3][0]((qok)))*F.gelu(self.qkrsup_proj[3][1]((qok1)))*F.gelu(self.qkrsup_proj[3][2]((qok2)))*F.gelu(self.qkrsup_proj[3][3]((qok3)))
        o3, vs3 = chunk_gla_v(
            qok3,
            ckw3.to(vi.dtype),
            v3,
            ck3,
            initial_state=vlistr[3],
            output_final_state=use_cache,
            scale=1
        )

        
        # qok=self.qkrsup_proj[0][0](qok)*(self.qkrsup_proj[0][1](qok1))*(self.qkrsup_proj[0][2](qok2))* (self.qkrsup_proj[0][3](qok3))
        # qok1=(self.qkrsup_proj[1][0](qok))*self.qkrsup_proj[1][1](qok1)*(self.qkrsup_proj[1][2](qok2))* (self.qkrsup_proj[1][3](qok3))
        # qok2=(self.qkrsup_proj[2][0](qok))*(self.qkrsup_proj[2][1](qok1))*self.qkrsup_proj[2][2](qok2)* (self.qkrsup_proj[2][3](qok3))
        # qok3=(self.qkrsup_proj[3][0](qok))*(self.qkrsup_proj[3][1](qok1))*(self.qkrsup_proj[3][2](qok2))*self.qkrsup_proj[3][3](qok3)
        
        # qok=self.qkrsup_proj[0][0]((qok))
        # qok1=F.gelu(self.qkrsup_proj[1][0]((qok)))*self.qkrsup_proj[1][1]((qok1))
        # qok2=F.gelu(self.qkrsup_proj[2][0]((qok)))*F.gelu(self.qkrsup_proj[2][1]((qok1)))*self.qkrsup_proj[2][2]((qok2))
        # qok3=F.gelu(self.qkrsup_proj[3][0]((qok)))*F.gelu(self.qkrsup_proj[3][1]((qok1)))*F.gelu(self.qkrsup_proj[3][2]((qok2)))*self.qkrsup_proj[3][3]((qok3))


        
        qoks=qok
        qoks1=qok1
        qoks2=qok2
        qoks3=qok3


        # qoksum=torch.logsumexp(qoks,dim=-1).detach()
        # qok1sum=torch.logsumexp(qoks1,dim=-1).detach()
        # qok2sum=torch.logsumexp(qoks2,dim=-1).detach()
        # qok3sum=torch.logsumexp(qoks3,dim=-1).detach()
        # flist.append(qoksum[...,None])
        # flist.append(qok1sum[...,None])
        # flist.append(qok2sum[...,None])
        # flist.append(qok3sum[...,None])


        # outweight = torch.cat(flist,dim=-1)
        # outweight = torch.logsumexp(outweight.detach(),dim=-1)[...,None]

        # o = o * (flist[0]-outweight).exp()
        # o1 = o1 * (flist[1]-outweight).exp()
        # o2 = o2 * (flist[2]-outweight).exp()
        # o3 = o3 * (flist[3]-outweight).exp()

        out = o + o1 + o2 + o3
        if use_cache:
            klistr[0]=(ks)
            vlistr[0]=(vs)
            klistr[1]=(ks1)
            vlistr[1]=(vs1)
            klistr[2]=(ks2)
            vlistr[2]=(vs2)
            klistr[3]=(ks3)
            vlistr[3]=(vs3)
            # cclistr[0]=(ccs)
            # cclistr[1]=(cc1s)
            # rlistr[0]=(rrs)
            # rlistr[1]=(rr1s)


        
        
        if use_cache:
            delatr[0]=(deltakv)
            # delatr[1]=(deltakv)
        # qi,ki,vi=self.posdeltaqkv[i](qi,ki,vi,None,mk,None,topq)
        if use_cache:    
            past_key_value_s=(klistr,vlistr,delatr,cclistr,rlistr)
            
 

        # out=o+o1

        return out, past_key_value_s
    

from fla.ops.linear_attn import chunk_linear_attn
class StableMultiCodebookRLA_halftriton_4levels_chunkLA(nn.Module):
    def __init__(self, input_dim, output_dim, center_len=[64,64,64], center_dim=[128,128,128], 
                 nheads=8, recurr=8, toplist=[2,2,64], mergep=16, num_groups=4, chunksize=512):
        super().__init__()
        self.dim = input_dim
        self.head_dim = input_dim
        self.chunksize = chunksize
        self.num_groups = num_groups
        
        # 梯度稳定参数
        self.eps = 1e-8
        self.max_grad_val = 10.0
        self.clamp_value = 64.0
        
        self.scale = self.head_dim ** 0.5
        
        # 初始化参数
        self.center = nn.ParameterList()
        self.centerv = nn.ParameterList()
        self.centerv2 = nn.ParameterList()
        self.centerc = nn.ParameterList()
        self.centerc2 = nn.ParameterList()
        self.centerc3 = nn.ParameterList()
        self.codeup_proj = nn.ModuleList()
        self.qcodeup_proj = nn.ModuleList()
        self.kcodeup_proj = nn.ModuleList()
        self.ccup_proj = nn.ModuleList()
        self.qokrup_proj = nn.ModuleList()
        self.qksup_proj = nn.ModuleList()
        self.qksup_projf = nn.ModuleList()
        self.qkrsup_proj = nn.ModuleList()
        center_len[0]=128
        center_len[0]=256
        center_len[0]=64
        requires_grad = True
        self.qksigmoid_proj=nn.Linear(center_len[0], center_len[0], bias=True)
        for i in range(len(center_len)):
            self.qkrsup_proj.append(nn.ModuleList())
            
            # 使用 Xavier 初始化代替随机初始化
            center_init = torch.empty(1, nheads, center_len[i], center_dim[i])
            nn.init.xavier_uniform_(center_init, gain=1.0)
            self.center.append(nn.Parameter(center_init.to(torch.bfloat16), requires_grad=requires_grad))
            
            centerv_init = torch.empty(1, nheads, center_dim[i], center_dim[i])
            nn.init.xavier_uniform_(centerv_init, gain=1.0)
            self.centerv.append(nn.Parameter(centerv_init.to(torch.bfloat16), requires_grad=requires_grad))
            centerv_init2 = torch.empty(1, nheads, center_dim[i], center_dim[i])
            nn.init.xavier_uniform_(centerv_init2, gain=1.0)
            self.centerv2.append(nn.Parameter(centerv_init2.to(torch.bfloat16), requires_grad=requires_grad))
            if i == 3:
                centerv_initc = torch.empty(1, nheads, center_len[i], center_dim[i])
            else:
                centerv_initc = torch.empty(1, nheads, center_len[i], center_len[i])
            nn.init.xavier_uniform_(centerv_initc, gain=1.0)
            self.centerc.append(nn.Parameter(centerv_initc.to(torch.bfloat16), requires_grad=requires_grad))
            centerv_initc2 = torch.empty(1, nheads, center_len[i], center_len[i])
            nn.init.xavier_uniform_(centerv_initc2, gain=1.0)
            self.centerc2.append(nn.Parameter(centerv_initc2.to(torch.bfloat16), requires_grad=requires_grad))
            centerv_initc3 = torch.empty(1, nheads, center_len[i], center_dim[i])
            nn.init.xavier_uniform_(centerv_initc3, gain=1.0)
            self.centerc3.append(nn.Parameter(centerv_initc3.to(torch.bfloat16), requires_grad=requires_grad))
            
            self.qcodeup_proj.append(nn.Linear(center_dim[i], center_len[i], bias=True))
            linear_layerqk = nn.Linear(center_len[i], center_len[i], bias=False)
            # nn.init.uniform_(linear_layerqk.weight, a=1/(center_len[i]**2), b=1/(center_len[i]))
            nn.init.xavier_uniform_(linear_layerqk.weight, gain=0.1)
            # nn.init.zeros_(linear_layerqk.weight)+1/(center_len[i])
            if linear_layerqk.bias is not None:
                nn.init.zeros_(linear_layerqk.bias)
            self.qksup_proj.append(nn.Linear(center_len[i], center_len[i], bias=True))
            self.qksup_projf.append(nn.Linear(center_len[i], center_len[i], bias=True))
            
            # 初始化线性层
            for j in range(len(center_len)):
                linear_layer = nn.Linear(center_len[i], center_len[j], bias=True)
                nn.init.xavier_uniform_(linear_layer.weight, gain=1.0)
                if linear_layer.bias is not None:
                    nn.init.zeros_(linear_layer.bias)
                self.qkrsup_proj[i].append(linear_layer)
        
        self.memsize = center_len
        self.center_len = center_len
        self.center_dim = center_dim
        
        # 使用更稳定的参数
        self.tau1 = 1.0
        self.tau2 = 1 / math.sqrt(self.head_dim)
        
        # 梯度裁剪阈值
        self.grad_clip_norm = 1.0
        
        self.initt = 0
        self.recurr = recurr
        self.topk = toplist
        self.mergep = mergep
        
        # 添加更多的归一化层
        self.norm_q = nn.LayerNorm(self.head_dim)
        self.norm_k = nn.LayerNorm(self.head_dim)
        self.norm_v = nn.LayerNorm(self.head_dim)
        self.norm_out = nn.LayerNorm(self.head_dim)
        
        self.NormL = nn.LayerNorm(center_dim[0])
        self.chunk_size = self.center_len[0]
        self.causal = True
        
        # 使用更保守的缩放因子
        self.chunk_scales = 1 / math.sqrt(self.head_dim)
        
        # 添加梯度监控
        self.register_buffer('grad_norm_history', torch.zeros(100))
        self.register_buffer('grad_norm_idx', torch.zeros(1, dtype=torch.long))
        
        print("StableMulticodebookR_RLA initialized with stability improvements")
    
    def forward(self, Q, k_pos, V, K, seg_len=16,
                use_cache=False,
                past_key_value_s=None):
        
        b, H, L, _ = Q.shape
        c = self.chunk_size
        batch_size, n_heads, seq_len, d_k = K.shape
        
        # attn_scores_gate, Cluster_cumsum = self._KV_clusteringz(K)
        mc0 = repeat(self.centerc[3], '1 h n d -> b h n d', b=b, h=n_heads)
        mc = repeat(self.centerc[0], '1 h n d -> b h n d', b=b, h=n_heads)
        mc1 = repeat(self.centerc[1], '1 h n d -> b h n d', b=b, h=n_heads)
        mc2 = repeat(self.centerc[2], '1 h n d -> b h n d', b=b, h=n_heads)
        mv = repeat(self.centerv[0], '1 h n d -> b h n d', b=b, h=n_heads)
        mv1 = repeat(self.centerv[1], '1 h n d -> b h n d', b=b, h=n_heads)
        mv2 = repeat(self.centerv[2], '1 h n d -> b h n d', b=b, h=n_heads)
        
        m2c0 = repeat(self.centerc2[3], '1 h n d -> b h n d', b=b, h=n_heads)
        m2c = repeat(self.centerc2[0], '1 h n d -> b h n d', b=b, h=n_heads)
        m2c1 = repeat(self.centerc2[1], '1 h n d -> b h n d', b=b, h=n_heads)
        m2c2 = repeat(self.centerc2[2], '1 h n d -> b h n d', b=b, h=n_heads)
        m2v = repeat(self.centerv2[0], '1 h n d -> b h n d', b=b, h=n_heads)
        m2v1 = repeat(self.centerv2[1], '1 h n d -> b h n d', b=b, h=n_heads)
        m2v2 = repeat(self.centerv2[2], '1 h n d -> b h n d', b=b, h=n_heads)
        
        m3c0 = repeat(self.centerc3[3], '1 h n d -> b h n d', b=b, h=n_heads)
        m3c = repeat(self.centerc3[0], '1 h n d -> b h n d', b=b, h=n_heads)
        m3c1 = repeat(self.centerc3[1], '1 h n d -> b h n d', b=b, h=n_heads)
        m3c2 = repeat(self.centerc3[2], '1 h n d -> b h n d', b=b, h=n_heads)
        # attn_scores_gate, Cluster_cumsum,_ = chunk_kvcluster_fwd_h_3_simple(V.detach(),chunk_size=64)
        K0=(F.relu(K@(mc0).transpose(-1,-2)))@(m2c0).transpose(-1,-2)
        attn_scores_gate,_ = chunk_linear_attn(K0.transpose(1,2),K0.transpose(1,2),K0.transpose(1,2),normalize=False)
        # attn_scores_gate = attn_scores_gate.transpose(1,2).detach()
        attn_scores_gate = F.normalize(attn_scores_gate.transpose(1,2),p=1,dim=-1).detach()
        
        K1=(F.relu(K0@(mc).transpose(-1,-2))+K0)@(m2c).transpose(-1,-2)
        V1=(F.relu(V@(mv).transpose(-1,-2))+V)@(m2v).transpose(-1,-2)
        # attn_scores_gate1, Cluster_cumsum1,_ = chunk_kvcluster_fwd_h_3_simple(V1,chunk_size=64)
        attn_scores_gate1,_ = chunk_linear_attn(K1.transpose(1,2),K1.transpose(1,2),K1.transpose(1,2),normalize=False)
        # attn_scores_gate1 = attn_scores_gate1.transpose(1,2).detach()
        attn_scores_gate1 = F.normalize(attn_scores_gate1.transpose(1,2),p=1,dim=-1).detach()
        
        K2=(F.relu(K1@(mc1).transpose(-1,-2))+K1)@(m2c1).transpose(-1,-2)
        V2=(F.relu(V1@(mv1).transpose(-1,-2))+V1)@(m2v1).transpose(-1,-2)
        # attn_scores_gate2, Cluster_cumsum2,_ = chunk_kvcluster_fwd_h_3_simple(V2,chunk_size=64)
        attn_scores_gate2,_ = chunk_linear_attn(K2.transpose(1,2),K2.transpose(1,2),K2.transpose(1,2),normalize=False)
        # attn_scores_gate2 = attn_scores_gate2.transpose(1,2).detach()
        attn_scores_gate2 = F.normalize(attn_scores_gate2.transpose(1,2),p=1,dim=-1).detach()
        
        K3=(F.relu(K2@(mc2).transpose(-1,-2))+K2)@(m2c2).transpose(-1,-2)
        V3=(F.relu(V2@(mv2).transpose(-1,-2))+V2)@(m2v2).transpose(-1,-2)
        # attn_scores_gate3, Cluster_cumsum3,_ = chunk_kvcluster_fwd_h_3_simple(V3,chunk_size=64)
        attn_scores_gate3,_ = chunk_linear_attn(K3.transpose(1,2),K3.transpose(1,2),K3.transpose(1,2),normalize=False)
        attn_scores_gate3 = F.normalize(attn_scores_gate3.transpose(1,2),p=1,dim=-1).detach()
        # attn_scores_gate, Cluster_cumsum = self._KV_clustering_argmax(K)

        mk = repeat(self.center[0], '1 h n d -> b h n d', b=b, h=n_heads)
        mk1 = repeat(self.center[1], '1 h n d -> b h n d', b=b, h=n_heads)
        mk2 = repeat(self.center[2], '1 h n d -> b h n d', b=b, h=n_heads)
        mk3 = repeat(self.center[3], '1 h n d -> b h n d', b=b, h=n_heads)
        ck=F.logsigmoid(mk@(V).transpose(-1,-2)).transpose(-1,-2)/64
        ck1=F.logsigmoid(mk1@(V1).transpose(-1,-2)).transpose(-1,-2)/64
        ck2=F.logsigmoid(mk2@(V2).transpose(-1,-2)).transpose(-1,-2)/64
        ck3=F.logsigmoid(mk3@(V3).transpose(-1,-2)).transpose(-1,-2)/64
        g=ck
        # Cluster_cumsum = repeat(Cluster_cumsum[:,:,None], 'b h 1 n d -> b (h r) n d', b=b, h=n_heads, r=Q.shape[1]//n_heads)
        # Cluster_cumsum1 = repeat(Cluster_cumsum1[:,:,None], 'b h 1 n d -> b (h r) n d', b=b, h=n_heads, r=Q.shape[1]//n_heads)
        # Cluster_cumsum2 = repeat(Cluster_cumsum2[:,:,None], 'b h 1 n d -> b (h r) n d', b=b, h=n_heads, r=Q.shape[1]//n_heads)
        # Cluster_cumsum3 = repeat(Cluster_cumsum3[:,:,None], 'b h 1 n d -> b (h r) n d', b=b, h=n_heads, r=Q.shape[1]//n_heads)
        # g=torch.zeros_like(attn_scores_gate,device=K.device,dtype=K.dtype)
        # print(attn_scores_gate.shape,attn_scores_gate1.shape,attn_scores_gate2.shape,attn_scores_gate3.shape,)
        K1=K1@m3c
        K2=K2@m3c1
        K3=K3@m3c2
        attn_scores,_ = chunk_gla_transpose(Q, K, attn_scores_gate, g=ck)
        attn_scores1,_ = chunk_gla_transpose(Q, K1, attn_scores_gate1, g=ck1)
        attn_scores2,_ = chunk_gla_transpose(Q, K2, attn_scores_gate2, g=ck2)
        attn_scores3,_ = chunk_gla_transpose(Q, K3, attn_scores_gate3, g=ck3)
        
        
        # attn_scores = F.sigmoid(attn_scores) * Cluster_cumsum.to(attn_scores.dtype)
        # attn_scores = F.softmax(attn_scores,dim=-1) * Cluster_cumsum.to(attn_scores.dtype)
        attn_scores = F.softmax(attn_scores,dim=-1)
        attn_scores = self.qksup_proj[0](attn_scores)
        # attn_scores = F.normalize(attn_scores,dim=-1,p=1)
        # attn_scores1 = F.softmax(attn_scores1,dim=-1) * Cluster_cumsum1.to(attn_scores.dtype)
        attn_scores1 = F.softmax(attn_scores1,dim=-1)
        attn_scores1 = self.qksup_proj[1](attn_scores1)
        
        # attn_scores2 = F.softmax(attn_scores2,dim=-1) * Cluster_cumsum2.to(attn_scores.dtype)
        attn_scores2 = F.softmax(attn_scores2,dim=-1)
        attn_scores2 = self.qksup_proj[2](attn_scores2)
        
        # attn_scores3 = F.softmax(attn_scores3,dim=-1) * Cluster_cumsum3.to(attn_scores.dtype)
        attn_scores3 = F.softmax(attn_scores3,dim=-1)
        attn_scores3 = self.qksup_proj[3](attn_scores3)
        
        attn_scores=self.qkrsup_proj[0][0]((attn_scores))
        attn_scores1=F.gelu(self.qkrsup_proj[1][0]((attn_scores)))*self.qkrsup_proj[1][1]((attn_scores1))
        attn_scores2=F.gelu(self.qkrsup_proj[2][0]((attn_scores)))*F.gelu(self.qkrsup_proj[2][1]((attn_scores1)))*self.qkrsup_proj[2][2]((attn_scores2))
        attn_scores3=F.gelu(self.qkrsup_proj[3][0]((attn_scores)))*F.gelu(self.qkrsup_proj[3][1]((attn_scores1)))*F.gelu(self.qkrsup_proj[3][2]((attn_scores2)))*self.qkrsup_proj[3][3]((attn_scores3))
        
        # attn_scores = F.normalize(attn_scores,p=1,dim=-1)
        # attn_scores1 = F.normalize(attn_scores1,p=1,dim=-1)
        # attn_scores2 = F.normalize(attn_scores2,p=1,dim=-1)
        # attn_scores3 = F.normalize(attn_scores3,p=1,dim=-1)
        
        Out,_ = chunk_gla_v(attn_scores, attn_scores_gate, V, g=ck, scale=1.0)
        Out1,_ = chunk_gla_v(attn_scores1, attn_scores_gate1, V1, g=ck1, scale=1.0)
        Out2,_ = chunk_gla_v(attn_scores2, attn_scores_gate2, V2, g=ck2, scale=1.0)
        Out3,_ = chunk_gla_v(attn_scores3, attn_scores_gate3, V3, g=ck3, scale=1.0)
        # 对输出进行归一化

        # Out = rearrange(Out,'b n h d -> b h n d')
        Out = Out + Out1 + Out2 + Out3
        
        return Out, past_key_value_s

class MulticodebookR_RLA_noflashcluster_relationXindependent_Z_nometala3_softmax(nn.Module):
    def __init__(self, input_dim, output_dim, center_len=[64,64,64], center_dim=[128,128,128], nheads=8, recurr=8, toplist=[2,2,64], mergep=16, num_groups=4, chunksize=512):
        super().__init__()
        # self.seq_len = seq_len
        self.dim = input_dim
        # self.head_dim = input_dim//nheads
        self.head_dim = input_dim
        self.chunksize=chunksize
        
        self.scale=self.head_dim**0.5
        
        # self.kanc=Mlp1(output_dim, output_dim, hidden_dim)
        self.center=nn.ModuleList()
        self.center=nn.ParameterList()
        self.codeup_proj=nn.ModuleList()
        self.qcodeup_proj=nn.ModuleList()
        self.kcodeup_proj=nn.ModuleList()
        self.ccup_proj=nn.ModuleList()
        self.qokrup_proj=nn.ModuleList()
        self.qksup_proj=nn.ModuleList()
        self.qkrsup_proj=nn.ModuleList()
        self.kvupdim=nn.ModuleList()
        self.posdelta=nn.ModuleList()
        self.posdeltaqkv=nn.ModuleList()
        self.realted_book_proj=nn.ModuleList()
        self.memmap=[]
        self.K_Mem=[]
        self.V_Mem=[]
        self.Slsek=[]
        self.Slsev=[]
        requires_grad=True
        self.decay_scale=16

        for i in range(len(center_len)):
            self.qkrsup_proj.append(nn.ModuleList())
            self.center.append(nn.Parameter(torch.rand(1,nheads,center_len[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad))
            # self.center.append(nn.Parameter(torch.rand(1,nheads,center_len[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad))
            # self.qcodeup_proj.append(nn.Linear(center_dim[i], center_len[i], bias=True))
            self.qksup_proj.append(nn.Linear(center_len[i], center_len[i], bias=True))
            # if i<len(center_len)-1:
            for j in range(len(center_len)):
                self.qkrsup_proj[i].append(nn.Linear(center_len[i], center_len[j], bias=True))
            # self.center.append(Codebook_MultiH_KV(center_len[i],center_dim[i],center_dim[i],nheads))
            # nn.Parameter(torch.rand(1,nheads,center_len[i], center_dim[i]).to(torch.bfloat16),requires_grad=requires_grad)

        
        self.coords=[]
        self.memsize=center_len
        self.center_len=center_len
        self.center_dim=center_dim
        

        self.initt=0
        self.recurr=recurr
        self.topk=toplist
        self.mergep=mergep
        self.NormL=nn.LayerNorm(center_dim[0])
        # self.multi_proj=nn.Linear(sum(center_dim),center_dim[0])
        print("MulticodebookR_RLA")
        

    
        
    def forward(self, q, k_pos, v, k, seg_len=16,
                use_cache = False,
                past_key_value_s = None,
                # past_key_values: Optional[Cache] = None,
                ):


        use_cache = False
        b,h,n,d=k.shape


        ki=k
        # k = k_pos
        vi=v
        qi=q
        out=[]
        outk=[]
        outv=[]
        topq=None
        
        klistr=[]
        vlistr=[]
        delatr=[]
        cclistr=[]
        rlistr=[]
        for i in range(0,len(self.center_len)):
            klistr.append(None)
            vlistr.append(None)
            delatr.append(None)
            cclistr.append(None)
            rlistr.append(None)
            
        flist=[]
        slist=[]
        chdy=0
        b,h,n,d=ki.shape
        if past_key_value_s is not None:
            klistr,vlistr,delatr,cclistr,rlistr=past_key_value_s[0],past_key_value_s[1],past_key_value_s[2],past_key_value_s[3],past_key_value_s[4]
              

        mk = repeat(self.center[0], '1 h n d -> b h n d', b=b, h=h)
        mk1 = repeat(self.center[1], '1 h n d -> b h n d', b=b, h=h)
        mk2 = repeat(self.center[2], '1 h n d -> b h n d', b=b, h=h)
        mk3 = repeat(self.center[3], '1 h n d -> b h n d', b=b, h=h)
        # mk = repeat(self.center[0], '1 h n d -> b h n d', b=b, h=h)
        # mk1 = repeat(self.center[1], '1 h n d -> b h n d', b=b, h=h)
        # mk2 = repeat(self.center[2], '1 h n d -> b h n d', b=b, h=h)
        # mk3 = repeat(self.center[3], '1 h n d -> b h n d', b=b, h=h)
        # softmax_scale=4.0
        # mk=flash_attn_func(mk.transpose(1,2), k.transpose(1,2), k.transpose(1,2),causal=False, softmax_scale=softmax_scale).transpose(1,2)
        # mk1=flash_attn_func(mk1.transpose(1,2), k.transpose(1,2), k.transpose(1,2),causal=False, softmax_scale=softmax_scale).transpose(1,2)
        # mk2=flash_attn_func(mk2.transpose(1,2), k.transpose(1,2), k.transpose(1,2),causal=False, softmax_scale=softmax_scale).transpose(1,2)
        # mk3=flash_attn_func(mk3.transpose(1,2), k.transpose(1,2), k.transpose(1,2),causal=False, softmax_scale=softmax_scale).transpose(1,2)
        # k_mean=torch.mean(rearrange(k, 'b h (c m) d -> b h c m d',c=self.center_len[0]),dim=-2)
        # k1_mean=torch.mean(rearrange(k, 'b h (c m) d -> b h c m d',c=self.center_len[1]),dim=-2)
        # k2_mean=torch.mean(rearrange(k, 'b h (c m) d -> b h c m d',c=self.center_len[2]),dim=-2)
        # k3_mean=torch.mean(rearrange(k, 'b h (c m) d -> b h c m d',c=self.center_len[3]),dim=-2)
        # mk = k_mean @ mk
        # mk1 = k1_mean @ mk1
        # mk2 = k2_mean @ mk2
        # mk3 = k3_mean @ mk3


        ck=F.logsigmoid(mk@(k).transpose(-1,-2)).transpose(-1,-2)/(self.decay_scale)
        ck1=F.logsigmoid(mk1@(k).transpose(-1,-2)).transpose(-1,-2)/self.decay_scale
        ck2=F.logsigmoid(mk2@(k).transpose(-1,-2)).transpose(-1,-2)/self.decay_scale
        ck3=F.logsigmoid(mk3@(k).transpose(-1,-2)).transpose(-1,-2)/self.decay_scale
        
        # ck=F.logsigmoid(mk@(k).transpose(-1,-2)).transpose(-1,-2)/(self.decay_scale*8)
        # ck1=F.logsigmoid(mk1@(k).transpose(-1,-2)).transpose(-1,-2)/(self.decay_scale*4)
        # ck2=F.logsigmoid(mk2@(k).transpose(-1,-2)).transpose(-1,-2)/(self.decay_scale*2)
        # ck3=F.logsigmoid(mk3@(k).transpose(-1,-2)).transpose(-1,-2)/self.decay_scale

        ckw=((1-ck.float().exp())).to(vi.dtype)
        ckw1=((1-ck1.float().exp())).to(vi.dtype)
        ckw2=((1-ck2.float().exp())).to(vi.dtype)
        ckw3=((1-ck3.float().exp())).to(vi.dtype)
        
        ok, ks = chunk_gla_transpose(q, k, ckw, ck, initial_state=klistr[0], output_final_state=use_cache)
        ok1, ks1 = chunk_gla_transpose(q, k, ckw1, ck1, initial_state=klistr[1], output_final_state=use_cache)
        ok2, ks2 = chunk_gla_transpose(q, k, ckw2, ck2, initial_state=klistr[2], output_final_state=use_cache)
        ok3, ks3 = chunk_gla_transpose(q, k, ckw3, ck3, initial_state=klistr[3], output_final_state=use_cache)
        
        # ok3 = ok3 + torch.max(ok,dim=-1,keepdim=True)[0] + torch.max(ok1,dim=-1,keepdim=True)[0] + torch.max(ok2,dim=-1,keepdim=True)[0]
        # ok2 = ok2 + torch.max(ok,dim=-1,keepdim=True)[0] + torch.max(ok1,dim=-1,keepdim=True)[0]
        # ok1 = ok1 + torch.max(ok,dim=-1,keepdim=True)[0]
        # ok = ok
        
        # kvd,deltakv=chunk_gla_v(F.softmax(self.kcodeup_proj[0](ki),dim=-1), ckw, (torch.cat((k, v), dim=-1)), (ck), initial_state=delatr[0], output_final_state=use_cache)
        
        # ok=self.qkrsup_proj[0][0](F.sigmoid(ok))
        # ok1=(self.qkrsup_proj[1][0](F.sigmoid(ok@(F.relu(ok).transpose(-1,-2)@F.relu(ok1)))))+self.qkrsup_proj[1][1](ok1)
        # ok2=(self.qkrsup_proj[2][0](F.sigmoid(ok@(F.relu(ok).transpose(-1,-2)@F.relu(ok2)))))+(self.qkrsup_proj[2][1](F.sigmoid(ok1@(F.relu(ok1).transpose(-1,-2)@F.relu(ok2)))))+self.qkrsup_proj[2][2](ok2)
        # ok3=(self.qkrsup_proj[3][0](F.sigmoid(ok@(F.relu(ok).transpose(-1,-2)@F.relu(ok3)))))+(self.qkrsup_proj[3][1](F.sigmoid(ok1@(F.relu(ok1).transpose(-1,-2)@F.relu(ok3)))))+(self.qkrsup_proj[3][2](F.sigmoid(ok2@(F.relu(ok2).transpose(-1,-2)@F.relu(ok3)))))+self.qkrsup_proj[3][3](ok3)
        # ok3=(self.qkrsup_proj[3][0]((ok)))+(self.qkrsup_proj[3][1](ok1))+(self.qkrsup_proj[3][2](ok2))*self.qkrsup_proj[3][3](ok3)
        
        # # bader than qok
        # ok=self.qkrsup_proj[0][0](F.sigmoid(ok))
        # ok1=(self.qkrsup_proj[1][0](F.sigmoid(ok)))+self.qkrsup_proj[1][1](ok1)
        # ok2=(self.qkrsup_proj[2][0](F.sigmoid(ok)))+(self.qkrsup_proj[2][1](F.sigmoid(ok1)))+self.qkrsup_proj[2][2](ok2)
        # ok3=(self.qkrsup_proj[3][0](F.sigmoid(ok)))+(self.qkrsup_proj[3][1](F.sigmoid(ok1)))+(self.qkrsup_proj[3][2](F.sigmoid(ok2)))+self.qkrsup_proj[3][3](ok3)

        qok=F.softmax(ok,dim=-1)
        qok=self.qksup_proj[0](qok)
        qok1=F.softmax(ok1,dim=-1)
        qok1=self.qksup_proj[1](qok1)
        # qok1=qok1*(self.qkrsup_proj[0](qok)+1)
        qok2=F.softmax(ok2,dim=-1)
        qok2=self.qksup_proj[2](qok2)
        # qok2=qok2*(self.qkrsup_proj[1](qok1)+1)
        qok3=F.softmax(ok3,dim=-1)
        qok3=self.qksup_proj[3](qok3)
        # qok=self.qkrsup_proj[0][0](qok)*(self.qkrsup_proj[0][1](qok1))*(self.qkrsup_proj[0][2](qok2))* (self.qkrsup_proj[0][3](qok3))
        # qok1=(self.qkrsup_proj[1][0](qok))*self.qkrsup_proj[1][1](qok1)*(self.qkrsup_proj[1][2](qok2))* (self.qkrsup_proj[1][3](qok3))
        # qok2=(self.qkrsup_proj[2][0](qok))*(self.qkrsup_proj[2][1](qok1))*self.qkrsup_proj[2][2](qok2)* (self.qkrsup_proj[2][3](qok3))
        # qok3=(self.qkrsup_proj[3][0](qok))*(self.qkrsup_proj[3][1](qok1))*(self.qkrsup_proj[3][2](qok2))*self.qkrsup_proj[3][3](qok3)
        
        qok=self.qkrsup_proj[0][0]((qok))
        qok1=F.gelu(self.qkrsup_proj[1][0]((qok)))*self.qkrsup_proj[1][1]((qok1))
        qok2=F.gelu(self.qkrsup_proj[2][0]((qok)))*F.gelu(self.qkrsup_proj[2][1]((qok1)))*self.qkrsup_proj[2][2]((qok2))
        qok3=F.gelu(self.qkrsup_proj[3][0]((qok)))*F.gelu(self.qkrsup_proj[3][1]((qok1)))*F.gelu(self.qkrsup_proj[3][2]((qok2)))*self.qkrsup_proj[3][3]((qok3))
        # qok3=qok3*(self.qkrsup_proj[2](qok2)+1)
        # qok2=qok2*(self.qkrsup_proj[1](qok1)+1)
        # qok1=qok1*(self.qkrsup_proj[0](qok)+1)

        
        qoks=qok
        qoks1=qok1
        qoks2=qok2
        qoks3=qok3
        
        # qoks=F.normalize(qok,p=1,dim=-1)
        # qoks1=F.normalize(qok1,p=1,dim=-1)
        # qoks2=F.normalize(qok2,p=1,dim=-1)
        # qoks3=F.normalize(qok3,p=1,dim=-1)


        qoksum=torch.logsumexp(qoks,dim=-1).detach()
        qok1sum=torch.logsumexp(qoks1,dim=-1).detach()
        qok2sum=torch.logsumexp(qoks2,dim=-1).detach()
        qok3sum=torch.logsumexp(qoks3,dim=-1).detach()
        flist.append(qoksum[...,None])
        flist.append(qok1sum[...,None])
        flist.append(qok2sum[...,None])
        flist.append(qok3sum[...,None])

        o, vs = chunk_gla_v(
            qoks,
            ckw.to(vi.dtype),
            v,
            ck,
            initial_state=vlistr[0],
            output_final_state=use_cache,
            scale=1
        )

        o1, vs1 = chunk_gla_v(
            qoks1,
            ckw1.to(vi.dtype),
            v,
            ck1,
            initial_state=vlistr[1],
            output_final_state=use_cache,
            scale=1
        )
        
        o2, vs2 = chunk_gla_v(
            qoks2,
            ckw2.to(vi.dtype),
            v,
            ck2,
            initial_state=vlistr[2],
            output_final_state=use_cache,
            scale=1
        )
        
        o3, vs3 = chunk_gla_v(
            qoks3,
            ckw3.to(vi.dtype),
            v,
            ck3,
            initial_state=vlistr[3],
            output_final_state=use_cache,
            scale=1
        )

        outweight = torch.cat(flist,dim=-1)
        outweight = torch.logsumexp(outweight.detach(),dim=-1)[...,None]

        o = o * (flist[0]-outweight).exp()
        o1 = o1 * (flist[1]-outweight).exp()
        o2 = o2 * (flist[2]-outweight).exp()
        o3 = o3 * (flist[3]-outweight).exp()

        out = o + o1 + o2 + o3
        if use_cache:
            klistr[0]=(ks)
            vlistr[0]=(vs)
            klistr[1]=(ks1)
            vlistr[1]=(vs1)
            klistr[2]=(ks2)
            vlistr[2]=(vs2)
            klistr[3]=(ks3)
            vlistr[3]=(vs3)
            # cclistr[0]=(ccs)
            # cclistr[1]=(cc1s)
            # rlistr[0]=(rrs)
            # rlistr[1]=(rr1s)


        
        
        if use_cache:
            delatr[0]=(deltakv)
            # delatr[1]=(deltakv)
        # qi,ki,vi=self.posdeltaqkv[i](qi,ki,vi,None,mk,None,topq)
        if use_cache:    
            past_key_value_s=(klistr,vlistr,delatr,cclistr,rlistr)
            
 

        # out=o+o1

        return out, past_key_value_s
def pad_to_multiple_t(tensor, multiple, dim=-1, value=0):
    seqlen = tensor.shape[dim]
    m = seqlen / multiple
    if m.is_integer():
        return False, tensor
    remainder = math.ceil(m) * multiple - seqlen
    pad_offset = (0,) * (-1 - dim) * 2
    return True, F.pad(tensor, (*pad_offset, remainder, 0), value = value)
def extract_unique_elements(selectm, k):
    # 获取每个张量最后一维的unique元素
    # sorted_elements, _ = torch.sort(selectm, dim=-1)
    sorted_elements, sorted_indx = torch.sort(selectm, dim=-1)
    m=torch.max(sorted_indx)
    # print(sorted_indx.shape)
    # m=torch.max(sorted_indx, dim=-1)[0]
    # sorted_elements=torch.cat((sorted_elements,torch.zeros_like(sorted_elements[...,-1])[...,None]))
    sorted_elements2=torch.cat(((sorted_elements[...,-1])[...,None],sorted_elements),dim=-1)
    mask=torch.where(sorted_elements2[...,:-1]==sorted_elements2[...,1:])
    # sorted_elements[mask]=m
    sorted_indx[mask]=m
    # print(sorted_elements.shape)
    unique_elements, _ = torch.sort(sorted_indx, dim=-1)
    # unique_elements = torch.unique_consecutive(sorted_elements, dim=-1)
    # unique_elements,return_counts = torch.unique_consecutive(sorted_elements, dim=-1,return_counts=True)
    # print(unique_elements.shape)
    # print(sorted_elements.shape)
    # # unique_elements, inverse_indices,return_counts = torch.unique(selectm, dim=-1, return_inverse=True,return_counts=True,sorted=True)

    # # 对unique元素按值排序
    # # sorted_elements, _ = torch.sort(unique_elements, dim=-1)

    # # 提取每个张量最后一维的前k个元素
    # topk_elements = return_counts[..., :k]
    # result_tensor = torch.gather(sorted_elements, 0, topk_elements)
    topk_elements = unique_elements[..., :k]
    result_tensor = torch.gather(selectm, -1, topk_elements)


    return result_tensor
def Select_KV_C_mixc_patchsize_dflashattn_mergems(self,shape,global_tokenq,q_mask,kv,topklist,patchsizelist,seg_len=2048,w=16,start=None,mergep=4):

    b,h,n,s,d=shape
    backward=1
    topk=topklist[0]
    patchsize=patchsizelist[0]
    topsum=int(torch.sum(torch.tensor(topklist)*torch.tensor(patchsizelist)//patchsize))

    (_, kv) = pad_to_multiple_t(kv, patchsizelist[-1]*mergep, dim = -2)
    # (_, q) = pad_to_multiple_t(q, patchsize, dim = -2)
    # kvm=rearrange(kv[...,:d], 'b h (n p) d -> b h n p d', p=patchsize)
    # global_tokenkvm=torch.mean(kvm,dim=-2)


    # selq=rearrange(q, 'b h (n p) d -> b h n p d', p=patchsize)
    # selq=torch.mean(selq,dim=-2)
    selq=global_tokenq
    selk=rearrange(kv[...,:d], 'b h (n p) d -> b h n p d', p=patchsize)
    selk=torch.mean(selk,dim=-2)
    masksel=torch.tril(torch.ones((selq.shape[-2],selk.shape[-2]),dtype=selk.dtype,device=selk.device),diagonal=topsum-mergep).bool()
    # masksel=torch.tril(torch.ones((selq.shape[-2],selk.shape[-2]),dtype=selk.dtype,device=selk.device),diagonal=selk.shape[-2]-selq.shape[-2]-mergep).bool()
    # masksel=torch.tril(torch.ones((selq.shape[-2],selk.shape[-2]),dtype=selk.dtype,device=selk.device),diagonal=topklist-mergep).bool()
    # masksel=torch.tril(torch.ones((selq.shape[-2],selk.shape[-2]),dtype=selk.dtype,device=selk.device),diagonal=topklist-1).bool()

    # global_tokenkvm=torch.cat((global_tokenkvm,offmask),dim=-1)
    dots=selq@selk.transpose(-1,-2)
    min_value=-torch.finfo(selk.dtype).max
    dots.masked_fill_(~masksel, min_value)
    # print(dots.shape)
    # print(topklist)
    selectm = torch.topk(dots,k=int(topsum-mergep),dim=-1)[-1]
    # print(selectm[0,0,:mergep,:4*mergep])
    selectm = rearrange(selectm, 'b h (n m) t -> b h n t m', m=mergep)
    # print(selectm[0,0,:mergep,:4*mergep])
    selectm = rearrange(selectm, 'b h n t m -> b h n (t m)', m=mergep)
    # print(selectm[0,0,:mergep,:4*mergep])
    selectt = extract_unique_elements(selectm=selectm,k=topsum-mergep)
    # print(selectm[0,0,:mergep,:4*mergep])
    
    if start is not None:
        selt=torch.arange(start,selk.shape[-2],dtype=selectm.dtype,device=selectm.device)
    else:
        selt=torch.arange(selk.shape[-2]-selq.shape[-2],selk.shape[-2],1,dtype=selectm.dtype,device=selectm.device)
        # selt=torch.arange(selk.shape[-2]-selq.shape[-2],selk.shape[-2],device='cuda',dtype=torch.int)

    # print(selt)
    # selt= repeat(selt[None,None,:], '1 1 nk -> b h nk', b=b,h=h)[...,None]
    selectm=selectt[...,:topklist[0]-mergep]
    selt= repeat(selt[None,None,:], '1 1 (nk m)-> b h nk m', b=b,h=h,m=mergep)
    # selectm = torch.topk(dots,k=int(topklist-1),dim=-1)[-1]
    # print(selectm.shape)
    # print(selt.shape)
    selectm =torch.cat((selectm,selt),dim=-1)
    # print(selectm.shape)
    # print(selectm)
    klist=[]
    vlist=[]
    global_tokenkvm=rearrange(kv, 'b h (n p) d -> b h n (p d)', p=patchsize)
    nk=global_tokenkvm.shape[-2]
    # n1=global_tokenkvm.shape[2]
    offm=torch.arange(0,b*h*nk,nk,device=selectm.device,dtype=selectm.dtype)
    # offm=torch.arange(0,b*nk*num_heads,nk,device='cuda',dtype=torch.int)
    n=selq.shape[-2]//mergep
    # print(n)
    offm= repeat(offm[:,None], 'd 1 -> (d b)', b = n*topklist[0])
    # print("offm",offm.shape)
    # print("selectm",selectm.shape)

    kvm=torch.index_select(global_tokenkvm.reshape(-1,global_tokenkvm.shape[-1]),dim=0,index=selectm.reshape(-1)+offm)

    # kvm = rearrange(kvm, '(b h n ki) d -> b h n (ki) d',ki=topklist,b=b,h=h)
    kvm0 = rearrange(kvm, '(b h n ki) (p d) -> b h n (ki p) d',ki=topklist[0],b=b,h=h,p=patchsize)
    # klist.append(kvm[...,:d])
    # vlist.append(kvm[...,d:])
    # km=kvm[...,:d]
    # # maskm=kvm[...,-1]
    # vm = kvm[...,d:]
    end=topklist[0]
    for i in range(1,len(topklist)):
        start=end
        end=start+topklist[i]*patchsizelist[i]//patchsize
        # print("start:",start)
        # print("end:",end)
        selectm=selectt[...,start:end]
        selectm = extract_unique_elements(selectm=selectm//(patchsizelist[i]//patchsize),k=topklist[i])

        global_tokenkvm=torch.mean(rearrange(kv, 'b h (n p) d -> b h n p d', p=patchsizelist[i]//patchsize),dim=-2)
        nkv=global_tokenkvm.shape[-2]
        global_tokenkvm=rearrange(global_tokenkvm, 'b h (n p) d -> b h n (p d)', p=patchsize)
        nk=global_tokenkvm.shape[-2]
        # n1=global_tokenkvm.shape[2]
        offm=torch.arange(0,b*h*nk,nk,device=selectm.device,dtype=selectm.dtype)
        # offm=torch.arange(0,b*nk*num_heads,nk,device='cuda',dtype=torch.int)
        n=selq.shape[-2]//mergep
        # print(n)
        offm= repeat(offm[:,None], 'd 1 -> (d b)', b = n*topklist[i])
        # print("offm",offm.shape)
        # print("selectm",selectm.shape)

        kvm=torch.index_select(global_tokenkvm.reshape(-1,global_tokenkvm.shape[-1]),dim=0,index=selectm.reshape(-1)+offm)

        # kvm = rearrange(kvm, '(b h n ki) d -> b h n (ki) d',ki=topklist,b=b,h=h)
        kvm = rearrange(kvm, '(b h n ki) (p d) -> b h n (ki p) d',ki=topklist[i],b=b,h=h,p=patchsize)
        klist.append(kvm[...,:d])
        vlist.append(kvm[...,d:])
        # km=kvm[...,:d]
        # # maskm=kvm[...,-1]
        # vm = kvm[...,d:]
    # km = rearrange(km, '(b h n ns ki) d -> b h n ns (ki) d',ki=topklist,b=b,h=num_heads,ns=ns)
    # vm = rearrange(vm, '(b h n ns ki) d -> b h n ns (ki) d',ki=topklist,b=b,h=num_heads,ns=ns)
    # print(vm.shape)
    # print(q_mask[None, None, ..., None].shape)
    # print(maskm[..., None, :].shape)
    klist.append(kvm0[...,:d])
    vlist.append(kvm0[...,d:])
    klist=torch.cat(klist,dim=-2)
    vlist=torch.cat(vlist,dim=-2)
    maskm = None
    # maskm = (q_mask[None, None, ..., None]) >= maskm[..., None, :]
    # if patchsize==1:
    #     maskm = (q_mask[None, None, ..., None]//(patchsize)) >= maskm[..., None, :]
    # else:
    #     maskm = ((q_mask[None, None, ..., None]+shfitp)//(patchsize)) > maskm[..., None, :]
    # # print(maskm.shape)
    

    return klist,vlist,maskm
def pad_to_multiple(tensor, multiple, dim=-1, value=0):
    seqlen = tensor.shape[dim]
    m = seqlen / multiple
    if m.is_integer():
        return False, tensor
    remainder = math.ceil(m) * multiple - seqlen
    pad_offset = (0,) * (-1 - dim) * 2
    return True, F.pad(tensor, (*pad_offset, 0, remainder), value = value)
def forward_mss_local_inline_for_cccp_dttms(self,q,k,v,topklist=[4,4],patchsize=[128,256],local_windows=128,seg_len=2048,w=128,mergep=4,flash_use=False):
    patchscale=[torch.tensor(1.0),torch.tensor(3.2),torch.tensor(64.0)]

    scaling=self.head_dim**(-0.5)
    causal_mask=True
    autopad=True

    n=q.shape[-2]

    backward=1
    
    mask_value=-torch.finfo(k.dtype).max

    # topsum=int(torch.sum(torch.tensor(topklist)*torch.tensor(patchsize)//patchsize[0]))
    topsum=int(torch.sum(torch.tensor(topklist)*torch.tensor(patchsize)))
    Kt=[]
    Vt=[]
    Mask=[]
    qs=q[...,topsum:,:]
    if autopad:
        orig_seq_len = q.shape[2]
        # (needed_pad, q), (_, k), (_, v) = map(lambda t: pad_to_multiple(t, local_windows, dim = -2), (q, k, v))
        (needed_pad, qs) = pad_to_multiple(qs, w*mergep, dim = -2)

    qs = rearrange(qs, 'b h (n p) d -> b h n p d', p=w)
    # q = rearrange(q, 'b h n (s w) d -> b h n s w d', w=w)
    b,h,n,s,d=qs.shape
    # print(q.shape)
    global_tokenq=torch.mean(qs,dim=-2)

    mask_value=-torch.finfo(k.dtype).max
    q_mask=torch.arange(0,n*s,1,device='cuda')
    q_mask = rearrange(q_mask, '(n s) -> n s',n=n,s=s)
    # q_mask=torch.arange(0,ns*w,1,device='cuda')
    # q_mask = rearrange(q_mask, '(n s) -> n s',n=ns,s=w)
    # q_mask=torch.arange(0,n*s,1).cuda()
    # q_mask = rearrange(q_mask, '(n s) -> n s',n=n,s=s)
    # topsum=int(torch.sum(torch.tensor(topklist)*torch.tensor(patchsize)))

    # print(q.shape)
    # k0,v0,mask0=Select_KV_C_mixc_patchsize_d(self,q.shape,global_tokenq[...,topklist[0]:,:],q_mask[topklist[0]:,:],kv=torch.cat((k,v),dim=-1),topklist=topklist[0],patchsize=patchsize[0],seg_len=seg_len)
    if k.shape[-2]>topsum:
        k00,v00,mask0=Select_KV_C_mixc_patchsize_dflashattn_mergems(self,qs.shape,global_tokenq,q_mask,kv=torch.cat((k,v),dim=-1),topklist=topklist,patchsizelist=patchsize,seg_len=seg_len,mergep=mergep)

    # q = rearrange(q, 'b h (n m) p d -> b h n (m p) d', m=mergep)
    # q = rearrange(q, 'b h n (s w) d -> b h n s w d', w=w)
    b,h,n,s,d=qs.shape
    # dots=torch.matmul(q,k.transpose(-1, -2))*scaling
    # dots.masked_fill_(~kv_mask, mask_value)
    # del kv_mask
    # attn=nn.functional.softmax(dots, dim=-1)
    # out=torch.matmul(attn,v)

    # dots=torch.matmul(q,k0.transpose(-1, -2))*scaling
    # dots.masked_fill_(~mask0, mask_value)
    # del mask0
    # attn=nn.functional.softmax(dots, dim=-1)
    # out=torch.matmul(attn,v0)

    # print(k0.shape,v0.shape)
    n1=qs.shape[2]//mergep
    # kf = rearrange(k[...,:topklist[0]*w,:], 'b h n d -> b n h d')
    # vf = rearrange(v[...,:topklist[0]*w,:], 'b h n d -> b n h d')
    # qf = rearrange(q[:,:,:topklist[0]], 'b h n p d -> b (n p) h d')
    # q0 = rearrange(q[:,:,topklist[0]:], 'b h n p d -> (b n) p h d')
    # k0 = rearrange(k0, 'b h n tk d -> (b n) tk h d')
    # v0 = rearrange(v0, 'b h n tk d -> (b n) tk h d')
    if flash_use:
        kf = rearrange(k[...,:topsum,:], 'b h n d -> b n h d')
        vf = rearrange(v[...,:topsum,:], 'b h n d -> b n h d')
        qf = rearrange(q[:,:,:topsum], 'b h n d -> b n h d')
        # qf = rearrange(q[:,:,:topsum], 'b h n p d -> b (n p) h d')
        outfront=flash_attn_func(qf[:,:kf.shape[1]],kf,vf,causal=True)
        out=outfront


        # kf = k[...,:topklist[0]*w,:]
        # vf = v[...,:topklist[0]*w,:]
        # qf = rearrange(q[:,:,:topklist[0]], 'b h n p d -> b h (n p) d')
        
        # maskfront=torch.tril(torch.ones((qf.shape[-2],kf.shape[-2]),dtype=k.dtype,device=k.device)).bool()
        # dotsfront=qf@kf.transpose(-1, -2)*scaling
        # dotsfront.masked_fill_(~maskfront, mask_value)
        # attnfront=nn.functional.softmax(dotsfront, dim=-1)
        # outfront=torch.matmul(attnfront,vf)
        # outfront = rearrange(outfront, 'b h n d -> b n h d')
        # print(q0.shape,k0.shape,v0.shape)
        if k.shape[-2]>topsum:
            q00 = rearrange(qs, 'b h (n m) p d -> b h n (m p) d',m=mergep)
            n=q00.shape[2]
            s=q00.shape[3]
            if not needed_pad:
                q0 = rearrange(q00, 'b h n p d -> (b n) p h d')
                # print("q0",q0.shape)
                k0 = rearrange(k00, 'b h n tk d -> (b n) tk h d')
                # print("k0",k0.shape)
                v0 = rearrange(v00, 'b h n tk d -> (b n) tk h d')

                
                outback=flash_attn_func(q0,k0,v0,causal=True)
                # print("outback",outback.shape)
                outback = rearrange(outback, '(b n) s h d -> b (n s) h d',n=n)
                out = torch.cat((outfront,outback),dim=1)
            else:
                # q0 = rearrange(q[:,:,topklist[0]:-1], 'b h n p d -> (b n) p h d')
                q0 = rearrange(q00[:,:,:-1], 'b h n p d -> (b n) p h d')
                k0 = rearrange(k00[:,:,:-1], 'b h n tk d -> (b n) tk h d')
                v0 = rearrange(v00[:,:,:-1], 'b h n tk d -> (b n) tk h d')
                if k0.shape[0]>0:
                    outback=flash_attn_func(q0,k0,v0,causal=True)
                    outback = rearrange(outback, '(b n) s h d -> b (n s) h d',n=n-1)
                    out = torch.cat((outfront,outback),dim=1)

                if orig_seq_len>(n1-1)*s:
                    qr=rearrange(q00[:,:,-1][:,:,:orig_seq_len-(n1-1)*s-topsum], 'b h n d -> b n h d')
                    kr=rearrange(k, 'b h n d -> b n h d')
                    vr=rearrange(v, 'b h n d -> b n h d')
                    # kr=rearrange(k00[:,:,-1][:,:,:-(-orig_seq_len+(n)*s)], 'b h n d -> b n h d')
                    # vr=rearrange(v00[:,:,-1][:,:,:-(-orig_seq_len+(n)*s)], 'b h n d -> b n h d')
                    outr=flash_attn_func(qr,kr,vr,causal=True)
                    if k0.shape[0]>0:
                        out = torch.cat((outfront,outback,outr),dim=1)
                    else:
                        out = torch.cat((outfront,outr),dim=1)
    # else:
    #     kf = k[...,:topklist[0]*w,:]
    #     vf = v[...,:topklist[0]*w,:]
    #     qf = rearrange(q[:,:,:topklist[0]], 'b h n p d -> b h (n p) d')
        
    #     maskfront=torch.tril(torch.ones((qf.shape[-2],kf.shape[-2]),dtype=k.dtype,device=k.device)).bool()
    #     dotsfront=qf@kf.transpose(-1, -2)*scaling
    #     dotsfront.masked_fill_(~maskfront, mask_value)
    #     attnfront=nn.functional.softmax(dotsfront, dim=-1)
    #     outfront=torch.matmul(attnfront,vf)
    #     outfront = rearrange(outfront, 'b h n d -> b n h d')
    #     out=outfront

    #     if k.shape[-2]>topklist[0]*patchsize[0]:
    #         q0 = q[:,:,topklist[0]:]
    #         k0 = k0
    #         v0 = v0
    #         dotsback=q0@k0.transpose(-1, -2)*scaling
    #         dotsback.masked_fill_(~mask0, mask_value)
    #         attnback=nn.functional.softmax(dotsback, dim=-1)
    #         outback=torch.matmul(attnback,v0)
    #         outback = rearrange(outback, 'b h n s d -> b (n s) h d')
    #         out = torch.cat((outfront,outback),dim=1)

    # print(qf.shape,kf.shape,vf.shape)
    # print(outfront.shape)
    # print(outback.shape)


    # out = torch.cat((outfront,outback),dim=1)
    # out = outback
    
    # out = rearrange(out, 'b h n s d -> b h (n s) d')
    # print(out.shape)
    if needed_pad:
        out=out[...,:orig_seq_len,:,:]

    # print(out.shape)
    out = out.contiguous()
    # out = out.transpose(1, 2).contiguous()
    attn=None


    return (out), attn

from fla.ops.nsa.parallel import parallel_nsa

class Qwen2AttentionPLA_NSA(nn.Module):
    """
    Multi-headed attention from 'Attention Is All You Need' paper. Modified to use sliding window attention: Longformer
    and "Generating Long Sequences with Sparse Transformers".
    """

    def __init__(self, config: Qwen2Config, layer_idx: Optional[int] = None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        if layer_idx is None:
            logger.warning_once(
                f"Instantiating {self.__class__.__name__} without passing `layer_idx` is not recommended and will "
                "to errors during the forward call, if caching is used. Please make sure to provide a `layer_idx` "
                "when creating this class."
            )

        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        # self.head_dim = config.head_dimq
        # self.head_dim = 64
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        self.rope_theta = config.rope_theta
        self.is_causal = True
        self.attention_dropout = config.attention_dropout

        # if (self.head_dim * self.num_heads) != self.hidden_size:
        #     raise ValueError(
        #         f"hidden_size must be divisible by num_heads (got `hidden_size`: {self.hidden_size}"
        #         f" and `num_heads`: {self.num_heads})."
        #     )
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
        self.gnsa_proj = nn.Linear(self.hidden_size, self.num_heads * 3, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        # self.use_output_gate = config.use_output_gate
        use_output_gate =True
        use_decay = False
        fuse_norm = False
        gate_fn = 'swish'
        elementwise_affine = True
        use_short_conv = False
        conv_bias = True
        conv_size = 4
        self.conv_size = conv_size
        self.use_decay = use_decay
        self.use_output_gate = use_output_gate
        self.use_short_conv = use_short_conv
        if self.use_decay:
            self.decay_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
        if self.use_output_gate:
            self.g_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)

        self.rotary_emb = Qwen2RotaryEmbedding(config=self.config)
        if use_short_conv:
            self.conv_size = conv_size
            self.q_conv1d = ShortConvolution(
                hidden_size=self.num_heads * self.head_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation='silu',
            )
            self.k_conv1d = ShortConvolution(
                hidden_size=self.num_key_value_heads * self.head_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation='silu',
            )
            self.v_conv1d = ShortConvolution(
                hidden_size=self.num_key_value_heads * self.head_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation='silu',
            )
        dim_head = self.head_dim
        self.dim_head = self.head_dim
        self.mergep=16
        self.chunksize=128
        recurr=8
        center_lenm=[128,128,128,128]
        self.center_lenm=center_lenm
        center_dim=[dim_head,dim_head,dim_head] 
        center_dim=[dim_head,dim_head,dim_head,dim_head] 
        # center_dim=[dim_head,dim_head]
        # self.Attention_MulticodebookR=MulticodebookR_RLA_2(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_serial(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_serial_heads2(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_serial_heads2kv(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_parallel_heads1(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_out_ac6H_PL4_PLAfromMVA(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        self.block_size=64
        self.block_counts=16
        self.window_size=512
        self.seg_len=16
        self.initt=0
        if gate_fn == 'swish' and fuse_norm and use_output_gate:
            self.g_norm_swish_gate = FusedRMSNormGated(
                hidden_size= self.head_dim,
                elementwise_affine=True,
                eps=1e-6,
            )
            self.fuse_norm_and_gate = True
        else:
            self.fuse_norm_and_gate = False
            self.g_norm = RMSNorm(
                hidden_size= self.head_dim,
                elementwise_affine=elementwise_affine,
            )
            self.gate_fn = ACT2FN[gate_fn]
        

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # will become mandatory in v4.46
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        bsz, q_len, _ = hidden_states.size()


        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)
        g = rearrange(self.gnsa_proj(hidden_states), '... (h d) -> ... h d', d=3)
        g_cmp, g_slc, g_swa = g.sigmoid().unbind(-1)
        # print("hidden_states.shape:",hidden_states.shape)
        # print("query_states.shape:",query_states.shape)
        # print("key_states.shape:",key_states.shape)
        # print(use_cache)
        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        kv_seq_len = key_states.shape[-2]
        # if position_embeddings is None:
        #     cos, sin = self.rotary_emb(value_states, position_ids)
        # else:
        #     cos, sin = position_embeddings
        # # cos, sin = self.rotary_emb(key_states, seq_len=kv_seq_len)
        # # key_states_nopos=key_states
        # # query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids[...,:kv_seq_len])
        # query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        cos, sin = None, None
        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}  # Specific to RoPE models
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

        # repeat k/v heads if n_kv_heads < n_heads
        # key_states = repeat_kv(key_states, self.num_key_value_groups)
        # value_states = repeat_kv(value_states, self.num_key_value_groups)
        # query_states, key_states = apply_rotary_pos_embpla(query_states, key_states, cos, sin, kv_seq_len)
        query_states = rearrange(query_states, 'b h n d -> b n (h d)')
        key_states = rearrange(key_states, 'b h n d -> b n (h d)')
        value_states = rearrange(value_states, 'b h n d -> b n (h d)')


        # if past_key_value is not None and use_cache:
        #     # sin and cos are specific to RoPE models; cache_position needed for the static cache
        #     cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
        #     # key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)
        #     last_state = past_key_value.get(self.layer_idx, None)
        
        # key_states = repeat_kv(key_states, self.num_key_value_groups)
        # value_states = repeat_kv(value_states, self.num_key_value_groups)
        cu_seqlens = None
        attention_mask = None
        if attention_mask is not None:
            indices, cu_seqlens, _ = get_unpad_data(attention_mask[:, -q_len:])
            hidden_states = index_first_axis(rearrange(hidden_states, "b s ... -> (b s) ..."), indices).unsqueeze(0)
        if self.use_short_conv:
            conv_state_q, conv_state_k, conv_state_v = None, None, None
            # if last_state is not None:
            #     conv_state_q, conv_state_k, conv_state_v = last_state['conv_state']
            query_states, conv_state_q = self.q_conv1d(
                x=query_states,
                cache=conv_state_q,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens
            )
            key_states, conv_state_k = self.k_conv1d(
                x=key_states,
                cache=conv_state_k,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens
            )
            value_states, conv_state_v = self.v_conv1d(
                x=value_states,
                cache=conv_state_v,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens
            )
            
        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, -1, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, -1, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        # key_states = repeat_kv(key_states, self.num_key_value_groups)
        # value_states = repeat_kv(value_states, self.num_key_value_groups)
        # kv_seq_len = key_states.shape[-2]
        # query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids[...,:kv_seq_len])
        # if self.use_decay:
        #     x_decay = self.decay_proj(hidden_states)
        #     x_decay = x_decay.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        # else:
        #     x_decay = None
        # attn_output, past_key_value_s=self.Attention_MulticodebookR(query_states.transpose(1, 2), key_states.transpose(1, 2), value_states.transpose(1, 2), key_states_nopos.transpose(1, 2), self.seg_len, use_cache, past_key_value)
        # attn_output, past_key_value_s=self.Attention_MulticodebookR(query_states, key_states, value_states, key_states, self.seg_len, False, None)
        # attn_output=flash_attn_func(query_states.transpose(1,2), key_states.transpose(1,2), value_states.transpose(1,2), causal=True, dropout_p=0.0)
        # print(query_states.shape,key_states.shape,value_states.shape)
        attn_output = parallel_nsa(
            q=query_states.transpose(1,2),
            k=key_states.transpose(1,2),
            v=value_states.transpose(1,2),
            g_cmp=g_cmp,
            g_slc=g_slc,
            g_swa=g_swa,
            block_size=self.block_size,
            block_counts=self.block_counts,
            window_size=self.window_size,
            cu_seqlens=cu_seqlens,
        )
        attn_output=attn_output.transpose(1,2)
        past_key_value_s=None
        if self.use_output_gate:
            g = self.g_proj(hidden_states)
            if self.fuse_norm_and_gate:
                g = rearrange(g, '... (h d) -> ... h d', d=self.head_dim)
                attn_output = rearrange(attn_output, 'b h n d -> b n h d')
                attn_output = self.g_norm_swish_gate(attn_output, g)
                attn_output = rearrange(attn_output, '... h d -> ... (h d)')
            else:
                attn_output = rearrange(attn_output, 'b h n d -> b n h d')
                attn_output = rearrange(self.g_norm(attn_output), '... h d -> ... (h d)')
                gate_o = self.gate_fn(g)
                gate_o = repeat(gate_o, 'b n (h 1 d) -> b n (h c d)', c=self.num_heads//self.num_key_value_heads, d=self.head_dim)
                attn_output = attn_output * gate_o
        else:
            attn_output = rearrange(self.g_norm(attn_output), '... h d -> ... (h d)')
        # attn_output = rearrange(attn_output,'b h n d -> b n (h d)')
        # attn_output = rearrange(attn_output,'b n h d -> b n (h d)')
        attn_output = self.o_proj(attn_output.to(self.o_proj.weight.dtype))

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_values
# from flash_attn_2_cuda import flash_attn_func
from flash_attn import flash_attn_func
from fla.modules import FusedRMSNormGated, RMSNorm, ShortConvolution
from fla.layers.utils import get_unpad_data, index_first_axis, pad_input
class Qwen2AttentionPLA2(nn.Module):
    """
    Multi-headed attention from 'Attention Is All You Need' paper. Modified to use sliding window attention: Longformer
    and "Generating Long Sequences with Sparse Transformers".
    """

    def __init__(self, config: Qwen2Config, layer_idx: Optional[int] = None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        if layer_idx is None:
            logger.warning_once(
                f"Instantiating {self.__class__.__name__} without passing `layer_idx` is not recommended and will "
                "to errors during the forward call, if caching is used. Please make sure to provide a `layer_idx` "
                "when creating this class."
            )

        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        self.rope_theta = config.rope_theta
        self.is_causal = True
        self.attention_dropout = config.attention_dropout

        if (self.head_dim * self.num_heads) != self.hidden_size:
            raise ValueError(
                f"hidden_size must be divisible by num_heads (got `hidden_size`: {self.hidden_size}"
                f" and `num_heads`: {self.num_heads})."
            )
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        # self.use_output_gate = config.use_output_gate
        use_output_gate =True
        use_decay =False
        fuse_norm = False
        gate_fn = 'swish'
        elementwise_affine = True
        use_short_conv = True
        conv_bias = True
        conv_size = 4
        self.conv_size = conv_size
        self.use_decay = use_decay
        self.use_output_gate = use_output_gate
        self.use_short_conv = use_short_conv
        if self.use_decay:
            self.decay_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
        if self.use_output_gate:
            self.g_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)

        self.rotary_emb = Qwen2RotaryEmbedding(config=self.config)
        if use_short_conv:
            self.conv_size = conv_size
            self.q_conv1d = ShortConvolution(
                hidden_size=self.num_heads * self.head_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation='silu',
            )
            self.k_conv1d = ShortConvolution(
                hidden_size=self.num_key_value_heads * self.head_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation='silu',
            )
            self.v_conv1d = ShortConvolution(
                hidden_size=self.num_key_value_heads * self.head_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation='silu',
            )
        dim_head = self.head_dim
        self.dim_head = self.head_dim
        self.mergep=16
        self.chunksize=128
        recurr=8
        center_lenm=[128,128,128,128]
        center_lenm=[64,64,64,64,64,64]
        self.center_lenm=center_lenm
        center_dim=[dim_head,dim_head,dim_head] 
        center_dim=[dim_head,dim_head,dim_head,dim_head] 
        center_dim=[dim_head,dim_head,dim_head,dim_head,dim_head,dim_head] 
        # center_dim=[dim_head,dim_head]
        self.Attention_MulticodebookR=MulticodebookR_RLA(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        self.Attention_MulticodebookR=MulticodebookR_RLA_serial(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        self.Attention_MulticodebookR=MulticodebookR_RLA_serial_heads2(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        self.Attention_MulticodebookR=MulticodebookR_RLA_6_64(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_serial_heads2kv(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_parallel_heads1(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_out_ac6H_PL4_PLAfromMVA(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        
        self.seg_len=16
        self.initt=0
        if gate_fn == 'swish' and fuse_norm and use_output_gate:
            self.g_norm_swish_gate = FusedRMSNormGated(
                hidden_size= self.head_dim,
                elementwise_affine=True,
                eps=1e-6,
            )
            self.fuse_norm_and_gate = True
        else:
            self.fuse_norm_and_gate = False
            self.g_norm = RMSNorm(
                hidden_size= self.head_dim,
                elementwise_affine=elementwise_affine,
            )
            self.gate_fn = ACT2FN[gate_fn]
        

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # will become mandatory in v4.46
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        bsz, q_len, _ = hidden_states.size()


        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        # value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        # value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        kv_seq_len = key_states.shape[-2]
        if position_embeddings is None:
            cos, sin = self.rotary_emb(value_states, position_ids)
        else:
            cos, sin = position_embeddings
        # cos, sin = self.rotary_emb(key_states, seq_len=kv_seq_len)
        # key_states_nopos=key_states
        # query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids[...,:kv_seq_len])
        # query_states, key_states = apply_rotary_pos_embpla(query_states, key_states, cos, sin, kv_seq_len)
        query_states = rearrange(query_states, 'b h n d -> b n (h d)')
        key_states = rearrange(key_states, 'b h n d -> b n (h d)')


        if past_key_value is not None and use_cache:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            # key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)
            last_state = past_key_value.get(self.layer_idx, None)
        # key_states = repeat_kv(key_states, self.num_key_value_groups)
        # value_states = repeat_kv(value_states, self.num_key_value_groups)
        cu_seqlens = None
        if attention_mask is not None:
            indices, cu_seqlens, _ = get_unpad_data(attention_mask[:, -q_len:])
            hidden_states = index_first_axis(rearrange(hidden_states, "b s ... -> (b s) ..."), indices).unsqueeze(0)
        if self.use_short_conv:
            conv_state_q, conv_state_k, conv_state_v = None, None, None
            # if last_state is not None:
            #     conv_state_q, conv_state_k, conv_state_v = last_state['conv_state']
            query_states, conv_state_q = self.q_conv1d(
                x=query_states,
                cache=conv_state_q,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens
            )
            key_states, conv_state_k = self.k_conv1d(
                x=key_states,
                cache=conv_state_k,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens
            )
            value_states, conv_state_v = self.v_conv1d(
                x=self.v_proj(hidden_states),
                cache=conv_state_v,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens
            )
            
        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        # kv_seq_len = key_states.shape[-2]
        # query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids[...,:kv_seq_len])
        # if self.use_decay:
        #     x_decay = self.decay_proj(hidden_states)
        #     x_decay = x_decay.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        # else:
        #     x_decay = None
        # attn_output, past_key_value_s=self.Attention_MulticodebookR(query_states.transpose(1, 2), key_states.transpose(1, 2), value_states.transpose(1, 2), key_states_nopos.transpose(1, 2), self.seg_len, use_cache, past_key_value)
        attn_output, past_key_value_s=self.Attention_MulticodebookR(query_states, key_states, value_states, key_states, self.seg_len, False, None)
        if self.use_output_gate:
            g = self.g_proj(hidden_states)
            if self.fuse_norm_and_gate:
                g = rearrange(g, '... (h d) -> ... h d', d=self.head_dim)
                attn_output = rearrange(attn_output, 'b h n d -> b n h d')
                attn_output = self.g_norm_swish_gate(attn_output, g)
                attn_output = rearrange(attn_output, '... h d -> ... (h d)')
            else:
                attn_output = rearrange(attn_output, 'b h n d -> b n h d')
                attn_output = rearrange(self.g_norm(attn_output), '... h d -> ... (h d)')
                gate_o = self.gate_fn(g)
                gate_o = repeat(gate_o, 'b n (h 1 d) -> b n (h c d)', c=self.num_heads//self.num_key_value_heads, d=self.head_dim)
                attn_output = attn_output * gate_o
        else:
            attn_output = rearrange(self.g_norm(attn_output), '... h d -> ... (h d)')
        # attn_output = rearrange(attn_output,'b h n d -> b n (h d)')
        # attn_output = rearrange(attn_output,'b n h d -> b n (h d)')
        attn_output = self.o_proj(attn_output.to(self.o_proj.weight.dtype))

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value


class Qwen2AttentionPLA(nn.Module):
    """
    Multi-headed attention from 'Attention Is All You Need' paper. Modified to use sliding window attention: Longformer
    and "Generating Long Sequences with Sparse Transformers".
    """

    def __init__(self, config: Qwen2Config, layer_idx: Optional[int] = None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        if layer_idx is None:
            logger.warning_once(
                f"Instantiating {self.__class__.__name__} without passing `layer_idx` is not recommended and will "
                "to errors during the forward call, if caching is used. Please make sure to provide a `layer_idx` "
                "when creating this class."
            )

        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        self.rope_theta = config.rope_theta
        self.is_causal = True
        self.attention_dropout = config.attention_dropout

        if (self.head_dim * self.num_heads) != self.hidden_size:
            raise ValueError(
                f"hidden_size must be divisible by num_heads (got `hidden_size`: {self.hidden_size}"
                f" and `num_heads`: {self.num_heads})."
            )
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        # self.use_output_gate = config.use_output_gate
        use_output_gate =True
        use_decay = False
        fuse_norm = False
        gate_fn = 'swish'
        elementwise_affine = True
        use_short_conv = False
        conv_bias = True
        conv_size = 4
        self.conv_size = conv_size
        self.use_decay = use_decay
        self.use_output_gate = use_output_gate
        self.use_short_conv = use_short_conv
        if self.use_decay:
            self.decay_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
        if self.use_output_gate:
            self.g_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)

        # self.rotary_emb = Qwen2RotaryEmbedding(config=self.config)
        if use_short_conv:
            self.conv_size = conv_size
            self.q_conv1d = ShortConvolution(
                hidden_size=self.num_heads * self.head_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation='silu',
            )
            self.k_conv1d = ShortConvolution(
                hidden_size=self.num_key_value_heads * self.head_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation='silu',
            )
            self.v_conv1d = ShortConvolution(
                hidden_size=self.num_key_value_heads * self.head_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation='silu',
            )
        dim_head = self.head_dim
        self.dim_head = self.head_dim
        self.mergep=16
        self.chunksize=128
        recurr=8
        center_lenm=[128,128,128,128]
        # center_lenm=[128,128,128]
        center_lenm=[64,64,64,64]
        # center_lenm=[32,32,32,32]
        self.center_lenm=center_lenm
        center_dim=[dim_head,dim_head,dim_head] 
        center_dim=[dim_head,dim_head,dim_head,dim_head] 
        # center_dim=[dim_head,dim_head]
        self.Attention_MulticodebookR=MulticodebookR_RLA(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        self.Attention_MulticodebookR=MulticodebookR_RLA_mean(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        self.Attention_MulticodebookR=MulticodebookR_RLA_flashcluster(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        self.Attention_MulticodebookR=MulticodebookR_RLA_noflashcluster_relation(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_noflashcluster_relation_glaTZ(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_noflashcluster_relationZ(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        self.Attention_MulticodebookR=MulticodebookR_RLA_flashcluster1_relationXindependent_Z(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        self.Attention_MulticodebookR=MulticodebookR_RLA_noflashcluster_relationXindependent_Z(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_noflashcluster_relationXindependent_Z_nometala(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_noflashcluster_relationXindependent_Z_nometala3(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_flashcluster1_relationXindependent_Z(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_noflashcluster_relationXdependent_ZZ(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_2(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_3S(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_3(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_3_mean(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_1S(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_3_flashcompress(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_3_flashcompress2(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_3_topk(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_cav(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_serial(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_serial_heads2(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_serial_heads2kv(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_parallel_heads1(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_out_ac6H_PL4_PLAfromMVA(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        
        self.seg_len=16
        self.initt=0
        if gate_fn == 'swish' and fuse_norm and use_output_gate:
            self.g_norm_swish_gate = FusedRMSNormGated(
                hidden_size= self.head_dim,
                elementwise_affine=True,
                eps=1e-6,
            )
            self.fuse_norm_and_gate = True
        else:
            self.fuse_norm_and_gate = False
            self.g_norm = RMSNorm(
                hidden_size= self.head_dim,
                elementwise_affine=elementwise_affine,
            )
            self.gate_fn = ACT2FN[gate_fn]
        

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # will become mandatory in v4.46
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        bsz, q_len, _ = hidden_states.size()
        past_key_values=past_key_value

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        kv_seq_len = key_states.shape[-2]
        if position_embeddings is None:
            # cos, sin = self.rotary_emb(value_states, position_ids)
            pass
        else:
            cos, sin = position_embeddings
        # cos, sin = self.rotary_emb(key_states, seq_len=kv_seq_len)
        # key_states_nopos=key_states
        # query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids[...,:kv_seq_len])
        # query_states, key_states = apply_rotary_pos_embpla(query_states, key_states, cos, sin, kv_seq_len)
        # query_states = rearrange(query_states, 'b h n d -> b n (h d)')
        # key_states = rearrange(key_states, 'b h n d -> b n (h d)')
        # hidden_states = rearrange(hidden_states, 'b h n d -> b n (h d)')


        if past_key_values is not None and use_cache:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            # key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)
            last_state = past_key_values.get(self.layer_idx, None)
        # key_states = repeat_kv(key_states, self.num_key_value_groups)
        # value_states = repeat_kv(value_states, self.num_key_value_groups)
        cu_seqlens = None
        attention_mask = None
        if attention_mask is not None:
            indices, cu_seqlens, _ = get_unpad_data(attention_mask[:, -q_len:])
            hidden_states = index_first_axis(rearrange(hidden_states, "b s ... -> (b s) ..."), indices).unsqueeze(0)
        if self.use_short_conv:
            query_states = rearrange(query_states, 'b h n d -> b n (h d)')
            key_states = rearrange(key_states, 'b h n d -> b n (h d)')
            value_states = rearrange(value_states, 'b h n d -> b n (h d)')
            conv_state_q, conv_state_k, conv_state_v = None, None, None
            # if last_state is not None:
            #     conv_state_q, conv_state_k, conv_state_v = last_state['conv_state']
            query_states, conv_state_q = self.q_conv1d(
                x=query_states,
                cache=conv_state_q,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens
            )
            key_states, conv_state_k = self.k_conv1d(
                x=key_states,
                cache=conv_state_k,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens
            )
            value_states, conv_state_v = self.v_conv1d(
                x=value_states,
                cache=conv_state_v,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens
            )
            
            query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
            key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
            value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        # kv_seq_len = key_states.shape[-2]
        # query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids[...,:kv_seq_len])
        # if self.use_decay:
        #     x_decay = self.decay_proj(hidden_states)
        #     x_decay = x_decay.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        # else:
        #     x_decay = None
        # attn_output, past_key_value_s=self.Attention_MulticodebookR(query_states.transpose(1, 2), key_states.transpose(1, 2), value_states.transpose(1, 2), key_states_nopos.transpose(1, 2), self.seg_len, use_cache, past_key_value)
        attn_output, past_key_value_s=self.Attention_MulticodebookR(query_states, key_states, value_states, key_states, self.seg_len, False, None)
        # attn_output=flash_attn_func(query_states.transpose(1,2), key_states.transpose(1,2), value_states.transpose(1,2), causal=True, dropout_p=0.0)
        # attn_output=attn_output.transpose(1,2)
        # past_key_value_s=Noneif past_key_values is not None:
        if past_key_values is not None:
            past_key_values.update(
                recurrent_state=past_key_value_s,
                conv_state=(conv_state_q, conv_state_k, conv_state_v) if self.use_short_conv else None,
                layer_idx=self.layer_idx,
                offset=q_len
            )
        if self.use_output_gate:
            g = self.g_proj(hidden_states)
            if self.fuse_norm_and_gate:
                g = rearrange(g, '... (h d) -> ... h d', d=self.head_dim)
                attn_output = rearrange(attn_output, 'b h n d -> b n h d')
                attn_output = self.g_norm_swish_gate(attn_output, g)
                attn_output = rearrange(attn_output, '... h d -> ... (h d)')
            else:
                attn_output = rearrange(attn_output, 'b h n d -> b n h d')
                attn_output = rearrange(self.g_norm(attn_output), '... h d -> ... (h d)')
                gate_o = self.gate_fn(g)
                gate_o = repeat(gate_o, 'b n (h 1 d) -> b n (h c d)', c=self.num_heads//self.num_key_value_heads, d=self.head_dim)
                attn_output = attn_output * gate_o
        else:
            attn_output = rearrange(attn_output, 'b h n d -> b n (h d)')
            # attn_output = rearrange(self.g_norm(attn_output), '... h d -> ... (h d)')
        # attn_output = rearrange(attn_output,'b h n d -> b n (h d)')
        # attn_output = rearrange(attn_output,'b n h d -> b n (h d)')
        attn_output = self.o_proj(attn_output.to(self.o_proj.weight.dtype))

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_values


class Qwen2AttentionPLA_CPT(nn.Module):
    """
    Multi-headed attention from 'Attention Is All You Need' paper. Modified to use sliding window attention: Longformer
    and "Generating Long Sequences with Sparse Transformers".
    """

    def __init__(self, config: Qwen2Config, layer_idx: Optional[int] = None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        if layer_idx is None:
            logger.warning_once(
                f"Instantiating {self.__class__.__name__} without passing `layer_idx` is not recommended and will "
                "to errors during the forward call, if caching is used. Please make sure to provide a `layer_idx` "
                "when creating this class."
            )

        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = config.num_key_value_heads
        # self.num_key_value_heads = config.num_attention_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        self.rope_theta = config.rope_theta
        self.is_causal = True
        self.attention_dropout = config.attention_dropout

        if (self.head_dim * self.num_heads) != self.hidden_size:
            raise ValueError(
                f"hidden_size must be divisible by num_heads (got `hidden_size`: {self.hidden_size}"
                f" and `num_heads`: {self.num_heads})."
            )
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        # self.use_output_gate = config.use_output_gate
        use_output_gate =False
        use_decay = False
        fuse_norm = False
        gate_fn = 'swish'
        elementwise_affine = False
        use_short_conv = False
        conv_bias = False
        conv_size = 4
        self.conv_size = conv_size
        self.use_decay = use_decay
        self.use_output_gate = use_output_gate
        self.use_short_conv = use_short_conv
        if self.use_decay:
            self.decay_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
        if self.use_output_gate:
            self.g_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)

        # self.rotary_emb = Qwen2RotaryEmbedding(config=self.config)
        if use_short_conv:
            self.conv_size = conv_size
            self.q_conv1d = ShortConvolution(
                hidden_size=self.num_heads * self.head_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation='silu',
            )
            self.k_conv1d = ShortConvolution(
                hidden_size=self.num_key_value_heads * self.head_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation='silu',
            )
            self.v_conv1d = ShortConvolution(
                hidden_size=self.num_key_value_heads * self.head_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation='silu',
            )
        dim_head = self.head_dim
        self.dim_head = self.head_dim
        self.mergep=16
        self.chunksize=128
        recurr=8
        center_lenm=[128,128,128,128]
        # center_lenm=[128,128,128]
        center_lenm=[64,64,64,64]
        # center_lenm=[512,0]
        # # center_lenm=[32,32,32,32]
        # center_lenm=[16,16,16,16]
        self.center_lenm=center_lenm
        center_dim=[dim_head,dim_head,dim_head] 
        center_dim=[dim_head,dim_head,dim_head,dim_head] 
        # center_dim=[dim_head,0] 
        # center_dim=[dim_head,dim_head]
        # self.Attention_MulticodebookR=MulticodebookR_RLA(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_noflashcluster_relationXindependent_Z_nometala(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_noflashcluster_relationXindependent_Z_nometala3(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_noflashcluster_relationXindependent_Z_nometala3_softmax(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=StableMultiCodebookRLA(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=StableMultiCodebookRLA_halftriton(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_noflashcluster_relationXindependent_Z_nometala3_hasresidual(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_noflashcluster_relationXindependent_Z_nometala3_hasresidualkv(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=StableMultiCodebookRLA_halftriton_4levels(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_noflashcluster_relationXindependent_Z_nometala3_splitkv(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_noflashcluster_relationXindependent_Z_nometala3_splitkv_noflist(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_noflashcluster_relationXindependent_Z_nometala3_splitkv2(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=StableMultiCodebookRLA_halftriton_4levels_chunkLA(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_noflashcluster_relationXindependent_Z_nometala3_hasresidual_useq_kvz_gla_hasrelation(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_noflashcluster_relationXindependent_Z_nometala3_hasresidual_useq_kvz_gla_norelation_nothreshold(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_noflashcluster_relationXindependent_Z_nometala3_hasresidual_useq_kvz_gla_norelation_hasthreshold_norm(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        self.Attention_MulticodebookR=MulticodebookR_RLA_noflashcluster_relationXindependent_Z_nometala3_hasresidual_useq_kvz_gla_norelation_nothresholdz(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_noflashcluster_relationXindependent_Z_nometala3_hasresidual_useq_kvz_GSA(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_noflashcluster_relationXindependent_Z_nometala3_hasresidual_useq_kvz_rsa_test(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_noflashcluster_relationXindependent_Z_nometala3_hasresidual_useq_kvz_GLA(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_noflashcluster_relationXindependent_Z_nometala3_hasresidual_useq_kvz_GDN(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_noflashcluster_relationXindependent_Z_nometala3_hasresidual_useq_kvz_gla_norelation_hasthreshold_norm(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_noflashcluster_relationXindependent_Z_hasresidual_useq_kvz_gla_norelation_nothresholdz_hasmetala(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        self.seg_len=16
        self.initt=0
        # if gate_fn == 'swish' and fuse_norm and use_output_gate:
        #     self.g_norm_swish_gate = FusedRMSNormGated(
        #         hidden_size= self.head_dim,
        #         elementwise_affine=True,
        #         eps=1e-6,
        #     )
        #     self.fuse_norm_and_gate = True
        # else:
        #     self.fuse_norm_and_gate = False
        #     self.g_norm = RMSNorm(
        #         hidden_size= self.head_dim,
        #         elementwise_affine=elementwise_affine,
        #     )
        #     self.gate_fn = ACT2FN[gate_fn]
        

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # will become mandatory in v4.46
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        bsz, q_len, _ = hidden_states.size()
        # past_key_values=past_key_value

        last_state = None
        if past_key_values is not None and len(past_key_values) > self.layer_idx:
            last_state = past_key_values[self.layer_idx]
        if self.use_short_conv:
            if last_state is not None:
                conv_state_q, conv_state_k, conv_state_v = last_state['conv_state']
            else:
                conv_state_q, conv_state_k, conv_state_v = None, None, None
            q = self.q_conv1d(self.q_proj(hidden_states), attention_mask, conv_state_q)
            k = self.k_conv1d(self.k_proj(hidden_states), attention_mask, conv_state_k)
            v = self.v_conv1d(self.v_proj(hidden_states), attention_mask, conv_state_v)
        else:
            conv_state_q, conv_state_k, conv_state_v = None, None, None
            q = self.q_proj(hidden_states)
            k = self.k_proj(hidden_states)
            v = self.v_proj(hidden_states)
        query_states = q
        key_states = k
        value_states = v

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        kv_seq_len = key_states.shape[-2]
        if position_embeddings is None:
            # cos, sin = self.rotary_emb(value_states, position_ids)
            pass
        else:
            cos, sin = position_embeddings
        # cos, sin = self.rotary_emb(key_states, seq_len=kv_seq_len)
        # key_states_nopos=key_states
        # query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids[...,:kv_seq_len])
        # query_states, key_states = apply_rotary_pos_embpla(query_states, key_states, cos, sin, kv_seq_len)
        # query_states = rearrange(query_states, 'b h n d -> b n (h d)')
        # key_states = rearrange(key_states, 'b h n d -> b n (h d)')
        # hidden_states = rearrange(hidden_states, 'b h n d -> b n (h d)')


        
        # kv_seq_len = key_states.shape[-2]
        # query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids[...,:kv_seq_len])
        # if self.use_decay:
        #     x_decay = self.decay_proj(hidden_states)
        #     x_decay = x_decay.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        # else:
        #     x_decay = None
        # attn_output, past_key_value_s=self.Attention_MulticodebookR(query_states.transpose(1, 2), key_states.transpose(1, 2), value_states.transpose(1, 2), key_states_nopos.transpose(1, 2), self.seg_len, use_cache, past_key_value)
        # key_states = repeat_kv(key_states, self.num_key_value_groups)
        # value_states = repeat_kv(value_states, self.num_key_value_groups)
        past_key_value_s = last_state['recurrent_state'] if last_state is not None else None
        attn_output, past_key_value_s=self.Attention_MulticodebookR(query_states, key_states, value_states, key_states, self.seg_len, use_cache, past_key_value_s)
        # attn_output=flash_attn_func(query_states.transpose(1,2), key_states.transpose(1,2), value_states.transpose(1,2), causal=True, dropout_p=0.0)
        # attn_output=attn_output.transpose(1,2)
        # past_key_value_s=Noneif past_key_values is not None:
        if past_key_values is not None:
            past_key_values.update(
                recurrent_state=past_key_value_s,
                cache_position=cache_position,
                conv_state=(conv_state_q, conv_state_k, conv_state_v) if self.use_short_conv else None,
                layer_idx=self.layer_idx,
                offset=q_len
            )
        attn_output = rearrange(attn_output, 'b h n d -> b n (h d)')
            # attn_output = rearrange(self.g_norm(attn_output), '... h d -> ... (h d)')
        # attn_output = rearrange(attn_output,'b h n d -> b n (h d)')
        # attn_output = rearrange(attn_output,'b n h d -> b n (h d)')
        attn_output = self.o_proj(attn_output.to(self.o_proj.weight.dtype))

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_values

class Qwen2FlashAttention2(Qwen2Attention):
    """
    Qwen2 flash attention module, following Qwen2 attention module. This module inherits from `Qwen2Attention`
    as the weights of the module stays untouched. The only required change would be on the forward pass
    where it needs to correctly call the public API of flash attention and deal with padding tokens
    in case the input contains any of them. Additionally, for sliding window attention, we apply SWA only to the bottom
    config.max_window_layers layers.
    """

    # Copied from transformers.models.llama.modeling_llama.LlamaFlashAttention2.__init__
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # TODO: Should be removed once Flash Attention for RoCm is bumped to 2.1.
        # flash_attn<2.1 generates top-left aligned causal mask, while what is needed here is bottom-right alignement, that was made default for flash_attn>=2.1. This attribute is used to handle this difference. Reference: https://github.com/Dao-AILab/flash-attention/releases/tag/v2.1.0.
        # Beware that with flash_attn<2.1, using q_seqlen != k_seqlen (except for the case q_seqlen == 1) produces a wrong mask (top-left).
        self._flash_attn_uses_top_left_mask = not is_flash_attn_greater_or_equal_2_10()

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # will become mandatory in v4.46
    ):
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        if position_embeddings is None:
            logger.warning_once(
                "The attention layers in this model are transitioning from computing the RoPE embeddings internally "
                "through `position_ids` (2D tensor with the indexes of the tokens), to using externally computed "
                "`position_embeddings` (Tuple of tensors, containing cos and sin). In v4.46 `position_ids` will be "
                "removed and `position_embeddings` will be mandatory."
            )
            cos, sin = self.rotary_emb(value_states, position_ids)
        else:
            cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_value is not None:
            # Activate slicing cache only if the config has a value `sliding_windows` attribute
            cache_has_contents = past_key_value.get_seq_length(self.layer_idx) > 0
            kv_seq_len = key_states.shape[-2] + cache_position[0]
            if (
                getattr(self.config, "sliding_window", None) is not None
                and kv_seq_len > self.config.sliding_window
                and cache_has_contents
            ):
                slicing_tokens = 1 - self.config.sliding_window

                past_key = past_key_value[self.layer_idx][0]
                past_value = past_key_value[self.layer_idx][1]

                past_key = past_key[:, :, slicing_tokens:, :].contiguous()
                past_value = past_value[:, :, slicing_tokens:, :].contiguous()

                if past_key.shape[-2] != self.config.sliding_window - 1:
                    raise ValueError(
                        f"past key must have a shape of (`batch_size, num_heads, self.config.sliding_window-1, head_dim`), got"
                        f" {past_key.shape}"
                    )

                if attention_mask is not None:
                    attention_mask = attention_mask[:, slicing_tokens:]
                    attention_mask = torch.cat([attention_mask, torch.ones_like(attention_mask[:, -1:])], dim=-1)

            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}  # Specific to RoPE models
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        # repeat k/v heads if n_kv_heads < n_heads
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)
        dropout_rate = 0.0 if not self.training else self.attention_dropout

        # In PEFT, usually we cast the layer norms in float32 for training stability reasons
        # therefore the input hidden states gets silently casted in float32. Hence, we need
        # cast them back in float16 just to be sure everything works as expected.
        input_dtype = query_states.dtype
        if input_dtype == torch.float32:
            if torch.is_autocast_enabled():
                target_dtype = torch.get_autocast_gpu_dtype()
            # Handle the case where the model is quantized
            elif hasattr(self.config, "_pre_quantization_dtype"):
                target_dtype = self.config._pre_quantization_dtype
            else:
                target_dtype = self.q_proj.weight.dtype

            logger.warning_once(
                f"The input hidden states seems to be silently casted in float32, this might be related to"
                f" the fact you have upcasted embedding or layer norm layers in float32. We will cast back the input in"
                f" {target_dtype}."
            )

            query_states = query_states.to(target_dtype)
            key_states = key_states.to(target_dtype)
            value_states = value_states.to(target_dtype)

        # Reashape to the expected shape for Flash Attention
        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)
        value_states = value_states.transpose(1, 2)

        if (
            self.config.use_sliding_window
            and getattr(self.config, "sliding_window", None) is not None
            and self.layer_idx >= self.config.max_window_layers
        ):
            sliding_window = self.config.sliding_window
        else:
            sliding_window = None

        attn_output = _flash_attention_forward(
            query_states,
            key_states,
            value_states,
            attention_mask,
            q_len,
            position_ids=position_ids,
            dropout=dropout_rate,
            sliding_window=sliding_window,
            is_causal=self.is_causal,
            use_top_left_mask=self._flash_attn_uses_top_left_mask,
        )

        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size).contiguous()
        attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value

class Qwen2AttentionPLA_flashattn(nn.Module):
    """
    Multi-headed attention from 'Attention Is All You Need' paper. Modified to use sliding window attention: Longformer
    and "Generating Long Sequences with Sparse Transformers".
    """

    def __init__(self, config: Qwen2Config, layer_idx: Optional[int] = None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        if layer_idx is None:
            logger.warning_once(
                f"Instantiating {self.__class__.__name__} without passing `layer_idx` is not recommended and will "
                "to errors during the forward call, if caching is used. Please make sure to provide a `layer_idx` "
                "when creating this class."
            )

        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        # self.rope_theta = config.rope_theta
        self.is_causal = True
        # self.attention_dropout = config.attention_dropout

        if (self.head_dim * self.num_heads) != self.hidden_size:
            raise ValueError(
                f"hidden_size must be divisible by num_heads (got `hidden_size`: {self.hidden_size}"
                f" and `num_heads`: {self.num_heads})."
            )
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        # self.use_output_gate = config.use_output_gate
        use_output_gate =True
        use_decay = False
        fuse_norm = False
        gate_fn = 'swish'
        elementwise_affine = True
        use_short_conv = False
        conv_bias = True
        conv_size = 4
        self.conv_size = conv_size
        self.use_decay = use_decay
        self.use_output_gate = use_output_gate
        self.use_short_conv = use_short_conv
        if self.use_decay:
            self.decay_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
        if self.use_output_gate:
            self.g_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)

        # self.rotary_emb = Qwen2RotaryEmbedding(config=self.config)
        if use_short_conv:
            self.conv_size = conv_size
            self.q_conv1d = ShortConvolution(
                hidden_size=self.num_heads * self.head_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation='silu',
            )
            self.k_conv1d = ShortConvolution(
                hidden_size=self.num_key_value_heads * self.head_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation='silu',
            )
            self.v_conv1d = ShortConvolution(
                hidden_size=self.num_key_value_heads * self.head_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation='silu',
            )
        dim_head = self.head_dim
        self.dim_head = self.head_dim
        self.mergep=16
        self.chunksize=128
        recurr=8
        center_lenm=[128,128,128,128]
        self.center_lenm=center_lenm
        center_dim=[dim_head,dim_head,dim_head] 
        center_dim=[dim_head,dim_head,dim_head,dim_head] 
        # center_dim=[dim_head,dim_head]
        # self.Attention_MulticodebookR=MulticodebookR_RLA_2(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_serial(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_serial_heads2(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_serial_heads2kv(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_RLA_parallel_heads1(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        # self.Attention_MulticodebookR=MulticodebookR_out_ac6H_PL4_PLAfromMVA(input_dim=self.dim_head,output_dim=self.dim_head,nheads=self.num_key_value_heads,recurr=recurr,center_len=center_lenm,mergep=self.mergep,center_dim=center_dim,num_groups=self.num_key_value_groups,chunksize=self.chunksize)
        
        self.seg_len=16
        self.initt=0
        if gate_fn == 'swish' and fuse_norm and use_output_gate:
            self.g_norm_swish_gate = FusedRMSNormGated(
                hidden_size= self.head_dim,
                elementwise_affine=True,
                eps=1e-6,
            )
            self.fuse_norm_and_gate = True
        else:
            self.fuse_norm_and_gate = False
            self.g_norm = RMSNorm(
                hidden_size= self.head_dim,
                elementwise_affine=elementwise_affine,
            )
            self.gate_fn = ACT2FN[gate_fn]
        

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # will become mandatory in v4.46
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        bsz, q_len, _ = hidden_states.size()


        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)
        # print("hidden_states.shape:",hidden_states.shape)
        # print("query_states.shape:",query_states.shape)
        # print("key_states.shape:",key_states.shape)
        # print(use_cache)
        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        kv_seq_len = key_states.shape[-2]
        if position_embeddings is None:
            # cos, sin = self.rotary_emb(value_states, position_ids)
            pass
        else:
            cos, sin = position_embeddings
        # cos, sin = self.rotary_emb(key_states, seq_len=kv_seq_len)
        # key_states_nopos=key_states
        # query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids[...,:kv_seq_len])
        # query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        if past_key_values is not None:
            # cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}  # Specific to RoPE models
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

        # repeat k/v heads if n_kv_heads < n_heads
        # key_states = repeat_kv(key_states, self.num_key_value_groups)
        # value_states = repeat_kv(value_states, self.num_key_value_groups)
        # query_states, key_states = apply_rotary_pos_embpla(query_states, key_states, cos, sin, kv_seq_len)
        query_states = rearrange(query_states, 'b h n d -> b n (h d)')
        key_states = rearrange(key_states, 'b h n d -> b n (h d)')
        value_states = rearrange(value_states, 'b h n d -> b n (h d)')


        # if past_key_value is not None and use_cache:
        #     # sin and cos are specific to RoPE models; cache_position needed for the static cache
        #     cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
        #     # key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)
        #     last_state = past_key_value.get(self.layer_idx, None)
        
        # key_states = repeat_kv(key_states, self.num_key_value_groups)
        # value_states = repeat_kv(value_states, self.num_key_value_groups)
        cu_seqlens = None
        attention_mask = None
        if attention_mask is not None:
            indices, cu_seqlens, _ = get_unpad_data(attention_mask[:, -q_len:])
            hidden_states = index_first_axis(rearrange(hidden_states, "b s ... -> (b s) ..."), indices).unsqueeze(0)
        if self.use_short_conv:
            conv_state_q, conv_state_k, conv_state_v = None, None, None
            # if last_state is not None:
            #     conv_state_q, conv_state_k, conv_state_v = last_state['conv_state']
            query_states, conv_state_q = self.q_conv1d(
                x=query_states,
                cache=conv_state_q,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens
            )
            key_states, conv_state_k = self.k_conv1d(
                x=key_states,
                cache=conv_state_k,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens
            )
            value_states, conv_state_v = self.v_conv1d(
                x=value_states,
                cache=conv_state_v,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens
            )
            
        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, -1, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, -1, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)
        # kv_seq_len = key_states.shape[-2]
        # query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids[...,:kv_seq_len])
        # if self.use_decay:
        #     x_decay = self.decay_proj(hidden_states)
        #     x_decay = x_decay.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        # else:
        #     x_decay = None
        # attn_output, past_key_value_s=self.Attention_MulticodebookR(query_states.transpose(1, 2), key_states.transpose(1, 2), value_states.transpose(1, 2), key_states_nopos.transpose(1, 2), self.seg_len, use_cache, past_key_value)
        # attn_output, past_key_value_s=self.Attention_MulticodebookR(query_states, key_states, value_states, key_states, self.seg_len, False, None)
        # attn_output=flash_attn_func(query_states.transpose(1,2), key_states.transpose(1,2), value_states.transpose(1,2), causal=True, dropout_p=0.0)
        attn_output,attn_weights=forward_mss_local_inline_for_cccp_dttms(self,query_states,key_states,value_states,topklist=[8*4,4*4,4*4],patchsize=[16,64,256],w=64,mergep=1,flash_use=True)

        attn_output=attn_output.transpose(1,2)
        past_key_value_s=None
        if self.use_output_gate:
            g = self.g_proj(hidden_states)
            if self.fuse_norm_and_gate:
                g = rearrange(g, '... (h d) -> ... h d', d=self.head_dim)
                attn_output = rearrange(attn_output, 'b h n d -> b n h d')
                attn_output = self.g_norm_swish_gate(attn_output, g)
                attn_output = rearrange(attn_output, '... h d -> ... (h d)')
            else:
                attn_output = rearrange(attn_output, 'b h n d -> b n h d')
                attn_output = rearrange(self.g_norm(attn_output), '... h d -> ... (h d)')
                gate_o = self.gate_fn(g)
                gate_o = repeat(gate_o, 'b n (h 1 d) -> b n (h c d)', c=self.num_heads//self.num_key_value_heads, d=self.head_dim)
                attn_output = attn_output * gate_o
        else:
            attn_output = rearrange(self.g_norm(attn_output), '... h d -> ... (h d)')
        # attn_output = rearrange(attn_output,'b h n d -> b n (h d)')
        # attn_output = rearrange(attn_output,'b n h d -> b n (h d)')
        attn_output = self.o_proj(attn_output.to(self.o_proj.weight.dtype))

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_values

class Qwen2SdpaAttention(Qwen2Attention):
    """
    Qwen2 attention module using torch.nn.functional.scaled_dot_product_attention. This module inherits from
    `Qwen2Attention` as the weights of the module stays untouched. The only changes are on the forward pass to adapt to
    SDPA API.
    """

    # Adapted from Qwen2Attention.forward
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # will become mandatory in v4.46
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        if output_attentions:
            # TODO: Improve this warning with e.g. `model.config.attn_implementation = "manual"` once this is implemented.
            logger.warning_once(
                "Qwen2Model is using Qwen2SdpaAttention, but `torch.nn.functional.scaled_dot_product_attention` does not support `output_attentions=True`. Falling back to the manual attention implementation, "
                'but specifying the manual implementation will be required from Transformers version v5.0.0 onwards. This warning can be removed using the argument `attn_implementation="eager"` when loading the model.'
            )
            return super().forward(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_value,
                output_attentions=output_attentions,
                use_cache=use_cache,
            )

        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        if position_embeddings is None:
            logger.warning_once(
                "The attention layers in this model are transitioning from computing the RoPE embeddings internally "
                "through `position_ids` (2D tensor with the indexes of the tokens), to using externally computed "
                "`position_embeddings` (Tuple of tensors, containing cos and sin). In v4.46 `position_ids` will be "
                "removed and `position_embeddings` will be mandatory."
            )
            cos, sin = self.rotary_emb(value_states, position_ids)
        else:
            cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}  # Specific to RoPE models
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        causal_mask = attention_mask
        if attention_mask is not None:  # no matter the length, we just slice it
            causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]

        # SDPA with memory-efficient backend is currently (torch==2.1.2) bugged with non-contiguous inputs with custom attn_mask,
        # Reference: https://github.com/pytorch/pytorch/issues/112577.
        if query_states.device.type == "cuda" and attention_mask is not None:
            query_states = query_states.contiguous()
            key_states = key_states.contiguous()
            value_states = value_states.contiguous()

        # We dispatch to SDPA's Flash Attention or Efficient kernels via this `is_causal` if statement instead of an inline conditional assignment
        # in SDPA to support both torch.compile's dynamic shapes and full graph options. An inline conditional prevents dynamic shapes from compiling.
        # The q_len > 1 is necessary to match with AttentionMaskConverter.to_causal_4d that does not create a causal mask in case q_len == 1.
        is_causal = True if causal_mask is None and q_len > 1 else False

        attn_output = torch.nn.functional.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            attn_mask=causal_mask,
            dropout_p=self.attention_dropout if self.training else 0.0,
            is_causal=is_causal,
        )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(bsz, q_len, self.hidden_size)

        attn_output = self.o_proj(attn_output)

        return attn_output, None, past_key_value


QWEN2_ATTENTION_CLASSES = {
    "eager": Qwen2Attention,
    "flash_attention_2": Qwen2FlashAttention2,
    "sdpa": Qwen2SdpaAttention,
}


class Qwen2DecoderLayer(nn.Module):
    def __init__(self, config: Qwen2Config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size

        if config.sliding_window and config._attn_implementation != "flash_attention_2":
            logger.warning_once(
                f"Sliding Window Attention is enabled but not implemented for `{config._attn_implementation}`; "
                "unexpected results may be encountered."
            )
        # self.self_attn = QWEN2_ATTENTION_CLASSES[config._attn_implementation](config, layer_idx)
        # self.self_attn = Qwen2AttentionPLA(config, layer_idx)
        self.self_attn = Qwen2AttentionPLA_CPT(config, layer_idx)
        # self.self_attn = Qwen2AttentionPLA_flashattn(config, layer_idx)
        # self.self_attn = Qwen2AttentionPLA2(config, layer_idx)
        # self.self_attn = Qwen2AttentionPLA_flashattn(config, layer_idx)
        # self.self_attn = Qwen2Attention(config, layer_idx)

        self.mlp = Qwen2MLP(config)
        self.input_layernorm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Union[Cache, List[torch.FloatTensor]]] = None,
        output_attentions: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # will become mandatory in v4.46
        **kwargs,
    ) -> Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]]:
        """
        Args:
            hidden_states (`torch.FloatTensor`): input to the layer of shape `(batch, seq_len, embed_dim)`
            attention_mask (`torch.FloatTensor`, *optional*): attention mask of size
                `(batch, sequence_length)` where padding elements are indicated by 0.
            output_attentions (`bool`, *optional*):
                Whether or not to return the attentions tensors of all attention layers. See `attentions` under
                returned tensors for more detail.
            use_cache (`bool`, *optional*):
                If set to `True`, `past_key_values` key value states are returned and can be used to speed up decoding
                (see `past_key_values`).
            past_key_value (`Tuple(torch.FloatTensor)`, *optional*): cached past key and value projection states
            cache_position (`torch.LongTensor` of shape `(sequence_length)`, *optional*):
                Indices depicting the position of the input sequence tokens in the sequence.
            position_embeddings (`Tuple[torch.FloatTensor, torch.FloatTensor]`, *optional*):
                Tuple containing the cosine and sine positional embeddings of shape `(batch_size, seq_len, head_dim)`,
                with `head_dim` being the embedding dimension of each attention head.
            kwargs (`dict`, *optional*):
                Arbitrary kwargs to be ignored, used for FSDP and other methods that injects code
                into the model
        """

        residual = hidden_states

        hidden_states = self.input_layernorm(hidden_states)

        # Self Attention
        hidden_states, self_attn_weights, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        outputs = (hidden_states,)

        if output_attentions:
            outputs += (self_attn_weights,)

        if use_cache:
            outputs += (present_key_value,)

        return outputs


QWEN2_START_DOCSTRING = r"""
    This model inherits from [`PreTrainedModel`]. Check the superclass documentation for the generic methods the
    library implements for all its model (such as downloading or saving, resizing the input embeddings, pruning heads
    etc.)

    This model is also a PyTorch [torch.nn.Module](https://pytorch.org/docs/stable/nn.html#torch.nn.Module) subclass.
    Use it as a regular PyTorch Module and refer to the PyTorch documentation for all matter related to general usage
    and behavior.

    Parameters:
        config ([`Qwen2Config`]):
            Model configuration class with all the parameters of the model. Initializing with a config file does not
            load the weights associated with the model, only the configuration. Check out the
            [`~PreTrainedModel.from_pretrained`] method to load the model weights.
"""


# @add_start_docstrings(
#     "The bare Qwen2 Model outputting raw hidden-states without any specific head on top.",
#     QWEN2_START_DOCSTRING,
# )
class Qwen2PreTrainedModel(PreTrainedModel):
    config_class = Qwen2Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Qwen2DecoderLayer"]
    _skip_keys_device_placement = "past_key_values"
    _supports_flash_attn_2 = True
    _supports_sdpa = True
    _supports_cache_class = True
    _supports_quantized_cache = True
    _supports_static_cache = True

    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()


QWEN2_INPUTS_DOCSTRING = r"""
    Args:
        input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
            Indices of input sequence tokens in the vocabulary. Padding will be ignored by default should you provide
            it.

            Indices can be obtained using [`AutoTokenizer`]. See [`PreTrainedTokenizer.encode`] and
            [`PreTrainedTokenizer.__call__`] for details.

            [What are input IDs?](../glossary#input-ids)
        attention_mask (`torch.Tensor` of shape `(batch_size, sequence_length)`, *optional*):
            Mask to avoid performing attention on padding token indices. Mask values selected in `[0, 1]`:

            - 1 for tokens that are **not masked**,
            - 0 for tokens that are **masked**.

            [What are attention masks?](../glossary#attention-mask)

            Indices can be obtained using [`AutoTokenizer`]. See [`PreTrainedTokenizer.encode`] and
            [`PreTrainedTokenizer.__call__`] for details.

            If `past_key_values` is used, optionally only the last `decoder_input_ids` have to be input (see
            `past_key_values`).

            If you want to change padding behavior, you should read [`modeling_opt._prepare_decoder_attention_mask`]
            and modify to your needs. See diagram 1 in [the paper](https://arxiv.org/abs/1910.13461) for more
            information on the default strategy.

            - 1 indicates the head is **not masked**,
            - 0 indicates the head is **masked**.
        position_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Indices of positions of each input sequence tokens in the position embeddings. Selected in the range `[0,
            config.n_positions - 1]`.

            [What are position IDs?](../glossary#position-ids)
        past_key_values (`Cache` or `tuple(tuple(torch.FloatTensor))`, *optional*):
            Pre-computed hidden-states (key and values in the self-attention blocks and in the cross-attention
            blocks) that can be used to speed up sequential decoding. This typically consists in the `past_key_values`
            returned by the model at a previous stage of decoding, when `use_cache=True` or `config.use_cache=True`.

            Two formats are allowed:
            - a [`~cache_utils.Cache`] instance, see our
            [kv cache guide](https://huggingface.co/docs/transformers/en/kv_cache);
            - Tuple of `tuple(torch.FloatTensor)` of length `config.n_layers`, with each tuple having 2 tensors of
            shape `(batch_size, num_heads, sequence_length, embed_size_per_head)`). This is also known as the legacy
            cache format.

            The model will output the same cache format that is fed as input. If no `past_key_values` are passed, the
            legacy cache format will be returned.

            If `past_key_values` are used, the user can optionally input only the last `input_ids` (those that don't
            have their past key value states given to this model) of shape `(batch_size, 1)` instead of all `input_ids`
            of shape `(batch_size, sequence_length)`.
        inputs_embeds (`torch.FloatTensor` of shape `(batch_size, sequence_length, hidden_size)`, *optional*):
            Optionally, instead of passing `input_ids` you can choose to directly pass an embedded representation. This
            is useful if you want more control over how to convert `input_ids` indices into associated vectors than the
            model's internal embedding lookup matrix.
        use_cache (`bool`, *optional*):
            If set to `True`, `past_key_values` key value states are returned and can be used to speed up decoding (see
            `past_key_values`).
        output_attentions (`bool`, *optional*):
            Whether or not to return the attentions tensors of all attention layers. See `attentions` under returned
            tensors for more detail.
        output_hidden_states (`bool`, *optional*):
            Whether or not to return the hidden states of all layers. See `hidden_states` under returned tensors for
            more detail.
        return_dict (`bool`, *optional*):
            Whether or not to return a [`~utils.ModelOutput`] instead of a plain tuple.
        cache_position (`torch.LongTensor` of shape `(sequence_length)`, *optional*):
            Indices depicting the position of the input sequence tokens in the sequence. Contrarily to `position_ids`,
            this tensor is not affected by padding. It is used to update the cache in the correct position and to infer
            the complete sequence length.
"""


# @add_start_docstrings(
#     "The bare Qwen2 Model outputting raw hidden-states without any specific head on top.",
#     QWEN2_START_DOCSTRING,
# )
class Qwen2Model(Qwen2PreTrainedModel):
    """
    Transformer decoder consisting of *config.num_hidden_layers* layers. Each layer is a [`Qwen2DecoderLayer`]

    Args:
        config: Qwen2Config
    """

    def __init__(self, config: Qwen2Config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [Qwen2DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self._attn_implementation = config._attn_implementation
        self.norm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen2RotaryEmbedding(config=config)

        self.gradient_checkpointing = False
        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    # @add_start_docstrings_to_model_forward(QWEN2_INPUTS_DOCSTRING)
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Union[Cache, List[torch.FloatTensor]]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
    ) -> Union[Tuple, BaseModelOutputWithPast]:
        # use_cache=False
        # past_key_values=None
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache

        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError(
                "You cannot specify both input_ids and inputs_embeds at the same time, and must specify either one"
            )

        if self.gradient_checkpointing and self.training:
            if use_cache:
                logger.warning_once(
                    "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`..."
                )
                use_cache = False

        # kept for BC (non `Cache` `past_key_values` inputs)
        return_legacy_cache = False
        if use_cache and not isinstance(past_key_values, Cache):
            past_key_values = Cache.from_legacy_cache(past_key_values)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        # causal_mask = self._update_causal_mask(
        #     attention_mask, inputs_embeds, cache_position, past_key_values, output_attentions
        # )
        causal_mask = attention_mask

        hidden_states = inputs_embeds

        # create position embeddings to be shared across the decoder layers
        # position_embeddings = self.rotary_emb(hidden_states, position_ids)
        position_embeddings = None

        # decoder layers
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        next_decoder_cache = past_key_values

        for decoder_layer in self.layers:
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            # if self.gradient_checkpointing and self.training:
            if self.training:
                # use_cache = False
                # layer_outputs = self._gradient_checkpointing_func(
                layer_outputs = torch.utils.checkpoint.checkpoint(
                    decoder_layer.__call__,
                    hidden_states,
                    causal_mask,
                    position_ids,
                    past_key_values,
                    output_attentions,
                    use_cache,
                    cache_position,
                    position_embeddings,
                )
            else:
                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                    cache_position=cache_position,
                    position_embeddings=position_embeddings,
                )

            hidden_states = layer_outputs[0]

            if use_cache:
                next_decoder_cache = layer_outputs[2 if output_attentions else 1]

            if output_attentions:
                all_self_attns += (layer_outputs[1],)

        hidden_states = self.norm(hidden_states)

        # add hidden states from the last decoder layer
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        next_cache = next_decoder_cache if use_cache else None
        if return_legacy_cache:
            next_cache = next_cache.to_legacy_cache()

        # next_cache=None
        if not return_dict:
            return tuple(v for v in [hidden_states, next_cache, all_hidden_states, all_self_attns] if v is not None)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )

    # Copied from transformers.models.llama.modeling_llama.LlamaModel._update_causal_mask
    def _update_causal_mask(
        self,
        attention_mask: torch.Tensor,
        input_tensor: torch.Tensor,
        cache_position: torch.Tensor,
        past_key_values: Cache,
        output_attentions: bool,
    ):
        if self.config._attn_implementation == "flash_attention_2":
            if attention_mask is not None and 0.0 in attention_mask:
                return attention_mask
            return None

        # For SDPA, when possible, we will rely on its `is_causal` argument instead of its `attn_mask` argument, in
        # order to dispatch on Flash Attention 2. This feature is not compatible with static cache, as SDPA will fail
        # to infer the attention mask.
        past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
        using_static_cache = isinstance(past_key_values, Cache)

        # When output attentions is True, sdpa implementation's forward method calls the eager implementation's forward
        if self.config._attn_implementation == "sdpa" and not using_static_cache and not output_attentions:
            if AttentionMaskConverter._ignore_causal_mask_sdpa(
                attention_mask,
                inputs_embeds=input_tensor,
                past_key_values_length=past_seen_tokens,
                is_training=self.training,
            ):
                return None

        dtype, device = input_tensor.dtype, input_tensor.device
        min_dtype = torch.finfo(dtype).min
        sequence_length = input_tensor.shape[1]
        if using_static_cache:
            target_length = past_key_values.get_max_length()
        else:
            target_length = (
                attention_mask.shape[-1]
                if isinstance(attention_mask, torch.Tensor)
                else past_seen_tokens + sequence_length + 1
            )

        # In case the provided `attention` mask is 2D, we generate a causal mask here (4D).
        causal_mask = _prepare_4d_causal_attention_mask_with_cache_position(
            attention_mask,
            sequence_length=sequence_length,
            target_length=target_length,
            dtype=dtype,
            device=device,
            min_dtype=min_dtype,
            cache_position=cache_position,
            batch_size=input_tensor.shape[0],
        )

        if (
            self.config._attn_implementation == "sdpa"
            and attention_mask is not None
            and attention_mask.device.type == "cuda"
            and not output_attentions
        ):
            # Attend to all tokens in fully masked rows in the causal_mask, for example the relevant first rows when
            # using left padding. This is required by F.scaled_dot_product_attention memory-efficient attention path.
            # Details: https://github.com/pytorch/pytorch/issues/110213
            causal_mask = AttentionMaskConverter._unmask_unattended(causal_mask, min_dtype)

        return causal_mask


class Qwen2ForCausalLM(Qwen2PreTrainedModel, GenerationMixin):
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config):
        super().__init__(config)
        self.model = Qwen2Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def set_decoder(self, decoder):
        self.model = decoder

    def get_decoder(self):
        return self.model

    def generate_f(self, *args, **kwargs):
        try:
            return super().generate(*args, **kwargs)
        except AttributeError as exception:
            if 'past_key_values' in str(exception):
                raise AttributeError(
                    f"You tried to call `generate` with a decoding strategy that manipulates `past_key_values`, "
                    f"which is not supported for {self.__class__.__name__}. "
                    f"Try another generation strategy instead. "
                    f"For the available generation strategies, check this doc: "
                    f"https://huggingface.co/docs/transformers/en/generation_strategies#decoding-strategies"
                )
            else:
                raise exception
    
    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        cache_position=None,
        position_ids=None,
        use_cache=True,
        num_logits_to_keep=None,
        **kwargs,
    ):
        # If we have cache: let's slice `input_ids` through `cache_position`, to keep only the unprocessed tokens
        # Exception 1: when passing input_embeds, input_ids may be missing entries
        # Exception 2: some generation methods do special slicing of input_ids, so we don't need to do it here
        if past_key_values is not None:
            if inputs_embeds is not None:  # Exception 1
                input_ids = input_ids[:, -cache_position.shape[0] :]
            elif input_ids.shape[1] != cache_position.shape[0]:  # Default case (the "else", a no op, is Exception 2)
                input_ids = input_ids[:, cache_position]

        # if past_key_values is not None:
        #     # inputs_embeds = None
        #     input_ids = input_ids[:, -1:]
        if attention_mask is not None and position_ids is None:
            # create position_ids on the fly for batch generation
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            if past_key_values:
                position_ids = position_ids[:, -input_ids.shape[1] :]

                # This `clone` call is needed to avoid recapturing cuda graphs with `torch.compile`'s  `mode="reduce-overhead`, as otherwise the input `position_ids` would have various stride during the decoding. Here, simply using `.contiguous()` is not sufficient as in the batch size = 1 case, `position_ids` is already contiguous but with varying stride which retriggers a capture.
                position_ids = position_ids.clone(memory_format=torch.contiguous_format)

        # if `inputs_embeds` are passed, we only want to use them in the 1st generation step
        if inputs_embeds is not None and cache_position[0] == 0:
            model_inputs = {"inputs_embeds": inputs_embeds, "input_ids": None}
        else:
            # The clone here is for the same reason as for `position_ids`.
            model_inputs = {"input_ids": input_ids.clone(memory_format=torch.contiguous_format), "inputs_embeds": None}

        # if isinstance(past_key_values, Cache) and attention_mask.ndim == 2:
        #     if model_inputs["inputs_embeds"] is not None:
        #         batch_size, sequence_length, _ = model_inputs["inputs_embeds"].shape
        #         device = model_inputs["inputs_embeds"].device
        #     else:
        #         batch_size, sequence_length = model_inputs["input_ids"].shape
        #         device = model_inputs["input_ids"].device

        #     dtype = self.lm_head.weight.dtype
        #     min_dtype = torch.finfo(dtype).min

        #     attention_mask = _prepare_4d_causal_attention_mask_with_cache_position(
        #         attention_mask,
        #         sequence_length=sequence_length,
        #         target_length=past_key_values.get_max_length(),
        #         dtype=dtype,
        #         device=device,
        #         min_dtype=min_dtype,
        #         cache_position=cache_position,
        #         batch_size=batch_size,
        #     )

        if num_logits_to_keep is not None:
            model_inputs["num_logits_to_keep"] = num_logits_to_keep

        model_inputs.update(
            {
                "position_ids": position_ids,
                "cache_position": cache_position,
                "past_key_values": past_key_values,
                "use_cache": use_cache,
                "attention_mask": attention_mask,
            }
        )
        return model_inputs


    
    def prepare_inputs_for_generation_gsa(
        self,
        input_ids: torch.LongTensor = None,
        past_key_values: Optional[Union[Cache, List[torch.FloatTensor]]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        use_cache: bool = True,
        num_logits_to_keep: Optional[int] = 0,
        **kwargs
    ):
        # only last token for `inputs_ids` if the `past_key_values` is passed along.
        if past_key_values is not None:
            input_ids = input_ids[:, -1:]
        # if `inputs_embeds` are passed, we only want to use them in the 1st generation step
        if inputs_embeds is not None and past_key_values is None:
            model_inputs = {'inputs_embeds': inputs_embeds}
        else:
            # The `contiguous()` here is necessary to have a static stride during decoding. torchdynamo otherwise
            # recompiles graphs as the stride of the inputs is a guard.
            # Ref: https://github.com/huggingface/transformers/pull/29114
            # TODO: use `next_tokens` directly instead.
            model_inputs = {'input_ids': input_ids.contiguous()}

        if num_logits_to_keep is not None:
            model_inputs['num_logits_to_keep'] = num_logits_to_keep

        model_inputs.update({
            'past_key_values': past_key_values,
            'use_cache': use_cache,
            'attention_mask': attention_mask,
            'num_logits_to_keep': num_logits_to_keep,
        })
        return model_inputs


    # @add_start_docstrings_to_model_forward(QWEN2_INPUTS_DOCSTRING)
    # @replace_return_docstrings(output_type=CausalLMOutputWithPast, config_class=_CONFIG_FOR_DOC)
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Union[Cache, List[torch.FloatTensor]]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        num_logits_to_keep: int = 0,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        r"""
        Args:
            labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
                Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
                config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
                (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.

            num_logits_to_keep (`int`, *optional*):
                Calculate logits for the last `num_logits_to_keep` tokens. If `0`, calculate logits for all
                `input_ids` (special case). Only last token logits are needed for generation, and calculating them only for that
                token can save memory, which becomes pretty significant for long sequences or large vocabulary size.

        Returns:

        Example:

        ```python
        >>> from transformers import AutoTokenizer, Qwen2ForCausalLM

        >>> model = Qwen2ForCausalLM.from_pretrained(PATH_TO_CONVERTED_WEIGHTS)
        >>> tokenizer = AutoTokenizer.from_pretrained(PATH_TO_CONVERTED_TOKENIZER)

        >>> prompt = "Hey, are you conscious? Can you talk to me?"
        >>> inputs = tokenizer(prompt, return_tensors="pt")

        >>> # Generate
        >>> generate_ids = model.generate(inputs.input_ids, max_length=30)
        >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        "Hey, are you conscious? Can you talk to me?\nI'm not conscious, but I can talk to you."
        ```"""

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
        )

        hidden_states = outputs[0]
        if labels is None and not is_torchdynamo_compiling():
            logger.warning_once(
                "Starting from v4.46, the `logits` model output will have the same type as the model (except at train time, where it will always be FP32)"
            )
        # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
        # TODO: remove the float() operation in v4.46
        logits = self.lm_head(hidden_states[:, -num_logits_to_keep:, :])
        # logits = self.lm_head(hidden_states)
        loss = None
        if labels is not None:
            # Upcast to float if we need to compute the loss to avoid potential precision issues
            logits = logits
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # Flatten the tokens
            loss_fct = CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.config.vocab_size)
            shift_labels = shift_labels.view(-1)
            # Enable model parallelism
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    # Copied from transformers.models.llama.modeling_llama.LlamaForCausalLM.prepare_inputs_for_generation
    def prepare_inputs_for_generation_qwen(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        cache_position=None,
        position_ids=None,
        use_cache=True,
        num_logits_to_keep=None,
        **kwargs,
    ):
        # If we have cache: let's slice `input_ids` through `cache_position`, to keep only the unprocessed tokens
        # Exception 1: when passing input_embeds, input_ids may be missing entries
        # Exception 2: some generation methods do special slicing of input_ids, so we don't need to do it here
        if past_key_values is not None:
            if inputs_embeds is not None:  # Exception 1
                input_ids = input_ids[:, -cache_position.shape[0] :]
            elif input_ids.shape[1] != cache_position.shape[0]:  # Default case (the "else", a no op, is Exception 2)
                input_ids = input_ids[:, cache_position]

        if attention_mask is not None and position_ids is None:
            # create position_ids on the fly for batch generation
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            if past_key_values:
                position_ids = position_ids[:, -input_ids.shape[1] :]

                # This `clone` call is needed to avoid recapturing cuda graphs with `torch.compile`'s  `mode="reduce-overhead`, as otherwise the input `position_ids` would have various stride during the decoding. Here, simply using `.contiguous()` is not sufficient as in the batch size = 1 case, `position_ids` is already contiguous but with varying stride which retriggers a capture.
                position_ids = position_ids.clone(memory_format=torch.contiguous_format)

        # if `inputs_embeds` are passed, we only want to use them in the 1st generation step
        if inputs_embeds is not None and cache_position[0] == 0:
            model_inputs = {"inputs_embeds": inputs_embeds, "input_ids": None}
        else:
            # The clone here is for the same reason as for `position_ids`.
            model_inputs = {"input_ids": input_ids.clone(memory_format=torch.contiguous_format), "inputs_embeds": None}

        if isinstance(past_key_values, Cache) and attention_mask.ndim == 2:
            if model_inputs["inputs_embeds"] is not None:
                batch_size, sequence_length, _ = model_inputs["inputs_embeds"].shape
                device = model_inputs["inputs_embeds"].device
            else:
                batch_size, sequence_length = model_inputs["input_ids"].shape
                device = model_inputs["input_ids"].device

            dtype = self.lm_head.weight.dtype
            min_dtype = torch.finfo(dtype).min

            attention_mask = _prepare_4d_causal_attention_mask_with_cache_position(
                attention_mask,
                sequence_length=sequence_length,
                target_length=past_key_values.get_max_length(),
                dtype=dtype,
                device=device,
                min_dtype=min_dtype,
                cache_position=cache_position,
                batch_size=batch_size,
            )

        if num_logits_to_keep is not None:
            model_inputs["num_logits_to_keep"] = num_logits_to_keep

        model_inputs.update(
            {
                "position_ids": position_ids,
                "cache_position": cache_position,
                "past_key_values": past_key_values,
                "use_cache": use_cache,
                "attention_mask": attention_mask,
            }
        )
        return model_inputs


@add_start_docstrings(
    """
    The Qwen2 Model transformer with a sequence classification head on top (linear layer).

    [`Qwen2ForSequenceClassification`] uses the last token in order to do the classification, as other causal models
    (e.g. GPT-2) do.

    Since it does classification on the last token, it requires to know the position of the last token. If a
    `pad_token_id` is defined in the configuration, it finds the last token that is not a padding token in each row. If
    no `pad_token_id` is defined, it simply takes the last value in each row of the batch. Since it cannot guess the
    padding tokens when `inputs_embeds` are passed instead of `input_ids`, it does the same (take the last value in
    each row of the batch).
    """,
    QWEN2_START_DOCSTRING,
)
class Qwen2ForSequenceClassification(Qwen2PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.model = Qwen2Model(config)
        self.score = nn.Linear(config.hidden_size, self.num_labels, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    @add_start_docstrings_to_model_forward(QWEN2_INPUTS_DOCSTRING)
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, SequenceClassifierOutputWithPast]:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size,)`, *optional*):
            Labels for computing the sequence classification/regression loss. Indices should be in `[0, ...,
            config.num_labels - 1]`. If `config.num_labels == 1` a regression loss is computed (Mean-Square loss), If
            `config.num_labels > 1` a classification loss is computed (Cross-Entropy).
        """
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        transformer_outputs = self.model(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        hidden_states = transformer_outputs[0]
        logits = self.score(hidden_states)

        if input_ids is not None:
            batch_size = input_ids.shape[0]
        else:
            batch_size = inputs_embeds.shape[0]

        if self.config.pad_token_id is None and batch_size != 1:
            raise ValueError("Cannot handle batch sizes > 1 if no padding token is defined.")
        if self.config.pad_token_id is None:
            sequence_lengths = -1
        else:
            if input_ids is not None:
                # if no pad token found, use modulo instead of reverse indexing for ONNX compatibility
                sequence_lengths = torch.eq(input_ids, self.config.pad_token_id).int().argmax(-1) - 1
                sequence_lengths = sequence_lengths % input_ids.shape[-1]
                sequence_lengths = sequence_lengths.to(logits.device)
            else:
                sequence_lengths = -1

        pooled_logits = logits[torch.arange(batch_size, device=logits.device), sequence_lengths]

        loss = None
        if labels is not None:
            labels = labels.to(logits.device)
            if self.config.problem_type is None:
                if self.num_labels == 1:
                    self.config.problem_type = "regression"
                elif self.num_labels > 1 and (labels.dtype == torch.long or labels.dtype == torch.int):
                    self.config.problem_type = "single_label_classification"
                else:
                    self.config.problem_type = "multi_label_classification"

            if self.config.problem_type == "regression":
                loss_fct = MSELoss()
                if self.num_labels == 1:
                    loss = loss_fct(pooled_logits.squeeze(), labels.squeeze())
                else:
                    loss = loss_fct(pooled_logits, labels)
            elif self.config.problem_type == "single_label_classification":
                loss_fct = CrossEntropyLoss()
                loss = loss_fct(pooled_logits.view(-1, self.num_labels), labels.view(-1))
            elif self.config.problem_type == "multi_label_classification":
                loss_fct = BCEWithLogitsLoss()
                loss = loss_fct(pooled_logits, labels)
        if not return_dict:
            output = (pooled_logits,) + transformer_outputs[1:]
            return ((loss,) + output) if loss is not None else output

        return SequenceClassifierOutputWithPast(
            loss=loss,
            logits=pooled_logits,
            past_key_values=transformer_outputs.past_key_values,
            hidden_states=transformer_outputs.hidden_states,
            attentions=transformer_outputs.attentions,
        )


@add_start_docstrings(
    """
    The Qwen2 Model transformer with a token classification head on top (a linear layer on top of the hidden-states
    output) e.g. for Named-Entity-Recognition (NER) tasks.
    """,
    QWEN2_START_DOCSTRING,
)
# Copied from transformers.models.llama.modeling_llama.LlamaForTokenClassification with Llama->Qwen2, LLAMA->QWEN2
class Qwen2ForTokenClassification(Qwen2PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.model = Qwen2Model(config)
        if getattr(config, "classifier_dropout", None) is not None:
            classifier_dropout = config.classifier_dropout
        elif getattr(config, "hidden_dropout", None) is not None:
            classifier_dropout = config.hidden_dropout
        else:
            classifier_dropout = 0.1
        self.dropout = nn.Dropout(classifier_dropout)
        self.score = nn.Linear(config.hidden_size, config.num_labels)

        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    @add_start_docstrings_to_model_forward(QWEN2_INPUTS_DOCSTRING)
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, TokenClassifierOutput]:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size,)`, *optional*):
            Labels for computing the sequence classification/regression loss. Indices should be in `[0, ...,
            config.num_labels - 1]`. If `config.num_labels == 1` a regression loss is computed (Mean-Square loss), If
            `config.num_labels > 1` a classification loss is computed (Cross-Entropy).
        """
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        outputs = self.model(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        sequence_output = outputs[0]
        sequence_output = self.dropout(sequence_output)
        logits = self.score(sequence_output)

        loss = None
        if labels is not None:
            loss_fct = CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))

        if not return_dict:
            output = (logits,) + outputs[2:]
            return ((loss,) + output) if loss is not None else output

        return TokenClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )
