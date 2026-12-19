"""Independent, disabled-by-default Nano decode operator experiments.

The joint RoPE and grouped-query formulations are adapted from the inspected
caibinghao Nano experiment. This implementation adds explicit F210 mask,
merged-weight, eval-mode and cache guards; it never replaces beam search or
DynamicCache. It preserves precision and FP32 attention softmax.
"""
from __future__ import annotations

import torch
from torch import nn
from .npu_ops import PackedQwenAttention, _validate_packable_linears


def joint_rotary(query, key, cosine, sine):
    """Apply the same RoPE operation once to concatenated Q/K head axes."""
    from transformers.models.qwen3.modeling_qwen3 import rotate_half

    if (query.ndim != 4 or key.ndim != 4
            or query.shape[0] != key.shape[0]
            or query.shape[2:] != key.shape[2:]
            or query.dtype != key.dtype or query.device != key.device):
        raise ValueError("Joint RoPE needs matching Q/K batch, sequence, width, dtype and device")
    heads = query.shape[1]
    joined = torch.cat((query, key), dim=1)
    rotated = joined * cosine.unsqueeze(1) + rotate_half(joined) * sine.unsqueeze(1)
    return rotated[:, :heads], rotated[:, heads:]


def grouped_attention_forward(module, query, key, value, attention_mask,
                              *, scaling=None, dropout=0.0, **kwargs):
    """Avoid repeat_kv while retaining eager attention's per-row equations.

    Only head-broadcast additive masks [B|1,1,Q|1,K] are accepted. Arbitrary
    per-head masks need a different reshape and must not silently broadcast.
    B is unrestricted: shared prefill B=1 and ordinary beam=4 both work.
    """
    if module.training or dropout != 0.0:
        raise ValueError("Grouped attention is an eval-only, zero-dropout experiment")
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError("Grouped attention expects four-dimensional Q/K/V")
    batch, heads, queries, width = query.shape
    kv_heads = key.shape[1]
    keys = key.shape[-2]
    if (kv_heads == 0 or heads % kv_heads
            or key.shape != value.shape or key.shape[0] != batch
            or key.shape[-1] != width
            or query.dtype != key.dtype or query.dtype != value.dtype
            or query.device != key.device or query.device != value.device):
        raise ValueError("Grouped attention needs compatible Q/K/V and integral GQA groups")
    groups = heads // kv_heads
    if groups != module.num_key_value_groups:
        raise ValueError("Grouped attention head ratio differs from the model configuration")
    if attention_mask is not None:
        if (attention_mask.ndim != 4 or attention_mask.shape[1] != 1
                or attention_mask.shape[0] not in (1, batch)
                or attention_mask.shape[2] not in (1, queries)
                or attention_mask.shape[3] < keys
                or not torch.is_floating_point(attention_mask)):
            raise ValueError("Grouped attention requires a head-broadcast additive mask [B|1,1,Q|1,K]")
    scale = module.scaling if scaling is None else scaling
    grouped = query.reshape(batch, kv_heads, groups * queries, width)
    scores = torch.matmul(grouped, key.transpose(-2, -1)) * scale
    scores = scores.reshape(batch, kv_heads, groups, queries, keys)
    if attention_mask is not None:
        scores = scores + attention_mask[:, :, :, :keys].unsqueeze(1)
    probabilities = torch.nn.functional.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
    result = torch.matmul(probabilities.reshape(batch, kv_heads, groups * queries, keys), value)
    result = result.reshape(batch, heads, queries, width).transpose(1, 2).contiguous()
    return result, probabilities.reshape(batch, heads, queries, keys)


def _validate_attention(original):
    if isinstance(original, QwenAttentionVariant):
        raise ValueError("Restore the original attention before installing another variant")
    if original.training:
        raise ValueError("Nano attention variants require eval mode")
    if getattr(original.config, "_attn_implementation", None) != "eager":
        raise ValueError("Nano attention variants require the eager baseline")
    if getattr(original, "sliding_window", None) is not None:
        raise ValueError("Nano attention variants require full attention")
    if not isinstance(original, PackedQwenAttention):
        _validate_packable_linears([original.q_proj, original.k_proj, original.v_proj])


class QwenAttentionVariant(nn.Module):
    """Keep the original projections/norms and ordinary HF cache semantics."""
    def __init__(self, original, *, joint_rotary=False, grouped_attention=False):
        super().__init__()
        _validate_attention(original)
        self.original = original
        self.use_joint_rotary = bool(joint_rotary)
        self.use_grouped_attention = bool(grouped_attention)
        for name in ("config", "layer_idx", "head_dim", "num_key_value_groups",
                     "scaling", "attention_dropout", "is_causal", "sliding_window"):
            setattr(self, name, getattr(original, name))

    def forward(self, hidden_states, position_embeddings, attention_mask=None,
                past_key_values=None, cache_position=None, **kwargs):
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, eager_attention_forward

        original = self.original
        shape = (*hidden_states.shape[:-1], -1, self.head_dim)
        if isinstance(original, PackedQwenAttention):
            q, k, v = original.qkv(hidden_states).split(original.widths, dim=-1)
        else:
            q, k, v = (original.q_proj(hidden_states), original.k_proj(hidden_states),
                       original.v_proj(hidden_states))
        q = original.q_norm(q.reshape(shape)).transpose(1, 2)
        k = original.k_norm(k.reshape(shape)).transpose(1, 2)
        v = v.reshape(shape).transpose(1, 2)
        cosine, sine = position_embeddings
        if self.use_joint_rotary:
            q, k = joint_rotary(q, k, cosine, sine)
        else:
            q, k = apply_rotary_pos_emb(q, k, cosine, sine)
        if past_key_values is not None:
            k, v = past_key_values.update(k, v, self.layer_idx,
                {"sin": sine, "cos": cosine, "cache_position": cache_position})
        function = grouped_attention_forward if self.use_grouped_attention else eager_attention_forward
        result, weights = function(self, q, k, v, attention_mask,
            dropout=0.0, scaling=self.scaling, sliding_window=self.sliding_window, **kwargs)
        result = result.reshape(*hidden_states.shape[:-1], -1).contiguous()
        return original.o_proj(result), weights


def install_decode_attention_variant(nano, *, joint_rotary=False, grouped_attention=False):
    """Return installed layer count; false/false leaves all modules untouched.

    Install after optional projection packing. No tensors/weights are copied
    during installation. Caller may retain and restore original attention
    modules for an in-process A/B, or restart with both flags disabled.
    """
    if not joint_rotary and not grouped_attention:
        return 0
    if getattr(nano.llm, "peft_config", None):
        raise ValueError("Nano attention variants require merged LoRA weights")
    layers = list(nano.llm.model.layers)
    if not layers:
        raise ValueError("No Nano decoder layers found")
    for layer in layers:
        _validate_attention(layer.self_attn)
    replacements = [(layer, layer.self_attn,
        QwenAttentionVariant(layer.self_attn, joint_rotary=joint_rotary,
                             grouped_attention=grouped_attention).eval()) for layer in layers]
    try:
        for layer, _, replacement in replacements:
            layer.self_attn = replacement
    except BaseException:
        for layer, original, _ in replacements:
            layer.self_attn = original
        raise
    return len(replacements)
