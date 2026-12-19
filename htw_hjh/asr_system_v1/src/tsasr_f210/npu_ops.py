"""NPU operator decompositions for Ascend 310B binary kernels."""
import os
import torch
from torch import nn
from .nano_profile import current_profile, profile_span


def _beam_cpu(value):
    if not isinstance(value, torch.Tensor):
        return value
    if current_profile() is None:
        return value.cpu()
    with profile_span("beam_d2h_copy_and_wait"):
        return value.cpu()


def _beam_device(value, device):
    if current_profile() is None:
        return value.to(device)
    with profile_span("beam_h2d_copy_and_dispatch"):
        return value.to(device)


class DecomposedGroupNorm(nn.Module):
    """GroupNorm equation using reduction kernels available on 310B."""
    def __init__(self, original):
        super().__init__()
        self.num_groups = original.num_groups
        self.eps = original.eps
        self.weight = original.weight
        self.bias = original.bias

    def forward(self, value):
        grouped = value.float().reshape(value.shape[0], self.num_groups, -1)
        centered = grouped - grouped.mean(-1, keepdim=True)
        result = centered * (centered.square().mean(-1, keepdim=True) + self.eps).rsqrt()
        result = result.reshape(value.shape)
        if self.weight is not None:
            shape = (1, -1) + (1,) * (value.ndim - 2)
            result = result * self.weight.float().view(shape) + self.bias.float().view(shape)
        return result.to(value.dtype)


class DecomposedBatchNorm(nn.Module):
    """Frozen inference BatchNorm without the unavailable 310B native kernel."""
    def __init__(self, original):
        super().__init__()
        if original.training or not original.track_running_stats:
            raise ValueError('Only frozen BatchNorm with running statistics is supported')
        self.weight, self.bias = original.weight, original.bias
        scale = (original.running_var.float() + original.eps).rsqrt()
        offset = -original.running_mean.float() * scale
        if original.affine:
            offset = offset * original.weight.float() + original.bias.float()
            scale = scale * original.weight.float()
        self.register_buffer('scale', scale.detach())
        self.register_buffer('offset', offset.detach())

    def forward(self, value):
        shape = (1, -1) + (1,) * (value.ndim - 2)
        return (value.float() * self.scale.view(shape) + self.offset.view(shape)).to(value.dtype)


def replace_batch_norm(model):
    for name, module in list(model.named_children()):
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            setattr(model, name, DecomposedBatchNorm(module))
        else:
            replace_batch_norm(module)


class DecomposedStatsPool(nn.Module):
    def forward(self, value):
        data = value.float()
        mean = data.mean(-1, keepdim=True)
        variance = (data - mean).square().sum(-1) / (data.shape[-1] - 1)
        return torch.cat([mean.squeeze(-1), variance.sqrt()], dim=-1).to(value.dtype)


def exact_segment_pooling(value, seg_len=100, stype='avg'):
    """PyTorch pooling semantics: a partial tail divides by its actual length."""
    if stype not in {'avg', 'max'}:
        raise ValueError('Wrong segment pooling type')
    chunks = value.split(seg_len, dim=-1)
    pooled = torch.stack([chunk.mean(-1) if stype == 'avg' else chunk.max(-1).values
                          for chunk in chunks], dim=-1)
    return pooled.unsqueeze(-1).expand(*pooled.shape, seg_len).reshape(
        *pooled.shape[:-1], -1)[..., :value.shape[-1]]


def freeze_presence_ops(model):
    """Fold frozen weight standardization and decompose CAMP++ statistics."""
    for name, module in list(model.named_children()):
        if module.__class__.__name__ == 'CAMLayer':
            module.seg_pooling = exact_segment_pooling
        if module.__class__.__name__ == 'StatsPool':
            setattr(model, name, DecomposedStatsPool())
        elif isinstance(module, (nn.Conv1d, nn.Conv2d)) and hasattr(module, '_standardize'):
            weight = module.weight.detach().float().cpu()
            dimensions = list(range(1, weight.ndim))
            weight = weight - weight.mean(dim=dimensions, keepdim=True)
            weight = weight / (weight.std(dim=dimensions, keepdim=True) + 1e-5)
            kind = nn.Conv1d if isinstance(module, nn.Conv1d) else nn.Conv2d
            replacement = kind(module.in_channels, module.out_channels, module.kernel_size,
                stride=module.stride, padding=module.padding, dilation=module.dilation,
                groups=module.groups, bias=module.bias is not None, device='meta')
            replacement.weight = nn.Parameter(weight.to(module.weight.device, module.weight.dtype), requires_grad=False)
            replacement.bias = module.bias
            setattr(model, name, replacement)
        else:
            freeze_presence_ops(module)


def replace_group_norm(model):
    for name, module in list(model.named_children()):
        if isinstance(module, nn.GroupNorm):
            setattr(model, name, DecomposedGroupNorm(module))
        else:
            replace_group_norm(module)


def adapt_beam_search(decoder):
    """Preserve HF beam search while avoiding missing 310B GatherElements."""
    def gather_beams(tensor, indices):
        batch, beams = tensor.shape[:2]
        offsets = torch.arange(batch)[:, None].to(indices.device) * beams
        flat_indices = (indices + offsets).reshape(-1)
        selected = tensor.reshape(batch * beams, *tensor.shape[2:]).index_select(0, flat_indices)
        return selected.reshape(batch, indices.shape[1], *tensor.shape[2:])

    original_heuristic = decoder._check_early_stop_heuristic

    def heuristic(*args, **kwargs):
        # The beam bookkeeping contains only a few scores. Keep exact where
        # semantics, including infinities, on the host instead of SelectV2.
        tensors = [value for value in (*args, *kwargs.values()) if isinstance(value, torch.Tensor)]
        device = tensors[0].device
        cpu = _beam_cpu
        result = original_heuristic(*[cpu(value) for value in args],
                                    **{key: cpu(value) for key, value in kwargs.items()})
        return _beam_device(result, device)

    decoder._gather_beams = gather_beams
    decoder._check_early_stop_heuristic = heuristic
    # HF's top-k scoring is retained on NPU. Only arithmetic on the handful of
    # selected integer indices moves to CPU (310B has no integer remainder).
    import types

    def continuations(self, accumulated_log_probs, running_sequences,
                      running_beam_indices, cur_len, decoder_prompt_len,
                      do_sample, beams_to_keep, num_beams, vocab_size, batch_size):
        if do_sample:
            raise ValueError('F210 requires deterministic beam search')
        with profile_span("beam_topk_dispatch"):
            scores, indices = torch.topk(accumulated_log_probs, k=beams_to_keep)
        selected = _beam_cpu(indices)
        beam = _beam_device(selected // vocab_size, indices.device)
        tokens = _beam_device(selected % vocab_size, indices.device)
        beam_indices = self._gather_beams(running_beam_indices, beam)
        sequences = self._gather_beams(running_sequences, beam)
        sequences[:, :, cur_len] = tokens
        offsets = (torch.arange(batch_size)[:, None] * num_beams).to(indices.device)
        beam_indices[:, :, cur_len - decoder_prompt_len] = beam + offsets
        return scores, sequences, beam_indices

    decoder._get_top_k_continuations = types.MethodType(continuations, decoder)

    def host_bookkeeping(original):
        def call(*args, **kwargs):
            tensors = [value for value in (*args, *kwargs.values()) if isinstance(value, torch.Tensor)]
            device = tensors[0].device
            cpu = _beam_cpu
            result = original(*[cpu(value) for value in args],
                              **{key: cpu(value) for key, value in kwargs.items()})
            return tuple(_beam_device(value, device) for value in result)
        return call

    # Tiny top-k internally uses GatherElements in this CANN kernel package.
    # These helpers operate on only 4/8 beams; neural inference stays on NPU.
    for name in ['_get_running_beams_for_next_iteration', '_update_finished_beams']:
        if hasattr(decoder, name):
            setattr(decoder, name, host_bookkeeping(getattr(decoder, name)))


class NpuLinear(nn.Module):
    """Avoid fused Addmm bias kernels absent from the 310B operator package."""
    def __init__(self, original):
        super().__init__()
        self.weight = original.weight
        self.bias = original.bias
        self.in_features = original.in_features
        self.out_features = original.out_features
        self.flatten_input = False
        self._cached_weight = None
        self._cached_bias = None
        self._cached_cast_key = None
        self._cached_weight_version = None

    def _cast_parameter(self, parameter, dtype):
        if parameter is None:
            return None
        if os.environ.get('TSASR_CACHE_LINEAR_CASTS') != '1':
            return parameter.to(dtype)
        key = (str(parameter.device), dtype)
        version = getattr(parameter, '_version', None)
        if (self._cached_cast_key != key or
                self._cached_weight_version != version or
                self._cached_weight is None):
            self._cached_weight = self.weight.to(dtype)
            self._cached_bias = self.bias.to(dtype) if self.bias is not None else None
            self._cached_cast_key = key
            self._cached_weight_version = version
        return self._cached_weight if parameter is self.weight else self._cached_bias

    def forward(self, value):
        if torch.is_autocast_enabled('npu'):
            dtype = torch.get_autocast_dtype('npu')
            value = value.to(dtype)
            weight = self._cast_parameter(self.weight, dtype)
        else:
            weight = self.weight
        if self.flatten_input:
            result = torch.mm(value.reshape(-1, self.in_features), weight.transpose(-1, -2))
            result = result.reshape(*value.shape[:-1], self.out_features)
        else:
            result = torch.matmul(value, weight.transpose(-1, -2))
        if self.bias is not None:
            result = result + self._cast_parameter(self.bias, result.dtype)
        return result


def set_flatten_linear(model, enabled):
    count = 0
    for module in model.modules():
        if module.__class__.__name__ == 'NpuLinear' and module.__class__.__module__ == __name__:
            module.flatten_input = enabled
            count += 1
    return count


def replace_linear(model):
    for name, module in list(model.named_children()):
        if isinstance(module, nn.Linear):
            setattr(model, name, NpuLinear(module))
        else:
            replace_linear(module)


class CpuRotary(nn.Module):
    """Keep Qwen's explicitly FP32 rotary frequency calculation on CPU."""
    def __init__(self, original):
        super().__init__()
        self.original = original.cpu()
        self.original.inv_freq = original.original_inv_freq.float().cpu()

    def forward(self, value, position_ids):
        template = torch.empty(0, dtype=value.dtype)
        cos, sin = self.original(template, position_ids.cpu())
        return cos.to(value.device), sin.to(value.device)


def _cpu_causal_mask(module, args, kwargs):
    from transformers.models.qwen3.modeling_qwen3 import create_causal_mask
    embeds = kwargs.get('inputs_embeds')
    mask = kwargs.get('attention_mask')
    if isinstance(mask, dict):
        return args, kwargs
    if embeds is None:
        ids = kwargs.get('input_ids')
        if ids is None:
            return args, kwargs
        target_device = ids.device
        embeds = torch.empty((*ids.shape, module.config.hidden_size), dtype=module.embed_tokens.weight.dtype)
    else:
        target_device = embeds.device
    cache = kwargs.get('past_key_values')
    position = kwargs.get('cache_position')
    if position is None:
        seen = cache.get_seq_length() if cache is not None else 0
        position = torch.arange(seen, seen + embeds.shape[1])
    position_ids = kwargs.get('position_ids')
    cpu_mask = create_causal_mask(
        config=module.config,
        input_embeds=torch.empty(embeds.shape, dtype=embeds.dtype),
        attention_mask=mask.cpu() if mask is not None else None,
        cache_position=position.cpu(), past_key_values=cache,
        position_ids=position_ids.cpu() if position_ids is not None else None,
    )
    kwargs['attention_mask'] = {'full_attention': cpu_mask.to(target_device) if cpu_mask is not None else None}
    return args, kwargs


def adapt_nano(model):
    replace_linear(model)
    decoder = model.llm.model
    if decoder.has_sliding_layers:
        raise ValueError('NPU Nano adapter currently requires full Qwen3 attention')
    decoder.rotary_emb = CpuRotary(decoder.rotary_emb)
    decoder.register_forward_pre_hook(_cpu_causal_mask, with_kwargs=True)


class NpuRotary(nn.Module):
    """RoPE's rank-one product needs elementwise multiplication, not FP32 GEMM."""
    def __init__(self, original, device):
        super().__init__()
        if original.rope_type != 'default':
            raise ValueError('Optimized NPU RoPE requires default Qwen3 frequencies')
        self.register_buffer('inv_freq', original.original_inv_freq.float().to(device))
        self.attention_scaling = original.attention_scaling

    def forward(self, value, position_ids):
        with torch.autocast('npu', enabled=False):
            freqs = position_ids.float().unsqueeze(-1) * self.inv_freq
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling
        return cos.to(value.dtype), sin.to(value.dtype)


def _npu_causal_mask(module, args, kwargs):
    mask = kwargs.get('attention_mask')
    if isinstance(mask, dict):
        return args, kwargs
    embeds = kwargs.get('inputs_embeds')
    ids = kwargs.get('input_ids')
    if embeds is None and ids is None:
        return args, kwargs
    value = embeds if embeds is not None else ids
    query_length = value.shape[1]
    cache = kwargs.get('past_key_values')
    seen = cache.get_seq_length() if cache is not None else 0
    key_length = seen + query_length
    positions = getattr(module, '_npu_cached_positions', None)
    if positions is None or positions.numel() < key_length or positions.device != value.device:
        capacity = max(1024, 1 << max(0, int(key_length) - 1).bit_length())
        positions = torch.arange(capacity, dtype=torch.int64, device='cpu').to(value.device)
        if '_npu_cached_positions' in module._buffers:
            module._buffers['_npu_cached_positions'] = positions
        else:
            module.register_buffer('_npu_cached_positions', positions, persistent=False)
    position = kwargs.get('cache_position')
    if position is None:
        position = positions[seen:key_length]
    keys = positions[:key_length]
    dtype = module.embed_tokens.weight.dtype
    # No SelectV2/where kernels or device-to-host copies.
    blocked = (position[:, None] < keys[None, :]).to(dtype)[None, None]
    causal = blocked * torch.finfo(dtype).min
    if mask is not None:
        if mask.ndim == 4:
            causal = mask
        else:
            causal = causal + (1 - mask[:, None, None, :key_length].to(dtype)) * torch.finfo(dtype).min
    kwargs['attention_mask'] = {'full_attention': causal}
    return args, kwargs


def optimize_nano(model):
    """Upgrade the validated adapter; all neural-network forward ops stay on NPU."""
    for module in model.modules():
        if isinstance(module, NpuLinear):
            module.weight.data = module.weight.data.half()
            if module.bias is not None:
                module.bias.data = module.bias.data.half()
    decoder = model.llm.model
    original = decoder.rotary_emb.original
    decoder.rotary_emb = NpuRotary(original, model.llm.device)
    for key, hook in list(decoder._forward_pre_hooks.items()):
        if hook is _cpu_causal_mask:
            del decoder._forward_pre_hooks[key]
            decoder._forward_pre_hooks_with_kwargs.pop(key, None)
    decoder.register_forward_pre_hook(_npu_causal_mask, with_kwargs=True)


class PackedLinear(nn.Module):
    """Concatenate frozen projections without changing their numeric dtype.

    Installation is an explicit experiment. Call prepack_qwen_weights AFTER
    constructing packed modules, so the new weights retain the NPU layout
    optimization already present in the normal path.
    """
    def __init__(self, linears):
        super().__init__()
        linears = list(linears)
        _validate_packable_linears(linears)
        self.in_features = linears[0].in_features
        self.out_features = sum(module.out_features for module in linears)
        self.register_buffer('weight', torch.cat([m.weight.detach() for m in linears], dim=0).contiguous())
        self.register_buffer('bias', torch.cat([m.bias.detach() for m in linears]) if linears[0].bias is not None else None)

    def forward(self, value):
        output = torch.matmul(value.to(self.weight.dtype), self.weight.t())
        return output if self.bias is None else output + self.bias


class PackedQwenMLP(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.gate_up = PackedLinear([original.gate_proj, original.up_proj])
        self.down_proj = original.down_proj
        self.act_fn = original.act_fn

    def forward(self, value):
        gate, up = self.gate_up(value).chunk(2, dim=-1)
        return self.down_proj(self.act_fn(gate) * up)


class PackedQwenAttention(nn.Module):
    def __init__(self, original):
        super().__init__()
        _validate_qwen_attention(original)
        self.qkv = PackedLinear([original.q_proj, original.k_proj, original.v_proj])
        self.widths = [original.q_proj.out_features, original.k_proj.out_features, original.v_proj.out_features]
        self.q_norm, self.k_norm, self.o_proj = original.q_norm, original.k_norm, original.o_proj
        for attr in ['config', 'layer_idx', 'head_dim', 'num_key_value_groups', 'scaling', 'attention_dropout', 'is_causal', 'sliding_window']:
            setattr(self, attr, getattr(original, attr))

    def forward(self, hidden_states, position_embeddings, attention_mask=None,
                past_key_values=None, cache_position=None, **kwargs):
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, eager_attention_forward
        shape = (*hidden_states.shape[:-1], -1, self.head_dim)
        q, k, v = self.qkv(hidden_states).split(self.widths, dim=-1)
        q = self.q_norm(q.reshape(shape)).transpose(1, 2)
        k = self.k_norm(k.reshape(shape)).transpose(1, 2)
        v = v.reshape(shape).transpose(1, 2)
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if past_key_values is not None:
            k, v = past_key_values.update(k, v, self.layer_idx, {'sin': sin, 'cos': cos, 'cache_position': cache_position})
        value, weights = eager_attention_forward(self, q, k, v, attention_mask,
                                                dropout=0.0, scaling=self.scaling,
                                                sliding_window=self.sliding_window, **kwargs)
        value = value.reshape(*hidden_states.shape[:-1], -1).contiguous()
        return self.o_proj(value), weights


def _validate_packable_linears(linears):
    if not linears:
        raise ValueError("Projection packing needs at least one Linear")
    for projection in linears:
        if not isinstance(projection, (nn.Linear, NpuLinear)) or any(
            hasattr(projection, name) for name in ("lora_A", "lora_B", "base_layer")
        ):
            raise ValueError("Projection packing requires merged Linear weights; merge LoRA/adapters first")
    reference = linears[0]
    for projection in linears:
        if (projection.in_features != reference.in_features
                or projection.weight.ndim != 2
                or tuple(projection.weight.shape) != (projection.out_features, projection.in_features)
                or projection.weight.dtype != reference.weight.dtype
                or projection.weight.device != reference.weight.device
                or (projection.bias is None) != (reference.bias is None)):
            raise ValueError("Packed projections must have compatible input, weight, bias, dtype and device")
        if projection.bias is not None and (
            tuple(projection.bias.shape) != (projection.out_features,)
            or projection.bias.dtype != reference.weight.dtype
            or projection.bias.device != reference.weight.device
        ):
            raise ValueError("Packed projection bias must match its weight")


def _validate_qwen_attention(attention):
    if getattr(attention.config, "_attn_implementation", None) != "eager":
        raise ValueError("Projection packing currently requires eager attention")
    if getattr(attention, "sliding_window", None) is not None:
        raise ValueError("Projection packing currently requires full attention")
    if attention.training:
        raise ValueError("Projection packing is an eval-only inference experiment")
    _validate_packable_linears([attention.q_proj, attention.k_proj, attention.v_proj])


def fuse_qwen(model):
    """Atomically install an opt-in QKV and gate/up packing experiment.

    The caller keeps this disabled by default and must validate NPU output
    tokens/quality before using it. Changed GEMM shapes can change rounding.
    Returns the number of decoder layers changed. Restart without the flag to
    restore the original modules; no checkpoint is modified.
    """
    llm = model.llm
    if getattr(llm, "peft_config", None):
        raise ValueError("Projection packing requires merged LoRA weights")
    layers = list(llm.model.layers)
    if not layers:
        raise ValueError("Projection packing found no Qwen layers")
    # Validate the ENTIRE model before allocating or modifying a single layer.
    for layer in layers:
        _validate_qwen_attention(layer.self_attn)
        if layer.mlp.training:
            raise ValueError("Projection packing is an eval-only inference experiment")
        _validate_packable_linears([layer.mlp.gate_proj, layer.mlp.up_proj])
        if layer.mlp.gate_proj.out_features != layer.mlp.up_proj.out_features:
            raise ValueError("Packed MLP gate and up widths must match")
    # Construct every replacement first; a failed allocation leaves all old
    # modules installed. Roll back assignments as well if installation fails.
    replacements = [(layer, layer.self_attn, layer.mlp,
                     PackedQwenAttention(layer.self_attn).eval(),
                     PackedQwenMLP(layer.mlp).eval()) for layer in layers]
    try:
        for layer, _, _, attention, mlp in replacements:
            layer.self_attn = attention
            layer.mlp = mlp
    except BaseException:
        for layer, attention, mlp, _, _ in replacements:
            layer.self_attn = attention
            layer.mlp = mlp
        raise
    return len(replacements)
