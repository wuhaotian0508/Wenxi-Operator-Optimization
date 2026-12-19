"""Reversible Qwen projection packing and batch-one workspace experiments.

No checkpoint or shared project files are modified. Configure between requests.
"""
from collections import OrderedDict
import torch
from torch_npu_engine import NanoQwenEngine


class PackedProjection(torch.nn.Module):
    """Optionally dispatch merged projection as explicit 2D GEMM."""
    def __init__(self, packed):
        super().__init__()
        self.register_buffer('weight', packed.weight)
        self.register_buffer('bias', packed.bias)
        self.flatten_input = False

    def forward(self, value):
        value = value.to(self.weight.dtype)
        if self.flatten_input:
            result = torch.mm(value.reshape(-1, self.weight.shape[1]), self.weight.t())
            result = result.reshape(*value.shape[:-1], self.weight.shape[0])
        else:
            result = torch.matmul(value, self.weight.t())
        return result if self.bias is None else result + self.bias


class ProjectionPacking:
    """Keep original modules for same-process A/B tests; pack FP16 values once."""
    def __init__(self, llm):
        from tsasr_f210.npu_ops import PackedQwenAttention, PackedQwenMLP
        self.layers = []
        for layer in llm.model.layers:
            if layer.self_attn.config._attn_implementation != 'eager':
                raise ValueError('Projection experiment requires eager attention')
            attention = PackedQwenAttention(layer.self_attn).eval()
            mlp = PackedQwenMLP(layer.mlp).eval()
            attention.qkv = PackedProjection(attention.qkv)
            mlp.gate_up = PackedProjection(mlp.gate_up)
            for projection in (attention.qkv, mlp.gate_up):
                if projection.weight.dtype != torch.float16:
                    raise ValueError('Projection packing requires FP16 weights')
                if projection.weight.device.type == 'npu':
                    import torch_npu
                    projection.weight = torch_npu.npu_format_cast(projection.weight, 29)
            self.layers.append((layer, layer.self_attn, layer.mlp, attention, mlp))
        self.enabled = False

    def set_enabled(self, enabled, *, qkv=None, gate_up=None, flatten=False):
        qkv = enabled if qkv is None else qkv
        gate_up = enabled if gate_up is None else gate_up
        for layer, original_attention, original_mlp, attention, mlp in self.layers:
            attention.qkv.flatten_input = flatten
            mlp.gate_up.flatten_input = flatten
            layer.self_attn = attention if qkv else original_attention
            layer.mlp = mlp if gate_up else original_mlp
        self.enabled = bool(qkv or gate_up)


class PingPongKV:
    """Reuse contiguous concat outputs instead of returning strided KV slices.

    Two buffers avoid overlapping cat input/output. This still copies the full
    prefix each decode step, but avoids fresh allocations and keeps KV contiguous.
    """
    def __init__(self, config, capacity, device, dtype):
        self.capacity = capacity
        self.heads = config.num_key_value_heads
        self.dim = config.head_dim
        size = self.heads * capacity * self.dim
        self.keys = [[torch.empty(size, device=device, dtype=dtype) for _ in range(2)]
                     for _ in range(config.num_hidden_layers)]
        self.values = [[torch.empty(size, device=device, dtype=dtype) for _ in range(2)]
                       for _ in range(config.num_hidden_layers)]
        self.current_keys = [None] * config.num_hidden_layers
        self.current_values = [None] * config.num_hidden_layers
        self.next_buffer = [0] * config.num_hidden_layers
        self.position = 0

    def update(self, key, value, layer_idx, cache_kwargs=None):
        end = self.position + key.shape[-2]
        if key.shape[0] != 1 or end > self.capacity:
            raise ValueError('KV capacity exceeded or batch size is not one')
        if self.position == 0:
            # Zero-copy prefill; forget the prior request, including its tails.
            self.current_keys[layer_idx] = key
            self.current_values[layer_idx] = value
            self.next_buffer[layer_idx] = 0
        else:
            slot = self.next_buffer[layer_idx]
            shape = (1, self.heads, end, self.dim)
            size = self.heads * end * self.dim
            keys = self.keys[layer_idx][slot][:size].view(shape)
            values = self.values[layer_idx][slot][:size].view(shape)
            torch.cat((self.current_keys[layer_idx], key), dim=-2, out=keys)
            torch.cat((self.current_values[layer_idx], value), dim=-2, out=values)
            self.current_keys[layer_idx], self.current_values[layer_idx] = keys, values
            self.next_buffer[layer_idx] = 1 - slot
        return self.current_keys[layer_idx], self.current_values[layer_idx]


class ReusableWorkspaceEngine(NanoQwenEngine):
    """Reuse KV storage, RoPE/positions and a bounded cache of prefill masks.

    KV is overwritten from position zero for every request. Attention only sees
    the written prefix, so old request tails are never exposed. Serial use only.
    """
    def __init__(self, llm, max_tokens=64, reuse_kv=True, mask_cache_size=8, kv_layout='slice'):
        if kv_layout not in ('slice', 'pingpong'):
            raise ValueError('kv_layout must be slice or pingpong')
        kwargs = dict(kv_cache_factory=PingPongKV) if kv_layout == 'pingpong' else {}
        super().__init__(llm, max_tokens=max_tokens, reuse_kv=reuse_kv, **kwargs)
        self.mask_cache_size = mask_cache_size
        self.masks = OrderedDict()

    def prepare(self, embeddings):
        if embeddings.shape[0] != 1:
            raise ValueError('Batch size must be one')
        key = (embeddings.shape[1], embeddings.device, embeddings.dtype)
        # The parent's capacity check also allocates/extends KV and RoPE.
        if embeddings.shape[1] + self.max_tokens > self.capacity:
            super().prepare(embeddings)
        elif key not in self.masks:
            super().prepare(embeddings)
        if key in self.masks:
            self.prefill_mask = self.masks.pop(key)
        self.masks[key] = self.prefill_mask
        while len(self.masks) > self.mask_cache_size:
            self.masks.popitem(last=False)
