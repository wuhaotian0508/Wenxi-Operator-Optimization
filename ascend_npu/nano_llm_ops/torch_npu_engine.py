"""Batch-one greedy Qwen3 inference; original Nano modules and weights on NPU.

No fused operator assumed. Reuse capacity-bounded KV buffers and RoPE tables.
Only token IDs cross to CPU for EOS control and text decoding.
"""
import torch


def prepack_qwen_weights(llm):
    """Convert matrix storage once; preserve original FP16 values and shapes."""
    import torch_npu
    from tsasr_f210.npu_ops import NpuLinear
    count = 0
    for module in llm.modules():
        if isinstance(module, NpuLinear):
            if module.weight.dtype != torch.float16:
                raise ValueError('Prepack requires already converted FP16 Qwen weights')
            module.weight = torch.nn.Parameter(
                torch_npu.npu_format_cast(module.weight.detach(), 29), requires_grad=False)
            count += 1
    torch.npu.synchronize()
    return count


class SliceKV:
    def __init__(self, config, capacity, device, dtype):
        shape = (1, config.num_key_value_heads, capacity, config.head_dim)
        self.keys = [torch.empty(shape, device=device, dtype=dtype) for _ in range(config.num_hidden_layers)]
        self.values = [torch.empty(shape, device=device, dtype=dtype) for _ in self.keys]
        self.position = 0

    def update(self, key, value, layer_idx, cache_kwargs=None):
        end = self.position + key.shape[-2]
        self.keys[layer_idx][:, :, self.position:end].copy_(key)
        self.values[layer_idx][:, :, self.position:end].copy_(value)
        return self.keys[layer_idx][:, :, :end], self.values[layer_idx][:, :, :end]


class NanoQwenEngine:
    def __init__(self, llm, max_tokens=64, reuse_kv=True, kv_cache_factory=SliceKV):
        if llm.model.has_sliding_layers or llm.config.rope_scaling:
            raise ValueError('Only full-attention Qwen3 with default RoPE is supported')
        self.llm = llm
        self.max_tokens = max_tokens
        self.reuse_kv = reuse_kv
        self.kv_cache_factory = kv_cache_factory
        self.capacity = 0
        self.cache = None
        self.profile_steps = None

    def prepare(self, embeddings):
        length = embeddings.shape[1]
        if embeddings.shape[0] != 1:
            raise ValueError('Batch size must be one')
        capacity = length + self.max_tokens
        if capacity > self.capacity:
            self.capacity = capacity
            positions = torch.arange(capacity, device='cpu').to(embeddings.device)
            self.positions = positions
            self.rope = self.llm.model.rotary_emb(embeddings, positions.unsqueeze(0))
            if self.reuse_kv:
                self.cache = self.kv_cache_factory(self.llm.config, capacity, embeddings.device, embeddings.dtype)
        # One triangular prefill mask per input length, no mask for single-token decode.
        positions = torch.arange(length, device='cpu')
        mask = (positions[:, None] < positions[None, :]).to(embeddings.dtype)
        self.prefill_mask = (mask * torch.finfo(embeddings.dtype).min)[None, None].to(embeddings.device)

    def generate(self, embeddings, eos_ids):
        from transformers.cache_utils import DynamicCache
        cache = self.cache if self.reuse_kv else DynamicCache(config=self.llm.config)
        hidden = embeddings
        seen = 0
        result = []
        for _ in range(self.max_tokens):
            if self.profile_steps is not None:
                import time
                torch.npu.synchronize()
                step_start = time.perf_counter()
            end = seen + hidden.shape[1]
            if self.reuse_kv:
                cache.position = seen
            rope = tuple(value[:, seen:end] for value in self.rope)
            for layer in self.llm.model.layers:
                hidden = layer(hidden, attention_mask=self.prefill_mask if seen == 0 else None,
                    past_key_values=cache, use_cache=True, cache_position=self.positions[seen:end],
                    position_embeddings=rope)
            # Preserve the original final norm / head, evaluate just the last row.
            logits = self.llm.lm_head(self.llm.model.norm(hidden[:, -1:]))
            token = logits[:, -1].argmax(-1)
            token_id = int(token.item())
            if self.profile_steps is not None:
                self.profile_steps.append(dict(phase='prefill' if seen == 0 else 'decode',
                    prefix_tokens=end, seconds=time.perf_counter()-step_start))
            result.append(token_id)
            if token_id in eos_ids:
                break
            hidden = self.llm.model.embed_tokens(token.reshape(1, 1))
            seen = end
        return result
