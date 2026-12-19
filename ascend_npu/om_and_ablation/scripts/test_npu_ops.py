"""Algebraic regression checks for the 310B operator decompositions."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import torch
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention, Qwen3MLP, Qwen3RotaryEmbedding
from tsasr_f210.npu_ops import NpuRotary, PackedQwenAttention, PackedQwenMLP, _npu_causal_mask
from types import SimpleNamespace


def main():
    torch.manual_seed(17)
    config = Qwen3Config(hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                         attention_dropout=0.0)
    config._attn_implementation = 'eager'
    rotary = Qwen3RotaryEmbedding(config).eval()
    x = torch.randn(1, 5, 32).half()
    positions = torch.arange(13, 18)[None]
    expected = rotary(x, positions)
    actual = NpuRotary(rotary, 'cpu')(x, positions)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b)
    mlp = Qwen3MLP(config).half().eval()
    torch.testing.assert_close(PackedQwenMLP(mlp)(x), mlp(x), atol=1e-3, rtol=1e-2)
    attention = Qwen3Attention(config, 0).half().eval()
    mask = torch.triu(torch.full((1, 1, 5, 5), torch.finfo(torch.float16).min), diagonal=1)
    expected, _ = attention(x, expected, mask)
    actual, _ = PackedQwenAttention(attention)(x, rotary(x, positions), mask)
    torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-2)
    module = SimpleNamespace(embed_tokens=SimpleNamespace(weight=torch.zeros(1, dtype=torch.float16)))
    for seen, query in [(0, 5), (4, 1), (3, 2)]:
        padding = torch.ones(1, seen + query, dtype=torch.int64)
        padding[:, 0] = 0
        kwargs = dict(inputs_embeds=torch.zeros(1, query, 32), attention_mask=padding,
                      cache_position=torch.arange(seen, seen + query),
                      past_key_values=SimpleNamespace(get_seq_length=lambda: seen))
        _, result = _npu_causal_mask(module, (), kwargs)
        mask = result['attention_mask']['full_attention']
        allowed = (torch.arange(seen + query)[None] <= torch.arange(seen, seen + query)[:, None]) & padding.bool()
        assert torch.equal(mask[0, 0] == 0, allowed)
    print('RoPE, packed MLP, packed attention and cached/padded causal masks passed')


if __name__ == '__main__':
    with torch.inference_mode():
        main()
