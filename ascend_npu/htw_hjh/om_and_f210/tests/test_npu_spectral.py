"""The 310B spectral boundary must preserve the original separation math."""
import unittest
from types import SimpleNamespace
import torch
from torch import nn
from wesep.models.dae_bsrnn import DAEBSRNN
from tsasr_f210.npu_spectral import adapt_dae_spectral


class SpectralBoundaryTest(unittest.TestCase):
    def test_cached_causal_positions_prefill_and_decode(self):
        from tsasr_f210.npu_ops import _npu_causal_mask
        model = nn.Module()
        model.embed_tokens = nn.Embedding(8, 4).half()
        _, kwargs = _npu_causal_mask(model, (), {'inputs_embeds': torch.zeros(2, 3, 4).half()})
        mask = kwargs['attention_mask']['full_attention'][0, 0]
        expected = torch.triu(torch.ones(3, 3), diagonal=1).half() * torch.finfo(torch.float16).min
        torch.testing.assert_close(mask, expected, rtol=0, atol=0)
        cache = model._npu_cached_positions
        _, kwargs = _npu_causal_mask(model, (), {'inputs_embeds': torch.zeros(2, 1, 4).half(),
            'past_key_values': SimpleNamespace(get_seq_length=lambda: 3)})
        torch.testing.assert_close(kwargs['attention_mask']['full_attention'], torch.zeros(1, 1, 1, 4).half())
        self.assertIs(cache, model._npu_cached_positions)

    def test_segment_pooling_partial_tail(self):
        from tsasr_f210.npu_ops import exact_segment_pooling
        torch.set_num_threads(2)
        for length in [49, 74, 98, 100, 147, 197]:
            value = torch.randn(2, 8, length)
            for kind in ['avg', 'max']:
                operation = torch.nn.functional.avg_pool1d if kind == 'avg' else torch.nn.functional.max_pool1d
                pooled = operation(value, 100, 100, ceil_mode=True)
                expected = pooled.unsqueeze(-1).expand(*pooled.shape, 100).reshape(2, 8, -1)[..., :length]
                torch.testing.assert_close(exact_segment_pooling(value, stype=kind), expected)

    def test_frozen_batch_norm_and_statistics(self):
        from tsasr_f210.npu_ops import DecomposedBatchNorm, DecomposedStatsPool
        torch.set_num_threads(2)
        original = nn.BatchNorm1d(8).eval()
        with torch.no_grad():
            original.running_mean.copy_(torch.randn(8))
            original.running_var.copy_(torch.rand(8) + .1)
            original.weight.copy_(torch.randn(8))
            original.bias.copy_(torch.randn(8))
        value = torch.randn(2, 8, 31)
        torch.testing.assert_close(DecomposedBatchNorm(original)(value), original(value))
        expected = torch.cat([value.mean(-1), value.std(-1)], -1)
        torch.testing.assert_close(DecomposedStatsPool()(value), expected)

    def test_frozen_standardized_convolution(self):
        from redimnet2.layers.convnext import WSConv1d
        from tsasr_f210.npu_ops import freeze_presence_ops
        original = nn.Sequential(WSConv1d(4, 8, 3, padding=1)).eval()
        value = torch.randn(2, 4, 17)
        expected = original(value)
        freeze_presence_ops(original)
        self.assertEqual(type(original[0]), nn.Conv1d)
        torch.testing.assert_close(original(value), expected)

    def test_group_norm_decomposition(self):
        from tsasr_f210.npu_ops import DecomposedGroupNorm
        torch.set_num_threads(4)
        for groups in [1, 2, 4]:
            original = nn.GroupNorm(groups, 8)
            value = torch.randn(2, 8, 31)
            torch.testing.assert_close(DecomposedGroupNorm(original)(value), original(value))

    def test_original_mask_equations(self):
        torch.manual_seed(4)
        # Bind the production methods without loading the large KCE checkpoint.
        class Separator(nn.Module):
            forward_stft = DAEBSRNN.forward_stft
            forward_band_split = DAEBSRNN.forward_band_split
            forward_mask = DAEBSRNN.forward_mask
            forward_istft = DAEBSRNN.forward_istft
        model = Separator()
        model.win = 16
        model.stride = 4
        model.enc_dim = 9
        model.nch = 1
        model.band_width = [3, 6]
        model.mask = nn.ModuleList([nn.Conv1d(4, 4 * width, 1) for width in model.band_width])
        model.asr_encoder = SimpleNamespace(frontend=lambda x, **kw: x)
        model.residual_gate = model.target_presence_gate = None
        waveform = torch.randn(2, 96)
        spectrum = model.forward_stft(waveform)
        bands, mixture = model.forward_band_split(spectrum)
        separated = torch.randn(2, 2, 4, spectrum.shape[-1])
        expected = model.forward_mask(separated, mixture)
        expected_audio = model.forward_istft(waveform, expected)
        adapt_dae_spectral(model)
        actual_bands, actual_mixture = model.forward_band_split(model.forward_stft(waveform))
        actual = model.forward_mask(separated, actual_mixture)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(model.forward_istft(waveform, actual), expected_audio, rtol=0, atol=0)
        for left, right in zip(bands, actual_bands):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
