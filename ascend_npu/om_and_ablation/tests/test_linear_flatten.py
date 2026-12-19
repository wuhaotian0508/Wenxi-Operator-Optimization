import unittest
from unittest.mock import patch
import torch
from tsasr_f210.npu_ops import NpuLinear


class LinearFlattenTest(unittest.TestCase):
    def test_leading_dimensions_and_noncontiguous_input(self):
        torch.set_num_threads(2)
        torch.manual_seed(29)
        original = torch.nn.Linear(8, 11)
        layer = NpuLinear(original)
        values = [torch.randn(8), torch.randn(4, 8), torch.randn(4, 1, 8),
                  torch.randn(2, 3, 4, 8), torch.randn(3, 2, 8).transpose(0, 1)]
        with patch('torch.is_autocast_enabled', return_value=False):
            for value in values:
                layer.flatten_input = True
                flat = layer(value)
                layer.flatten_input = False
                broadcast = layer(value)
                torch.testing.assert_close(flat, original(value))
                torch.testing.assert_close(flat, broadcast)
