import unittest
import torch
from tsasr_f210.ort_lstm import OrtLSTM


class OrtLSTMTest(unittest.TestCase):
    def test_same_weights_dynamic_batch_time_and_states(self):
        torch.set_num_threads(2)
        torch.manual_seed(19)
        original = torch.nn.LSTM(8, 12, batch_first=True, bidirectional=True).eval()
        optimized = OrtLSTM(original)
        for batch, steps in [(1, 3), (3, 7)]:
            value = torch.randn(batch, steps, 8)
            state = (torch.randn(2, batch, 12), torch.randn(2, batch, 12))
            with torch.inference_mode():
                expected, expected_state = original(value, state)
                actual, actual_state = optimized(value, state)
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
            for left, right in zip(actual_state, expected_state):
                torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-6)
