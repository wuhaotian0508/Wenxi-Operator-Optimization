import unittest
import torch
from tsasr_f210.om_lstm import chunked_bidirectional


class LstmChunksTest(unittest.TestCase):
    def test_full_bidirectional_context_and_tail(self):
        torch.set_num_threads(2)
        torch.manual_seed(17)
        original = torch.nn.LSTM(4, 3, batch_first=True, bidirectional=True).eval()
        directions = []
        for suffix in ['', '_reverse']:
            module = torch.nn.LSTM(4, 3, batch_first=True).eval()
            module.load_state_dict({name: original.state_dict()[name + suffix]
                                    for name in module.state_dict()})
            directions.append(module)
        def run(value, direction, state):
            return directions[direction](value, state)
        for length in [1, 5, 17, 23]:
            value = torch.randn(2, length, 4)
            with torch.inference_mode():
                expected, expected_state = original(value)
                actual, actual_state = chunked_bidirectional(value, 5, run)
            torch.testing.assert_close(actual, expected)
            for left, right in zip(actual_state, expected_state):
                torch.testing.assert_close(left, right)
