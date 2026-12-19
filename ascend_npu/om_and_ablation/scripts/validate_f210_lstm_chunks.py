#!/usr/bin/env python3
"""Check state-carrying NPU chunk execution against original F210 LSTM."""
import json
from pathlib import Path
import sys
import time
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from tsasr_f210.device import accelerator
from tsasr_f210.om_lstm import LstmKernelPool, OmLSTM


def main():
    torch.set_num_threads(2)
    torch.manual_seed(20260904)
    checkpoint = torch.load('model/dae/checkpoints/v6b_multisegment_s800_epoch1.pt', map_location='cpu', weights_only=True)
    state = checkpoint.get('models', [checkpoint])[0]
    prefix = 'separator.separation.0.band_rnn.rnn.'
    original = torch.nn.LSTM(128, 256, batch_first=True, bidirectional=True).eval()
    original.load_state_dict({key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}, strict=True)
    value = torch.randn(1, 513, 128)
    with torch.inference_mode():
        expected, expected_state = original(value)
    accelerator('npu:0')
    pool = LstmKernelPool('output/f210/lstm_manifest_tensor.json')
    try:
        module = OmLSTM(original.npu(), pool, 'temporal')
        value = value.npu()
        seconds = []
        with torch.inference_mode():
            for _ in range(3):
                torch.npu.synchronize()
                start = time.perf_counter()
                actual, actual_state = module(value)
                torch.npu.synchronize()
                seconds.append(time.perf_counter() - start)
        actual = actual.cpu()
        actual_state = [item.cpu() for item in actual_state]
        torch.testing.assert_close(actual, expected, atol=.003, rtol=.03)
        for left, right in zip(actual_state, expected_state):
            torch.testing.assert_close(left, right, atol=.003, rtol=.03)
        report = dict(status='passed', scope='original F210 LSTM, both directions across bucket boundary',
                      shape=list(value.shape), seconds=seconds,
                      max_abs_error=float((actual - expected).abs().max()))
        Path('output/f210/lstm_chunks_validation.json').write_text(json.dumps(report, indent=2))
        print(json.dumps(report), flush=True)
    finally:
        pool.close()


if __name__ == '__main__':
    main()
