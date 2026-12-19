#!/usr/bin/env python3
"""Validate a reusable LSTM kernel with original F210 checkpoint weights."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--onnx', default='output/f210/lstm_kernel.onnx')
    p.add_argument('--om')
    p.add_argument('--tensor-bind', action='store_true')
    p.add_argument('--split-directions', action='store_true',help='Validate forward/reverse separately using the kernel forward output')
    p.add_argument('--batch', type=int, default=1)
    p.add_argument('--steps', type=int, default=16)
    p.add_argument('--valid-steps', type=int)
    p.add_argument('--module', default='separator.separation.0.band_rnn.rnn')
    p.add_argument('--output', default='output/f210/lstm_kernel_validation.json')
    a = p.parse_args()
    import torch
    import onnxruntime as ort
    from tsasr_f210.model import F210ModelPaths
    torch.set_num_threads(2)
    paths = F210ModelPaths.from_root(Path('model'))
    checkpoint = torch.load(paths.dae_checkpoint, map_location='cpu', weights_only=True)
    checkpoint = checkpoint.get('models', [checkpoint])[0]
    state = {key[len(a.module) + 1:]: value for key, value in checkpoint.items()
             if key.startswith(a.module + '.')}
    model = torch.nn.LSTM(128, 256, batch_first=True, bidirectional=True).eval()
    model.load_state_dict(state, strict=True)
    order = [0, 3, 1, 2]  # PyTorch i/f/g/o -> ONNX i/o/f/c.
    def reorder(value):
        shape = value.shape
        return value.numpy().reshape(4, 256, -1)[order].reshape(shape).copy()
    weights, recurrent, biases = [], [], []
    for suffix in ['', '_reverse']:
        weights.append(reorder(state['weight_ih_l0' + suffix]))
        recurrent.append(reorder(state['weight_hh_l0' + suffix]))
        biases.append(np.concatenate([reorder(state['bias_ih_l0' + suffix]),
                                      reorder(state['bias_hh_l0' + suffix])]))
    torch.manual_seed(20260904)
    valid = a.valid_steps or a.steps
    if not 0 < valid <= a.steps:
        raise ValueError('valid steps must be in [1, steps]')
    value = torch.randn(a.batch, valid, 128)
    with torch.inference_mode():
        expected, (hidden, cell) = model(value)
    expected = [item.numpy() for item in [expected, hidden, cell]]
    if valid < a.steps:
        value = torch.nn.functional.pad(value, (0, 0, 0, a.steps - valid))
    zero = np.zeros((2, a.batch, 256), np.float32)
    feed = dict(zip(['input', 'weight', 'recurrent', 'bias', 'h0', 'c0'],
        [value.transpose(0, 1).contiguous().numpy(), np.stack(weights),
         np.stack(recurrent), np.stack(biases), zero, zero]))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(a.onnx, sess_options=options, providers=['CPUExecutionProvider'])
    if any(item.name == 'lengths' for item in session.get_inputs()):
        feed['lengths'] = np.full((a.batch,), valid, dtype=np.int32)
    elif valid != a.steps:
        raise ValueError('Padding requires sequence lengths in the kernel')
    feed = {item.name: feed[item.name] for item in session.get_inputs()}
    onnx_result = session.run(None, feed)
    onnx_result[0] = onnx_result[0][:, :valid]
    for left, right in zip(onnx_result, expected):
        np.testing.assert_allclose(left, right, atol=2e-6, rtol=1e-4)
    report = dict(status='validation_incomplete',scope='Original F210 LSTM component only',module=a.module,
                  shape=list(value.shape),onnx_max_abs_errors=[float(np.max(np.abs(x-y))) for x,y in zip(onnx_result,expected)])
    if a.om:
        from tsasr_f210.acl_model import OmModel
        if a.tensor_bind:
            from tsasr_f210.device import accelerator
            accelerator('npu:0')
            tensors = [torch.from_numpy(item).npu() for item in feed.values()]
        runtime = OmModel(a.om, manage_runtime=not a.tensor_bind)
        seconds = []
        try:
            for _ in range(5):
                start = time.perf_counter()
                actual = runtime.run_tensors(tensors) if a.tensor_bind else runtime.run_outputs(list(feed.values()))
                seconds.append(time.perf_counter()-start)
            if a.tensor_bind:
                actual = [item.cpu().numpy() for item in actual]
            actual[0] = actual[0][:, :valid]
            full_expected = expected
            if a.split_directions:
                actual = [actual[0][:, :, :256], actual[1][:1], actual[2][:1]]
                expected = [expected[0][:, :, :256], expected[1][:1], expected[2][:1]]
            report.update(tensor_bind=a.tensor_bind,om_seconds=seconds,
                om_nonfinite_counts=[int(np.count_nonzero(~np.isfinite(x))) for x in actual],
                om_max_abs_errors=[float(np.max(np.abs(x-y))) for x,y in zip(actual,expected)])
            Path(a.output).write_text(json.dumps(report,indent=2))
            for left, right in zip(actual,expected):
                try:
                    np.testing.assert_allclose(left,right,atol=.003,rtol=.03)
                except AssertionError:
                    report['status']='failed'
                    Path(a.output).write_text(json.dumps(report,indent=2))
                    raise
            if a.split_directions:
                flipped=feed['input'].copy()
                flipped[:valid]=flipped[:valid][::-1]
                reverse_feed=dict(feed,input=flipped,weight=feed['weight'][::-1].copy(),
                                  recurrent=feed['recurrent'][::-1].copy(),bias=feed['bias'][::-1].copy())
                reverse_tensors=[torch.from_numpy(item).npu() for item in reverse_feed.values()] if a.tensor_bind else None
                reverse_seconds=[]
                for _ in range(5):
                    start=time.perf_counter()
                    reverse=runtime.run_tensors(reverse_tensors) if a.tensor_bind else runtime.run_outputs(list(reverse_feed.values()))
                    reverse_seconds.append(time.perf_counter()-start)
                if a.tensor_bind:
                    reverse=[item.cpu().numpy() for item in reverse]
                reverse=[reverse[0][:,:valid,:256][:,::-1],reverse[1][:1],reverse[2][:1]]
                target=[full_expected[0][:,:,256:],full_expected[1][1:2],full_expected[2][1:2]]
                report.update(reverse_seconds=reverse_seconds,
                    reverse_max_abs_errors=[float(np.max(np.abs(x-y))) for x,y in zip(reverse,target)])
                Path(a.output).write_text(json.dumps(report,indent=2))
                for left,right in zip(reverse,target):
                    try:
                        np.testing.assert_allclose(left,right,atol=.003,rtol=.03)
                    except AssertionError:
                        report['status']='failed'
                        Path(a.output).write_text(json.dumps(report,indent=2))
                        raise
        finally:
            runtime.close()
    report['status']='passed'
    Path(a.output).write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    main()
