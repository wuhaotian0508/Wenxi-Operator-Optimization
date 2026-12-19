#!/usr/bin/env python3
"""Export a reusable F210 LSTM graph; original weights are runtime inputs.

This graph contains no replacement or randomly initialized model parameters.
PyTorch's i/f/g/o weights must be reordered to ONNX i/o/f/c at execution.
"""
import argparse
from pathlib import Path
import onnx
from onnx import helper as h, TensorProto as T


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--batch', type=int, default=1)
    p.add_argument('--steps', type=int, default=16)
    p.add_argument('--output', default='output/f210/lstm_kernel.onnx')
    p.add_argument('--sequence-lengths', action='store_true')
    p.add_argument('--checkpoint-module',help='Embed these original F210 checkpoint weights instead of runtime weight inputs')
    a = p.parse_args()
    b, t, hidden, features, directions = a.batch, a.steps, 256, 128, 2
    shapes = {'input': [t, b, features], 'weight': [directions, 4 * hidden, features],
              'recurrent': [directions, 4 * hidden, hidden], 'bias': [directions, 8 * hidden],
              'h0': [directions, b, hidden], 'c0': [directions, b, hidden]}
    constants=[]
    frozen={}
    if a.checkpoint_module:
        import torch
        import numpy as np
        from onnx import numpy_helper
        checkpoint=torch.load('model/dae/checkpoints/v6b_multisegment_s800_epoch1.pt',map_location='cpu',weights_only=True)
        state=checkpoint.get('models',[checkpoint])[0]
        packed={'weight':[],'recurrent':[],'bias':[]}
        def reorder(value):
            shape=value.shape
            return value.float().numpy().reshape(4,256,-1)[[0,3,1,2]].reshape(shape).copy()
        for suffix in ['', '_reverse']:
            prefix=a.checkpoint_module+'.'
            packed['weight'].append(reorder(state[prefix+'weight_ih_l0'+suffix]))
            packed['recurrent'].append(reorder(state[prefix+'weight_hh_l0'+suffix]))
            packed['bias'].append(np.concatenate([reorder(state[prefix+'bias_ih_l0'+suffix]),reorder(state[prefix+'bias_hh_l0'+suffix])]))
        frozen={name:np.stack(values) for name,values in packed.items()}
        constants=[numpy_helper.from_array(value,name=name) for name,value in frozen.items()]
    inputs = [h.make_tensor_value_info(name, T.FLOAT, shape) for name, shape in shapes.items() if name not in frozen]
    if a.sequence_lengths:
        inputs.append(h.make_tensor_value_info('lengths', T.INT32, [b]))
    outputs = [h.make_tensor_value_info('output', T.FLOAT, [b, t, 2 * hidden]),
               h.make_tensor_value_info('hidden', T.FLOAT, [2, b, hidden]),
               h.make_tensor_value_info('cell', T.FLOAT, [2, b, hidden])]
    nodes = [h.make_node('LSTM', ['input', 'weight', 'recurrent', 'bias', 'lengths' if a.sequence_lengths else '', 'h0', 'c0'],
                        ['sequence', 'hidden', 'cell'], direction='bidirectional', hidden_size=hidden),
             h.make_node('Transpose', ['sequence'], ['batch_sequence'], perm=[2, 0, 1, 3]),
             h.make_node('Reshape', ['batch_sequence', 'output_shape'], ['output'])]
    graph = h.make_graph(nodes, 'OriginalF210ReusableLSTM', inputs, outputs,
                         initializer=[h.make_tensor('output_shape', T.INT64, [3], [b, t, 2 * hidden])]+constants)
    model = h.make_model(graph, opset_imports=[h.make_opsetid('', 14)], ir_version=9)
    onnx.checker.check_model(model)
    path = Path(a.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, path)
    print(path)


if __name__ == '__main__':
    main()
