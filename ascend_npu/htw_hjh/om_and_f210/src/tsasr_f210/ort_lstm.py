"""Optional ONNX Runtime execution of the unchanged frozen F210 LSTM weights.

This is an explicit CPU execution boundary, used to compare with the 310B
DynamicRNN path. It is never enabled as an automatic accelerator fallback.
"""
import io
import torch
from torch import nn


class _ExportLSTM(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.rnn = original

    def forward(self, value, hidden, cell):
        output, (hidden, cell) = self.rnn(value, (hidden, cell))
        return output, hidden, cell


class OrtLSTM(nn.Module):
    def __init__(self, original, threads=2):
        super().__init__()
        import onnxruntime as ort
        if original.num_layers != 1 or not original.batch_first or original.proj_size:
            raise ValueError('Only the original one-layer batch-first F210 LSTM is supported')
        self.hidden_size = original.hidden_size
        self.directions = 2 if original.bidirectional else 1
        original = original.cpu().float().eval()
        value = torch.zeros(1, 2, original.input_size)
        state = torch.zeros(self.directions, 1, self.hidden_size)
        graph = io.BytesIO()
        with torch.inference_mode():
            torch.onnx.export(_ExportLSTM(original), (value, state, state), graph,
                input_names=['input', 'hidden', 'cell'],
                output_names=['output', 'output_hidden', 'output_cell'],
                dynamic_axes={'input': {0: 'batch', 1: 'time'},
                    'hidden': {1: 'batch'}, 'cell': {1: 'batch'},
                    'output': {0: 'batch', 1: 'time'},
                    'output_hidden': {1: 'batch'}, 'output_cell': {1: 'batch'}},
                opset_version=14)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(graph.getvalue(), sess_options=options,
                                           providers=['CPUExecutionProvider'])

    def forward(self, value, hx=None):
        device, dtype = value.device, value.dtype
        batch = value.shape[0]
        if hx is None:
            hidden = torch.zeros(self.directions, batch, self.hidden_size)
            cell = torch.zeros_like(hidden)
        else:
            hidden, cell = [item.detach().cpu().float() for item in hx]
        outputs = self.session.run(None, {'input': value.detach().cpu().float().numpy(),
            'hidden': hidden.numpy(), 'cell': cell.numpy()})
        output, hidden, cell = [torch.from_numpy(item).to(device=device, dtype=dtype) for item in outputs]
        return output, (hidden, cell)


def replace_lstm(model, threads=2):
    count = 0
    for name, child in list(model.named_children()):
        if isinstance(child, nn.LSTM):
            setattr(model, name, OrtLSTM(child, threads))
            count += 1
        else:
            count += replace_lstm(child, threads)
    return count
