#!/usr/bin/env python3
"""Export the existing Nano CTC path, without its Qwen language decoder."""
import argparse
from pathlib import Path


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--frames', type=int, default=64)
    p.add_argument('--output', default='output/ctc_64.onnx')
    a = p.parse_args()
    import torch
    from funasr import AutoModel
    from transformers.modeling_utils import no_init_weights
    with no_init_weights():
        wrapper = AutoModel(model=str(Path('model/nano/Fun-ASR-Nano-2512').resolve()),
                            device='cpu', disable_update=True,
                            llm_conf={'llm_dtype': 'fp32', 'load_kwargs': {'attn_implementation': 'eager'}})
    nano = wrapper.model.eval()

    class CTCGraph(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nano.audio_encoder
            self.decoder = nano.ctc_decoder
            self.projection = nano.ctc.ctc_lo

        def forward(self, speech, lengths):
            value, lens = self.encoder(speech, lengths)
            value, _ = self.decoder(value, lens)
            return self.projection(value).argmax(dim=-1)

    graph = CTCGraph().float().eval()
    speech = torch.zeros(1, a.frames, 560)
    lengths = torch.tensor([a.frames], dtype=torch.int32)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(graph, (speech, lengths), a.output, input_names=['speech', 'lengths'],
                          output_names=['token_ids'], opset_version=17, dynamo=False)
    import onnx
    onnx.checker.check_model(a.output)
    print('ONNX exported and checked:', a.output, flush=True)


if __name__ == '__main__':
    main()
