"""Export the original acoustic encoder for a fixed 64-frame OM feasibility test."""
from pathlib import Path
import os
import sys
import argparse

ROOT=Path(__file__).resolve().parent
SHARED=Path('/home/HwHiAiUser/work/htw_hjh/asr')
os.environ.update(TORCH_DEVICE_BACKEND_AUTOLOAD='0',HF_HUB_OFFLINE='1',MODELSCOPE_OFFLINE='1')

def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--frames',type=int,default=64)
    a=p.parse_args()
    import torch
    from funasr import AutoModel
    from transformers.modeling_utils import no_init_weights
    torch.set_num_threads(4)
    with no_init_weights():
        wrapper=AutoModel(model=str(SHARED/'model/nano/Fun-ASR-Nano-2512'),device='cpu',disable_update=True,
            llm_conf={'llm_dtype':'fp32','load_kwargs':{'attn_implementation':'eager'}})
    encoder=wrapper.model.audio_encoder.float().eval()
    del wrapper
    out=ROOT/f'encoder_{a.frames}.onnx'
    with torch.inference_mode():
        torch.onnx.export(encoder,(torch.zeros(1,a.frames,560),torch.tensor([a.frames],dtype=torch.int32)),str(out),
            input_names=['speech','lengths'],output_names=['encoded','encoded_lengths'],opset_version=17,dynamo=False)
    import onnx
    onnx.checker.check_model(str(out))
    print('Exported',out,flush=True)

if __name__=='__main__': main()
