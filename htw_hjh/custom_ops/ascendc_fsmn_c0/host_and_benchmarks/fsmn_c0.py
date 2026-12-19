"""Private ordered FSMN C0 kernel; frozen weights only, no activation cache."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path


def configure_environment(manifest):
    spec=json.loads(Path(manifest).read_text())
    library=Path(spec['library'])
    if hashlib.sha256(library.read_bytes()).hexdigest()!=spec['library_sha256']:
        raise ValueError('Private FSMN extension changed')
    vendor=str(Path(spec['vendor_dir']).resolve())
    if not Path(vendor).is_dir():
        raise ValueError('Private FSMN operator package missing')
    for relative,digest in spec.get('vendor_sha256',{}).items():
        if hashlib.sha256((Path(vendor)/relative).read_bytes()).hexdigest()!=digest:
            raise ValueError('Private operator artifact changed: '+relative)
    entries=os.environ.get('ASCEND_CUSTOM_OPP_PATH','').split(':')
    os.environ['ASCEND_CUSTOM_OPP_PATH']=':'.join([vendor]+[p for p in entries if p and p!=vendor])
    return spec


class FsmnCZero:
    def __init__(self,nano,manifest):
        import torch
        import torch_npu
        from fsmn_vector import FsmnVector
        self.torch=torch;self.torch_npu=torch_npu
        self.spec=json.loads(Path(manifest).read_text())
        if hashlib.sha256(Path(self.spec['library']).read_bytes()).hexdigest()!=self.spec['library_sha256']:
            raise ValueError('Private FSMN extension changed')
        if str(Path(self.spec['vendor_dir']).resolve()) not in os.environ.get('ASCEND_CUSTOM_OPP_PATH','').split(':'):
            raise ValueError('Configure the private vendor before importing Torch')
        torch.ops.load_library(self.spec['library'])
        original=FsmnVector(nano)
        self.layers=[(layer,w.permute(2,0,1).contiguous()) for layer,w in original.layers]
        self.indices={};self.calls=0;self.fallback_calls=0
        self.metadata=dict(layers=len(self.layers),tap_order=list(range(11)),input_quantization='original FP16',
                           accumulation='FP32 ascending separate multiply/add',output='original FP16 Format3',
                           numeric_gate='exact full encoder/prompt/logits/tokens',manifest=str(Path(manifest).resolve()),
                           library_sha256=self.spec['library_sha256'],kernel_source_sha256=self.spec['source_sha256'],
                           frozen_weight_cache=True,activation_cache=False,unsupported_shapes='original Conv1d fallback')
        torch.npu.synchronize()

    @contextmanager
    def bind(self,enabled=False):
        torch=self.torch;saved=[]
        try:
            if enabled:
                if not torch.is_autocast_enabled('npu') or torch.get_autocast_dtype('npu')!=torch.float16:
                    raise ValueError('Original NPU FP16 autocast required')
                for layer,weights in self.layers:
                    saved.append((layer,'forward' in layer.__dict__,layer.__dict__.get('forward')))
                    original=layer.forward
                    def forward(value,_weights=weights,_original=original):
                        frames=value.shape[-1]-10
                        if value.ndim!=3 or value.shape[0]!=1 or value.shape[1]!=512 or not 1<=frames<=448:
                            self.fallback_calls+=1
                            return _original(value)
                        self.calls+=1
                        with torch.autocast('npu',enabled=False):
                            typed=self.torch_npu.npu_format_cast(value.half().contiguous(),2)
                            key=(str(value.device),frames)
                            if key not in self.indices:
                                aligned=(frames+15)//16*16
                                idx=(torch.arange(16)[:,None]*(frames+10)+
                                     torch.arange(aligned).clamp(max=frames-1)[None,:])*4
                                self.indices[key]=idx.flatten().int().to(value.device)
                            return torch.ops.f210_edge_fsmn.fsmn_c0(typed,_weights,self.indices[key])
                    layer.forward=forward
            yield
        finally:
            for layer,existed,original in reversed(saved):
                if existed:layer.forward=original
                else:layer.__dict__.pop('forward',None)
