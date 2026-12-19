"""Production adapter for the validated private, ordered FSMN C0 kernel.

Arithmetic follows experiments/nano_presence_fast/fsmn_c0.py. Dispatch is
request-local: Wake CTC and other threads keep native Conv1d. Only immutable
weights and shape indices are cached, never activations or recognized text.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib,json,os
from pathlib import Path

_active=ContextVar('f210_asr_fsmn_c0',default=None)
DEFAULT_MANIFEST=Path(__file__).resolve().parents[2]/'runtime_assets/fast_pipeline/fsmn/manifest.json'


def load_manifest(path=None,*,verify=True):
    path=Path(path or os.environ.get('TSASR_NANO_FSMN_C0_MANIFEST',DEFAULT_MANIFEST)).expanduser().resolve()
    spec=json.loads(path.read_text())
    for key in ('library','vendor_dir'):
        value=Path(spec[key]);spec[key]=str(value if value.is_absolute() else path.parent/value)
    if verify:
        expected={Path(spec['library']):spec['library_sha256']}
        expected.update({Path(spec['vendor_dir'])/p:d for p,d in spec['vendor_sha256'].items()})
        for artifact,digest in expected.items():
            if hashlib.sha256(artifact.read_bytes()).hexdigest()!=digest:
                raise ValueError('FSMN C0 artifact changed: '+str(artifact))
    return path,spec


class NanoFsmnC0:
    def __init__(self,nano,manifest=None):
        import torch
        import torch_npu
        self.torch,self.backend=torch,torch_npu
        path,self.spec=load_manifest(manifest)
        if self.spec['vendor_dir'] not in os.environ.get('ASCEND_CUSTOM_OPP_PATH','').split(':'):
            raise ValueError('Configure FSMN C0 vendor before importing torch; use stream_server.sh')
        layers=[]
        for name,layer in nano.audio_encoder.named_modules():
            if not isinstance(layer,torch.nn.Conv1d) or not name.endswith('fsmn_block'):continue
            if (layer.groups!=512 or layer.in_channels!=512 or layer.out_channels!=512
                    or layer.kernel_size!=(11,) or layer.bias is not None or layer.padding!=(0,)
                    or layer.stride!=(1,) or layer.dilation!=(1,) or layer.training
                    or layer.weight.device.type!='npu'):
                raise ValueError('Unexpected frozen FSMN contract: '+name)
            layers.append((layer,layer.weight.detach().half().float().permute(2,0,1).contiguous()))
        if len(layers)!=70:raise ValueError('Expected exactly70 original FSMN layers')
        torch.ops.load_library(self.spec['library'])
        self.indices={};self.statistics=dict(calls_total=0,fallback_calls_total=0)
        self.metadata=dict(enabled=True,layers=70,manifest=str(path),
            library_sha256=self.spec['library_sha256'],statistics=self.statistics,
            scope='ASR request only; native Wake CTC',activation_cache=False,
            input_quantization='original FP16',accumulation='FP32 ascending separate multiply/add',
            output='original FP16 Format3',unsupported_shapes='original Conv1d fallback')
        for layer,weights in layers:
            original=layer.forward
            def forward(value,_weights=weights,_original=original):
                state=_active.get()
                if state is None or state['owner'] is not self:return _original(value)
                frames=value.shape[-1]-10
                if value.ndim!=3 or value.shape[0]!=1 or value.shape[1]!=512 or not 1<=frames<=448:
                    state['fallback_calls']+=1;self.statistics['fallback_calls_total']+=1
                    return _original(value)
                with torch.autocast('npu',enabled=False):
                    typed=self.backend.npu_format_cast(value.half().contiguous(),2)
                    key=(str(value.device),frames)
                    if key not in self.indices:
                        aligned=(frames+15)//16*16
                        idx=(torch.arange(16)[:,None]*(frames+10)+
                             torch.arange(aligned).clamp(max=frames-1)[None,:])*4
                        self.indices[key]=idx.flatten().int().to(value.device)
                    result=torch.ops.f210_edge_fsmn.fsmn_c0(typed,_weights,self.indices[key])
                state['calls']+=1;self.statistics['calls_total']+=1
                return result
            layer.forward=forward
        torch.npu.synchronize()

    @contextmanager
    def bind(self):
        torch=self.torch
        if not torch.is_autocast_enabled('npu') or torch.get_autocast_dtype('npu')!=torch.float16:
            raise ValueError('FSMN C0 requires original NPU FP16 autocast')
        state=dict(owner=self,calls=0,fallback_calls=0)
        token=_active.set(state)
        try:yield state
        finally:_active.reset(token)


if __name__=='__main__':
    # Environment bootstrap: this code path imports no torch/package __init__.
    print(load_manifest()[1]['vendor_dir'])
