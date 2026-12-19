import json
from pathlib import Path
import statistics
from infer_torch_npu import NanoNpuRecognizer,ROOT,SHARED

def main():
    import torch
    import torch.nn.functional as F
    from tsasr_f210.acl_model import OmModel
    rec=NanoNpuRecognizer(prepack_encoder=True)
    original=rec.nano.audio_encoder
    captured=[]
    def capture(m,args): captured.append(tuple(x.detach().clone() for x in args))
    h=original.register_forward_pre_hook(capture)
    rec.transcribe(SHARED/'examples/command.wav');h.remove()
    speech,lengths=captured[-1]
    class StaticEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.om=OmModel(ROOT/'encoder_64.om',manage_runtime=False)
        def forward(self,speech,lengths):
            if speech.shape[1]>64:raise ValueError('64-frame prototype does not support this input length')
            padded=F.pad(speech.float(),(0,0,0,64-speech.shape[1])).contiguous()
            encoded,out_lengths=self.om.run_tensors([padded,lengths.to(torch.int32).contiguous()])
            return encoded[:,:speech.shape[1]].contiguous(),out_lengths
    candidate=StaticEncoder()
    with torch.inference_mode(),torch.autocast('npu',dtype=torch.float16):
        padded=F.pad(speech,(0,0,0,64-speech.shape[1]))
        ref,_=original(padded,lengths)
        out,_=candidate(speech,lengths)
        torch.npu.synchronize()
        error=(out.float()-ref[:,:out.shape[1]].float()).abs()
        valid=int(lengths.item())
        metrics=dict(max_error=float(error[:,:valid].max().cpu()),mean_error=float(error[:,:valid].mean().cpu()),
            reference_abs_max=float(ref[:,:valid].abs().max().cpu()))
    print(json.dumps(metrics),flush=True)
    rows=[];refs={}
    try:
        for audio in [SHARED/'examples/command.wav',SHARED/'examples/wake.wav']:
            for iteration in range(4):
                for mode in (['torch','om'] if iteration%2==0 else ['om','torch']):
                    rec.nano.audio_encoder=candidate if mode=='om' else original
                    torch.manual_seed(20260904)
                    row=rec.transcribe(audio)
                    if str(audio) not in refs:refs[str(audio)]=row['ids']
                    row.update(audio=str(audio),iteration=iteration,warmup=iteration==0,mode=mode,matches_reference=row['ids']==refs[str(audio)])
                    rows.append(row);print(json.dumps(row,ensure_ascii=False),flush=True)
                    (ROOT/'stage4_om_results.json').write_text(json.dumps(dict(embedding_errors=metrics,records=rows),ensure_ascii=False,indent=2))
    finally:
        rec.nano.audio_encoder=original
        candidate.om.close()

if __name__=='__main__':main()
