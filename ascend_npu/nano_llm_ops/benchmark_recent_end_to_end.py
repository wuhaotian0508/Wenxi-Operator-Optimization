"""Short full-model audio-to-text comparison of the recent optional optimizations."""
import faulthandler
import json
import statistics
import time
import traceback
import importlib
from contextlib import contextmanager
from infer_torch_npu import NanoNpuRecognizer,ROOT,SHARED


@contextmanager
def mmap_checkpoint_loader():
    """Test-local strict load; avoid FunASR's full checkpoint deepcopy.

    Only intercept this exact local checkpoint with no key mapping/exclusions.
    Bind mapped weights without a full copy. Perform exactly the runtime's
    FP16 casts for LLM/Linear parameters before device transfer; retain all
    other model dtypes. Preserve tied LLM parameters and the on-loaded hook.
    """
    import torch
    module=importlib.import_module('funasr.auto.auto_model')
    original=module.load_pretrained_model
    original_snapshot=module.AutoModel._store_base_configs
    def snapshot(instance):
        # This benchmark invokes nano.inference_prepare directly and copies
        # wrapper.kwargs per call. It never uses AutoModel.generate/reset.
        # Avoid deep-copying tokenizer/frontend/runtime objects at construction.
        instance._base_kwargs_map={name:dict(getattr(instance,name)) for name in dir(instance)
            if name.endswith('kwargs') and isinstance(getattr(instance,name,None),dict)}
        print('stage: runtime configuration snapshot ready',flush=True)
    checkpoint=str(SHARED/'model/nano/Fun-ASR-Nano-2512/model.pt')
    def load(*args,**kwargs):
        if (args or str(kwargs.get('path'))!=checkpoint or kwargs.get('oss_bucket') is not None
                or kwargs.get('scope_map') or kwargs.get('excludes')):
            return original(*args,**kwargs)
        print('stage: mmap checkpoint, strict parameter binding',flush=True)
        state=torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True)
        model=kwargs['model']
        # Retain dtype metadata only: a state_dict here would keep the entire
        # old FP32 model alive even after assign=True replaces its parameters.
        expected={key:value.dtype for key,value in model.state_dict().items()}
        linear_keys=set()
        for name,child in model.named_modules():
            if isinstance(child,torch.nn.Linear):
                linear_keys.add(name+'.weight')
                if child.bias is not None:linear_keys.add(name+'.bias')
        # Same casts as nano.llm.half() and optimize_nano(), moved earlier.
        cast_aliases={}
        for key in list(state):
            value=state[key]
            if key in expected and value.is_floating_point():
                dtype=torch.float16 if key.startswith('llm.') or key in linear_keys else expected[key]
                if value.dtype!=dtype:
                    alias=(value.untyped_storage().data_ptr(),value.storage_offset(),tuple(value.shape),tuple(value.stride()),dtype)
                    if alias not in cast_aliases:cast_aliases[alias]=value.to(dtype)
                    state[key]=cast_aliases[alias]
        model.load_state_dict(state,strict=True,assign=True)
        if model.llm.config.tie_word_embeddings:
            embedding=model.llm.get_input_embeddings().weight
            head=model.llm.get_output_embeddings().weight
            if embedding.data_ptr()!=head.data_ptr() and not torch.equal(embedding,head):
                raise ValueError('Cannot restore tying: checkpoint embedding/head differ')
            model.llm.tie_weights()
        callback=getattr(model,'on_pretrained_model_loaded',None)
        if callable(callback):callback(frozenset(state))
        print('stage: checkpoint bound',len(state),'tensors',flush=True)
    module.load_pretrained_model=load
    module.AutoModel._store_base_configs=snapshot
    try:yield
    finally:
        module.load_pretrained_model=original
        module.AutoModel._store_base_configs=original_snapshot


def main():
    import torch
    import soundfile as sf
    from projection_workspace import ProjectionPacking,ReusableWorkspaceEngine
    from additional_decode_optimizations import AttentionVariant
    faulthandler.enable();faulthandler.dump_traceback_later(120,repeat=True)
    output=ROOT/'recent_end_to_end_results.json'
    report=dict(status='loading',records=[],scope=__doc__,
        method='Same process, resident full base-Nano, FP16, beam=1, batch=1, max_tokens=64; same optional OM encoder and fused RMSNorm in every mode. Full audio-to-text latency, model loading excluded. One warmup then three measured repeats per audio/mode; rotated mode order. Co-resident services left running.')
    def save():
        tmp=output.with_suffix('.tmp');tmp.write_text(json.dumps(report,ensure_ascii=False,indent=2));tmp.replace(output)
    save();rec=None
    try:
        started=time.perf_counter()
        with mmap_checkpoint_loader():
            rec=NanoNpuRecognizer(prepack_encoder=True,fused_rms=True,encoder_backend='auto',num_beams=1)
        report['load_seconds']=time.perf_counter()-started
        print('stage: model loaded',report['load_seconds'],flush=True)
        report.update(status='preparing_projections',free_npu_bytes_after_load=torch.npu.mem_get_info()[0])
        save()
        packing=ProjectionPacking(rec.nano.llm)
        print('stage: all projections packed',flush=True)
        full_attention=[(layer,AttentionVariant(attention,joint_rope=True,grouped=True))
                        for layer,_,_,attention,_ in packing.layers]
        engines={
            'baseline':rec.engine,
            'full':ReusableWorkspaceEngine(rec.nano.llm,max_tokens=64,reuse_kv=False),
        }
        report['modes']={
            'baseline':'Existing optimized inference: separate projections, dynamic KV; NZ layouts, fused RMSNorm and optional OM.',
            'full':'Merged projections, cached prefill masks, combined Q/K RoPE and grouped attention without repeated K/V; dynamic KV.',
        }
        modes=list(engines)
        audios=[SHARED/'examples/command.wav',SHARED/'examples/wake.wav',SHARED/'output/assistant/validation_zh_6s.wav']
        report.update(status='running',audio_seconds={str(p):sf.info(str(p)).duration for p in audios})
        save()
        for audio in audios:
            for iteration in range(4):
                for mode in modes[iteration%len(modes):]+modes[:iteration%len(modes)]:
                    packing.set_enabled(mode!='baseline')
                    if mode=='full':
                        for layer,attention in full_attention:layer.self_attn=attention
                    rec.engine=engines[mode]
                    torch.manual_seed(20260904)
                    row=rec.transcribe(audio)
                    row.update(audio=str(audio),mode=mode,iteration=iteration,warmup=iteration==0)
                    report['records'].append(row)
                    print(json.dumps(row,ensure_ascii=False),flush=True)
                    save()
        summary={}
        for audio in audios:
            rows=[r for r in report['records'] if r['audio']==str(audio) and not r['warmup']]
            baseline=[r for r in rows if r['mode']=='baseline']
            reference=baseline[0]['ids']
            base=statistics.median(r['seconds'] for r in baseline)
            summary[str(audio)]={}
            for mode in modes:
                selected=[r for r in rows if r['mode']==mode]
                median=statistics.median(r['seconds'] for r in selected)
                summary[str(audio)][mode]=dict(median_seconds=median,
                    median_prepare_seconds=statistics.median(r['prepare_seconds'] for r in selected),
                    median_decode_seconds=statistics.median(r['decode_seconds'] for r in selected),
                    latency_reduction_percent=100*(1-median/base),speedup=base/median,
                    all_ids_match=all(r['ids']==reference for r in selected),
                    truncated_samples=sum(r['truncated'] for r in selected),
                    encoder_backends=list(dict.fromkeys(r['encoder_backend'] for r in selected)),
                    texts=list(dict.fromkeys(r['text'] for r in selected)))
        report.update(status='complete',summary=summary);save()
        faulthandler.cancel_dump_traceback_later()
        print('SUMMARY',json.dumps(summary,ensure_ascii=False),flush=True)
    except BaseException as e:
        report.update(status='failed',error=str(e));save();traceback.print_exc();raise
    finally:
        if rec is not None:rec.close()


if __name__=='__main__':main()
