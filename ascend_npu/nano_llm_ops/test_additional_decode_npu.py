"""Incremental one-layer NPU optimizations over packed projections + mask reuse.

Real layer-0 weights, synthetic activations, FP16 batch=1. Not an ASR benchmark.
"""
import faulthandler
import json
import statistics
import time
import traceback
from types import SimpleNamespace
from infer_torch_npu import ROOT,SHARED


def main():
    import torch
    import torch_npu
    from transformers import Qwen3Config
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer,Qwen3RotaryEmbedding
    from tsasr_f210.npu_ops import replace_linear,NpuRotary
    from tsasr_f210.device import accelerator
    from fused_runtime import load_fused_library,fusion_candidates,apply_fusion
    from torch_npu_engine import prepack_qwen_weights
    from projection_workspace import ProjectionPacking,ReusableWorkspaceEngine
    from additional_decode_optimizations import AttentionVariant,InplaceResidualLayer,make_step_plan
    faulthandler.enable();faulthandler.dump_traceback_later(60,repeat=True)
    output=ROOT/'additional_decode_npu_test.json'
    report=dict(status='initializing',scope=__doc__,records=[])
    def save():
        tmp=output.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2));tmp.replace(output)
    save()
    try:
        torch.set_num_threads(4);torch.manual_seed(20261118)
        accelerator('npu:0')
        print('stage: load real layer',flush=True)
        config=Qwen3Config.from_pretrained(str(SHARED/'model/nano/Fun-ASR-Nano-2512/Qwen3-0.6B'),local_files_only=True)
        config.num_hidden_layers=1;config.layer_types=['full_attention'];config._attn_implementation='eager'
        state=torch.load(str(SHARED/'model/nano/Fun-ASR-Nano-2512/model.pt'),map_location='cpu',weights_only=True,mmap=True)
        prefix='llm.model.layers.0.'
        layer=Qwen3DecoderLayer(config,0).eval()
        layer.load_state_dict({k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)},strict=True)
        del state
        layer.half().to('npu:0');replace_linear(layer);prepack_qwen_weights(layer)
        load_fused_library();apply_fusion(fusion_candidates(layer),rms=True,silu=False)
        llm=SimpleNamespace(config=config,model=SimpleNamespace(layers=[layer],has_sliding_layers=False,
            rotary_emb=NpuRotary(Qwen3RotaryEmbedding(config),'npu:0')))
        packing=ProjectionPacking(llm);packing.set_enabled(True)
        base_attention=layer.self_attn
        # Joint RoPE, grouped attention, in-place residual, cached step views.
        options={
            'baseline':(False,False,False,False),
            'joint_rope':(True,False,False,False),
            'grouped_attention':(False,True,False,False),
            'joint_grouped':(True,True,False,False),
            'inplace_residual':(False,False,True,False),
            'joint_inplace':(True,False,True,False),
            'grouped_inplace':(False,True,True,False),
            'all':(True,True,True,False),
            'cached_views':(False,False,False,True),
            'all_cached':(True,True,True,True),
        }
        modes=list(options)
        attentions={m:(AttentionVariant(base_attention,joint_rope=j,grouped=g) if j or g else base_attention)
                    for m,(j,g,_,_) in options.items()}
        layers={m:(InplaceResidualLayer(layer) if inplace else layer) for m,(_,_,inplace,_) in options.items()}
        engines={m:ReusableWorkspaceEngine(llm,max_tokens=16,reuse_kv=False) for m in modes}
        plans={}
        inputs={length:(torch.randn(1,length,config.hidden_size).half().to('npu:0'),
                        [torch.randn(1,1,config.hidden_size).half().to('npu:0') for _ in range(8)])
                for length in [32,64,128]}
        report.update(status='running',baseline='Packed QKV + gate/up NZ projections, fused RMSNorm, cached prefill mask, dynamic KV.',
            timed_repeats=10,warmups_per_shape_mode=2,decode_steps=8,
            timing='Median wall time for engine.prepare + one-layer prefill + 8 teacher-forced decode steps. Excludes variant switching and CPU output copies. Co-resident services left running.',
            shape_order='Alternate prefix order, rotate all 10 modes to balance order.')
        save()

        def run(mode,length):
            layer.self_attn=attentions[mode]
            target=layers[mode];engine=engines[mode]
            embeds,steps=inputs[length]
            snapshot=[embeds,*steps]
            with torch.inference_mode(),torch.autocast('npu',dtype=torch.float16):
                # Plans depend on RoPE capacity. Rebuild outside timed runs on growth.
                if options[mode][3] and (mode,length,engine.capacity) not in plans:
                    engine.prepare(embeds)
                    plans[(mode,length,engine.capacity)]=make_step_plan(engine,length,len(steps))
                torch.npu.synchronize();start=time.perf_counter()
                engine.prepare(embeds)
                cache=DynamicCache(config=config)
                plan=plans.get((mode,length,engine.capacity)) if options[mode][3] else None
                outputs=[];seen=0
                for index,hidden in enumerate(snapshot):
                    end=seen+hidden.shape[1]
                    if plan is None:
                        mask=engine.prefill_mask if seen==0 else None
                        position=engine.positions[seen:end]
                        rope=tuple(v[:,seen:end] for v in engine.rope)
                    else:mask,position,rope=plan[index]
                    outputs.append(target(hidden,attention_mask=mask,past_key_values=cache,use_cache=True,
                                          cache_position=position,position_embeddings=rope))
                    seen=end
                torch.npu.synchronize();seconds=time.perf_counter()-start
                host=torch.cat(outputs,dim=1).float().cpu()
            return seconds,host

        print('stage: warmups',flush=True)
        references={}
        for length in [128,32,64]:
            for _ in range(2):
                for mode in modes:
                    _,host=run(mode,length)
                    if mode=='baseline':references[length]=host
        for iteration in range(10):
            for length in ([32,128,64] if iteration%2==0 else [64,32,128]):
                for mode in modes[iteration:]+modes[:iteration]:
                    seconds,host=run(mode,length);reference=references[length]
                    error=(host-reference).abs()
                    row=dict(mode=mode,prefix_length=length,iteration=iteration,seconds=seconds,
                        exact=bool(torch.equal(host,reference)),finite=bool(torch.isfinite(host).all()),
                        max_abs_error=float(error.max()),mean_abs_error=float(error.mean()),
                        close=bool(torch.allclose(host,reference,atol=.02,rtol=.02)))
                    report['records'].append(row)
                    print(json.dumps(row),flush=True)
                save()
        report['summary']={}
        for length in [32,64,128]:
            base=statistics.median(r['seconds'] for r in report['records'] if r['mode']=='baseline' and r['prefix_length']==length)
            report['summary'][str(length)]={}
            for mode in modes:
                selected=[r for r in report['records'] if r['mode']==mode and r['prefix_length']==length]
                median=statistics.median(r['seconds'] for r in selected)
                report['summary'][str(length)][mode]=dict(median_ms=1000*median,
                    latency_reduction_percent=100*(1-median/base),all_exact=all(r['exact'] for r in selected),
                    all_close=all(r['close'] for r in selected),all_finite=all(r['finite'] for r in selected),
                    max_abs_error=max(r['max_abs_error'] for r in selected))
        report['status']='complete';save();faulthandler.cancel_dump_traceback_later()
        print('SUMMARY',json.dumps(report['summary']),flush=True)
    except BaseException as e:
        report.update(status='failed',error=str(e));save();traceback.print_exc();raise


if __name__=='__main__':main()
