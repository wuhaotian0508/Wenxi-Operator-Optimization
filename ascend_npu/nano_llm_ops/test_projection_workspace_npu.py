"""Small NPU experiment, not an ASR dataset benchmark.

Real Nano Qwen layer weights, fixed synthetic activations, batch=1/FP16.
Report one-layer prefill + teacher-forced decode; do not extrapolate ASR speed.
"""
import json
from pathlib import Path
import statistics
import time
import traceback
import faulthandler
from types import SimpleNamespace

from infer_torch_npu import ROOT, SHARED


def main():
    faulthandler.enable()
    faulthandler.dump_traceback_later(60, repeat=True)
    import torch
    import torch_npu
    from transformers import Qwen3Config
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RotaryEmbedding
    from tsasr_f210.npu_ops import replace_linear, NpuRotary
    from tsasr_f210.device import accelerator
    from fused_runtime import load_fused_library, fusion_candidates, apply_fusion
    from torch_npu_engine import NanoQwenEngine, prepack_qwen_weights
    from projection_workspace import ProjectionPacking, ReusableWorkspaceEngine

    output = ROOT / 'projection_workspace_test.json'
    report = dict(status='initializing', scope=__doc__, records=[])
    def save():
        tmp=output.with_suffix('.tmp')
        tmp.write_text(json.dumps(report,ensure_ascii=False,indent=2))
        tmp.replace(output)
    save()
    try:
        torch.set_num_threads(4)
        torch.manual_seed(20261116)
        # Match the production 310B path: binary kernels, no default TBE JIT.
        accelerator('npu:0')
        report['free_memory_before'] = torch.npu.mem_get_info()[0]
        print('free_memory',report['free_memory_before'],flush=True)
        config=Qwen3Config.from_pretrained(str(SHARED/'model/nano/Fun-ASR-Nano-2512/Qwen3-0.6B'),local_files_only=True)
        config.num_hidden_layers=1
        config.layer_types=['full_attention']
        config._attn_implementation='eager'
        print('stage: checkpoint mmap',flush=True)
        # mmap reads only this layer's tensors from the checkpoint.
        state=torch.load(str(SHARED/'model/nano/Fun-ASR-Nano-2512/model.pt'),map_location='cpu',weights_only=True,mmap=True)
        prefix='llm.model.layers.0.'
        weights={k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)}
        print('stage: construct CPU layer',flush=True)
        layer=Qwen3DecoderLayer(config,0).eval()
        layer.load_state_dict(weights,strict=True)
        del state,weights
        print('stage: transfer layer to NPU',flush=True)
        layer.half().to('npu:0')
        print('stage: NZ layout',flush=True)
        replace_linear(layer)
        prepack_qwen_weights(layer)
        print('stage: fused RMSNorm',flush=True)
        load_fused_library()
        apply_fusion(fusion_candidates(layer),rms=True,silu=False)
        rotary=NpuRotary(Qwen3RotaryEmbedding(config), 'npu:0')
        llm=SimpleNamespace(config=config,model=SimpleNamespace(layers=[layer],has_sliding_layers=False,rotary_emb=rotary))
        print('stage: pack projections',flush=True)
        packing=ProjectionPacking(llm)
        engines={
            'baseline':NanoQwenEngine(llm,max_tokens=16,reuse_kv=False),
            'packed':NanoQwenEngine(llm,max_tokens=16,reuse_kv=False),
            'workspace':ReusableWorkspaceEngine(llm,max_tokens=16),
            'packed_workspace':ReusableWorkspaceEngine(llm,max_tokens=16),
            'mask_only':ReusableWorkspaceEngine(llm,max_tokens=16,reuse_kv=False),
            'packed_mask':ReusableWorkspaceEngine(llm,max_tokens=16,reuse_kv=False),
            'qkv_only':ReusableWorkspaceEngine(llm,max_tokens=16,reuse_kv=False),
            'gate_only':ReusableWorkspaceEngine(llm,max_tokens=16,reuse_kv=False),
            'packed_flat':ReusableWorkspaceEngine(llm,max_tokens=16,reuse_kv=False),
            'pingpong':ReusableWorkspaceEngine(llm,max_tokens=16,kv_layout='pingpong'),
            'packed_pingpong':ReusableWorkspaceEngine(llm,max_tokens=16,kv_layout='pingpong'),
        }
        inputs={length:(torch.randn(1,length,config.hidden_size).half().to('npu:0'),
                         [torch.randn(1,1,config.hidden_size).half().to('npu:0') for _ in range(8)])
                for length in [32,64,128]}
        modes=list(engines)
        report.update(status='running',warmups_per_shape_mode=2,timed_repeats=11,decode_steps=8,
                      layer_index=0,precision='FP16',num_layers_tested=1,num_model_layers=28,
                      note='Synthetic hidden states, real weights; includes engine.prepare, excludes module switching and host copies. Co-resident services are left running. Timing is not isolated or end-to-end ASR.')
        save()
        print('stage: warmup',flush=True)

        def run(mode,length):
            packing.set_enabled(mode in ('packed','packed_workspace','packed_mask','packed_flat','packed_pingpong','qkv_only','gate_only'),
                                qkv=False if mode=='gate_only' else None,
                                gate_up=False if mode=='qkv_only' else None,flatten=mode=='packed_flat')
            engine=engines[mode]
            embeds,steps=inputs[length]
            with torch.inference_mode(),torch.autocast('npu',dtype=torch.float16):
                torch.npu.synchronize()
                start=time.perf_counter()
                engine.prepare(embeds)
                cache=engine.cache if engine.reuse_kv else DynamicCache(config=config)
                results=[]
                seen=0
                for hidden in [embeds,*steps]:
                    end=seen+hidden.shape[1]
                    if engine.reuse_kv: cache.position=seen
                    result=layer(hidden,attention_mask=engine.prefill_mask if seen==0 else None,
                                 past_key_values=cache,use_cache=True,cache_position=engine.positions[seen:end],
                                 position_embeddings=tuple(v[:,seen:end] for v in engine.rope))
                    results.append(result)
                    seen=end
                torch.npu.synchronize()
                seconds=time.perf_counter()-start
                # Only after stopping the timer, copy outputs for comparison.
                host=torch.cat(results,dim=1).float().cpu()
            return seconds,host

        # Prime largest capacity first, then alternate shorter/longer requests.
        # Repeated requests check that reusable KV does not leak previous tails.
        references={}
        for length in [128,32,64]:
            for _ in range(2):
                for mode in modes:
                    _,host=run(mode,length)
                    if mode=='baseline':references[length]=host
        for iteration in range(11):
            for length in ([32,128,64] if iteration%2==0 else [64,32,128]):
                for mode in modes[iteration%len(modes):]+modes[:iteration%len(modes)]:
                    seconds,host=run(mode,length)
                    ref=references[length]
                    difference=(host-ref).abs()
                    row=dict(mode=mode,prefix_length=length,iteration=iteration,seconds=seconds,
                             finite=bool(torch.isfinite(host).all()),exact=bool(torch.equal(host,ref)),
                             max_abs_error=float(difference.max()),mean_abs_error=float(difference.mean()),
                             close=bool(torch.allclose(host,ref,atol=.02,rtol=.02)))
                    report['records'].append(row)
                    print(json.dumps(row),flush=True)
                save()
        packing.set_enabled(False)
        report['summary']={}
        for length in [32,64,128]:
            base=statistics.median(r['seconds'] for r in report['records'] if r['mode']=='baseline' and r['prefix_length']==length)
            rows={}
            for mode in modes:
                selected=[r for r in report['records'] if r['mode']==mode and r['prefix_length']==length]
                median=statistics.median(r['seconds'] for r in selected)
                rows[mode]=dict(median_seconds=median,mean_seconds=statistics.mean(r['seconds'] for r in selected),
                                latency_reduction_percent=100*(1-median/base),all_finite=all(r['finite'] for r in selected),
                                all_close=all(r['close'] for r in selected),all_exact=all(r['exact'] for r in selected),
                                max_abs_error=max(r['max_abs_error'] for r in selected))
            report['summary'][str(length)]=rows
        report['status']='complete'
        faulthandler.cancel_dump_traceback_later()
        save()
        print('SUMMARY',json.dumps(report['summary']),flush=True)
    except BaseException as e:
        report.update(status='failed',error=str(e))
        save()
        traceback.print_exc()
        raise


if __name__=='__main__':
    main()
