"""Functional checks on tiny Qwen: CPU correctness, never NPU speed evidence."""
import json
import torch
from types import SimpleNamespace
from infer_torch_npu import ROOT
from transformers import Qwen3Config, Qwen3ForCausalLM
from projection_workspace import ProjectionPacking, ReusableWorkspaceEngine
from torch_npu_engine import NanoQwenEngine


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    config=Qwen3Config(hidden_size=32,intermediate_size=64,num_hidden_layers=2,
                       num_attention_heads=4,num_key_value_heads=2,head_dim=8,
                       vocab_size=64,max_position_embeddings=128,attention_dropout=0.0)
    config._attn_implementation='eager'
    llm=Qwen3ForCausalLM(config).half().eval()
    packing=ProjectionPacking(llm)
    rows=[]
    with torch.inference_mode():
        inputs={i:torch.randn(1,i,32).half() for i in [3,8,17]}
        for limit in [1,2,8]:
            baseline=NanoQwenEngine(llm,max_tokens=limit,reuse_kv=False)
            workspace=ReusableWorkspaceEngine(llm,max_tokens=limit,mask_cache_size=2)
            pingpong=ReusableWorkspaceEngine(llm,max_tokens=limit,mask_cache_size=2,kv_layout='pingpong')
            for length in [17,3,8,17,3,8]:
                embeds=inputs[length]
                packing.set_enabled(False)
                baseline.prepare(embeds)
                reference=baseline.generate(embeds,[-1])
                variants=[('packed',True,baseline,{}),('workspace',False,workspace,{}),
                          ('packed_workspace',True,workspace,{}),
                          ('qkv_only',True,baseline,dict(gate_up=False)),
                          ('gate_only',True,baseline,dict(qkv=False)),
                          ('packed_flat',True,baseline,dict(flatten=True)),
                          ('pingpong',False,pingpong,{}),('packed_pingpong',True,pingpong,{})]
                for mode,packed,engine,options in variants:
                    packing.set_enabled(packed,**options)
                    engine.prepare(embeds)
                    tokens=engine.generate(embeds,[-1])
                    assert tokens==reference,(limit,length,mode,reference,tokens)
                    assert len(workspace.masks)<=2
                    rows.append(dict(max_tokens=limit,length=length,mode=mode,token_match=True))
            # A cache hit must reuse the same mask storage, including after KV use.
            workspace.prepare(inputs[8]); first=workspace.prefill_mask.data_ptr()
            workspace.prepare(inputs[8]); assert workspace.prefill_mask.data_ptr()==first
        packing.set_enabled(False)
        # Compare float outputs as well as greedy decisions.
        x=inputs[8]
        reference=llm(inputs_embeds=x,use_cache=False).logits
        packing.set_enabled(True)
        packed=llm(inputs_embeds=x,use_cache=False).logits
        assert torch.allclose(reference,packed,atol=.002,rtol=.02)
        packing.set_enabled(False)
    report=dict(status='passed',scope=__doc__,cases=len(rows),token_checks=rows,
                max_logit_abs_error=float((reference-packed).abs().max()),
                tested='Projection packing, truncation limits 1/2/8, long-short-long KV reuse, mask-cache bound and storage reuse.')
    (ROOT/'projection_workspace_cpu_test.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='token_checks'},indent=2))


if __name__=='__main__':main()
