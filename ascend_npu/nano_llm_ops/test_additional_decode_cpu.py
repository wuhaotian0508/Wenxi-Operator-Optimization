"""Tiny-model correctness for additional decode experiments, not a speed test."""
import json
import torch
from infer_torch_npu import ROOT
from transformers import Qwen3Config,Qwen3ForCausalLM
from projection_workspace import ProjectionPacking,ReusableWorkspaceEngine
from additional_decode_optimizations import AttentionVariant,InplaceResidualLayer,make_step_plan


MODES={
    'baseline':(False,False,False),
    'joint_rope':(True,False,False),
    'grouped_attention':(False,True,False),
    'joint_grouped':(True,True,False),
    'inplace_residual':(False,False,True),
    'joint_inplace':(True,False,True),
    'grouped_inplace':(False,True,True),
    'all':(True,True,True),
}


def main():
    torch.set_num_threads(2);torch.manual_seed(20261117)
    config=Qwen3Config(hidden_size=32,intermediate_size=64,num_hidden_layers=2,num_attention_heads=4,
                       num_key_value_heads=2,head_dim=8,vocab_size=64,max_position_embeddings=128)
    config._attn_implementation='eager'
    llm=Qwen3ForCausalLM(config).half().eval()
    packing=ProjectionPacking(llm)
    originals=list(llm.model.layers)
    inputs={i:torch.randn(1,i,32).half() for i in [3,8,17]}
    rows=[]
    with torch.inference_mode():
        for limit in [1,2,8]:
            engine=ReusableWorkspaceEngine(llm,max_tokens=limit,reuse_kv=False)
            for length in [17,3,8,17]:
                x=inputs[length]; immutable=x.clone()
                reference=None
                for mode,(joint,grouped,inplace) in MODES.items():
                    packing.set_enabled(True)
                    for index,original in enumerate(originals):
                        if joint or grouped:
                            original.self_attn=AttentionVariant(original.self_attn,joint_rope=joint,grouped=grouped)
                        llm.model.layers[index]=InplaceResidualLayer(original) if inplace else original
                    engine.prepare(x)
                    tokens=engine.generate(x,[-1])
                    logits=llm(inputs_embeds=x,use_cache=False).logits
                    if mode=='baseline':reference=(tokens,logits)
                    assert tokens==reference[0],(mode,length,limit,tokens,reference[0])
                    assert torch.allclose(logits,reference[1],atol=.002,rtol=.02),(mode,float((logits-reference[1]).abs().max()))
                    assert torch.equal(x,immutable),'Input was mutated by residual reuse'
                    plan=make_step_plan(engine,length,limit)
                    assert len(plan)==limit+1 and plan[0][0] is engine.prefill_mask
                    rows.append(dict(mode=mode,prefix_length=length,max_tokens=limit,token_match=True,
                                     max_logit_abs_error=float((logits-reference[1]).abs().max())))
        for index,original in enumerate(originals):llm.model.layers[index]=original
        packing.set_enabled(False)
    result=dict(status='passed',scope=__doc__,cases=len(rows),records=rows)
    (ROOT/'additional_decode_cpu_test.json').write_text(json.dumps(result,indent=2))
    print('passed',len(rows),'cases; max logit error',max(r['max_logit_abs_error'] for r in rows))


if __name__=='__main__':main()
