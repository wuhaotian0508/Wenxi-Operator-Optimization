"""Share only the identical batch-one beam prefill; retain the complete HF search."""
from contextlib import contextmanager
import torch


@contextmanager
def shared_beam_prefill(llm,num_beams=4):
    state={'expand':False,'used':False}
    def before(module,args,kwargs):
        embeds=kwargs.get('inputs_embeds')
        cache=kwargs.get('past_key_values')
        empty=cache is None or cache.get_seq_length()==0
        if not state['used'] and embeds is not None and embeds.shape[0]==num_beams and empty:
            state['used']=True;state['expand']=True
            kwargs=dict(kwargs)
            kwargs['inputs_embeds']=embeds[:1]
            for name in ['attention_mask','position_ids','token_type_ids']:
                value=kwargs.get(name)
                if isinstance(value,torch.Tensor) and value.ndim>1 and value.shape[0]==num_beams:
                    kwargs[name]=value[:1]
                elif isinstance(value,dict):
                    kwargs[name]={k:(v[:1] if isinstance(v,torch.Tensor) and v.shape[0]==num_beams else v) for k,v in value.items()}
        return args,kwargs
    def after(module,args,output):
        if state['expand']:
            state['expand']=False
            indices=torch.zeros(num_beams,dtype=torch.int64,device='cpu').to(output.logits.device)
            output.logits=output.logits.index_select(0,indices)
            output.past_key_values.reorder_cache(indices)
        return output
    pre=llm.register_forward_pre_hook(before,with_kwargs=True)
    post=llm.register_forward_hook(after)
    try:
        yield state
    finally:
        pre.remove();post.remove()
