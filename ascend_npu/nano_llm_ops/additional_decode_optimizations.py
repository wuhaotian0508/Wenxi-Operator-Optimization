"""Opt-in single-layer decode experiments; no global patches or default changes."""
import torch


def joint_rotary(query, key, cosine, sine):
    """Apply identical RoPE to concatenated Q/K, reducing elementwise launches."""
    from transformers.models.qwen3.modeling_qwen3 import rotate_half
    heads=query.shape[1]
    joined=torch.cat((query,key),dim=1)
    rotated=joined*cosine.unsqueeze(1)+rotate_half(joined)*sine.unsqueeze(1)
    return rotated[:,:heads],rotated[:,heads:]


def grouped_attention(module, query, key, value, mask):
    """Fold query head groups into rows instead of materializing repeated K/V."""
    batch,heads,queries,width=query.shape
    kv_heads=key.shape[1]
    groups=heads//kv_heads
    if heads%kv_heads:
        raise ValueError('Query heads must be divisible by KV heads')
    keys=key.shape[-2]
    grouped=query.reshape(batch,kv_heads,groups*queries,width)
    scores=torch.matmul(grouped,key.transpose(-2,-1))*module.scaling
    scores=scores.reshape(batch,kv_heads,groups,queries,keys)
    if mask is not None:
        scores=scores+mask[:,:,:,:keys].unsqueeze(1)
    probabilities=torch.nn.functional.softmax(scores,dim=-1,dtype=torch.float32).to(query.dtype)
    result=torch.matmul(probabilities.reshape(batch,kv_heads,groups*queries,keys),value)
    result=result.reshape(batch,heads,queries,width).transpose(1,2).contiguous()
    return result,probabilities.reshape(batch,heads,queries,keys)


class AttentionVariant(torch.nn.Module):
    def __init__(self, original, joint_rope=False, grouped=False):
        super().__init__()
        self.base=original
        self.joint_rope=joint_rope
        self.grouped=grouped

    def forward(self,hidden_states,position_embeddings,attention_mask=None,
                past_key_values=None,cache_position=None,**kwargs):
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb,eager_attention_forward
        base=self.base
        shape=(*hidden_states.shape[:-1],-1,base.head_dim)
        if hasattr(base,'qkv'):
            q,k,v=base.qkv(hidden_states).split(base.widths,dim=-1)
        else:
            q,k,v=base.q_proj(hidden_states),base.k_proj(hidden_states),base.v_proj(hidden_states)
        q=base.q_norm(q.reshape(shape)).transpose(1,2)
        k=base.k_norm(k.reshape(shape)).transpose(1,2)
        v=v.reshape(shape).transpose(1,2)
        cos,sin=position_embeddings
        q,k=(joint_rotary(q,k,cos,sin) if self.joint_rope else apply_rotary_pos_emb(q,k,cos,sin))
        if past_key_values is not None:
            k,v=past_key_values.update(k,v,base.layer_idx,dict(sin=sin,cos=cos,cache_position=cache_position))
        if self.grouped:
            result,weights=grouped_attention(base,q,k,v,attention_mask)
        else:
            result,weights=eager_attention_forward(base,q,k,v,attention_mask,dropout=0.0,scaling=base.scaling,**kwargs)
        return base.o_proj(result.reshape(*hidden_states.shape[:-1],-1).contiguous()),weights


class InplaceResidualLayer(torch.nn.Module):
    """Reuse freshly allocated projection outputs for the two residual additions."""
    def __init__(self, original):
        super().__init__()
        self.base=original
        self.attention_type=original.attention_type

    def forward(self,hidden_states,attention_mask=None,position_embeddings=None,
                past_key_values=None,cache_position=None,**kwargs):
        if torch.is_grad_enabled():
            raise ValueError('In-place residual experiment is inference-only')
        base=self.base
        attention,_=base.self_attn(hidden_states=base.input_layernorm(hidden_states),
            attention_mask=attention_mask,position_embeddings=position_embeddings,
            past_key_values=past_key_values,cache_position=cache_position,**kwargs)
        attention.add_(hidden_states)
        result=base.mlp(base.post_attention_layernorm(attention))
        result.add_(attention)
        return result


def make_step_plan(engine,prefix_length,decode_steps):
    """Prepare position/RoPE views outside the repeated token loop."""
    if prefix_length+decode_steps>engine.capacity:
        raise ValueError('Call engine.prepare with sufficient capacity first')
    steps=[]
    seen=0
    for length in [prefix_length,*([1]*decode_steps)]:
        end=seen+length
        steps.append((engine.prefill_mask if seen==0 else None,
                      engine.positions[seen:end],tuple(v[:,seen:end] for v in engine.rope)))
        seen=end
    return steps
