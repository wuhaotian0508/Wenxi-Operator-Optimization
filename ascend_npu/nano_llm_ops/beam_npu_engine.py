"""Batch-one beam-4 decoder with the installed HF beam scoring/stopping rules.

Keep small beam state on CPU; neural forward, log-softmax, top-k and KV remain
on NPU. Optionally evaluate the identical acoustic prefix only once.
"""
import torch
from torch_npu_engine import NanoQwenEngine


class NanoBeamEngine(NanoQwenEngine):
    def generate_beam(self,embeddings,eos_ids,shared_prefix=True):
        from transformers.cache_utils import DynamicCache
        from transformers.generation.utils import GenerationMixin
        book=GenerationMixin()
        beams=4; limit=self.max_tokens; vocab=self.llm.config.vocab_size
        if vocab*beams>=2**24:
            raise ValueError('Packed selected indices must be exactly representable as float32')
        keep=max(2,1+len(eos_ids))*beams
        eos=torch.tensor(eos_ids,dtype=torch.int64)
        fill=self.llm.config.pad_token_id or eos_ids[0]
        running=torch.full((1,beams,limit),fill,dtype=torch.int64)
        sequences=running.clone()
        running_scores=torch.zeros((1,beams),dtype=torch.float32)
        running_scores[:,1:]=-1e9
        scores=torch.full((1,beams),-1e9,dtype=torch.float32)
        finished=torch.zeros((1,beams),dtype=torch.bool)
        possible=torch.ones((1,1),dtype=torch.bool)
        running_indices=torch.full((1,beams,limit),-1,dtype=torch.int32)
        indices=running_indices.clone()
        top_mask=torch.arange(keep)<beams
        cache=DynamicCache(config=self.llm.config)
        hidden=embeddings if shared_prefix else embeddings.repeat_interleave(beams,dim=0)
        seen=0
        for step in range(limit):
            end=seen+hidden.shape[1]
            rope=tuple(value[:,seen:end] for value in self.rope)
            for layer in self.llm.model.layers:
                hidden=layer(hidden,attention_mask=self.prefill_mask if seen==0 else None,
                    past_key_values=cache,use_cache=True,cache_position=self.positions[seen:end],position_embeddings=rope)
            logits=self.llm.lm_head(self.llm.model.norm(hidden[:,-1:]))[:,-1].float()
            log_probs=torch.nn.functional.log_softmax(logits,dim=-1)
            if step==0 and shared_prefix:
                accumulated=log_probs.reshape(1,-1)
            else:
                accumulated=(log_probs.reshape(1,beams,vocab)+running_scores.to(embeddings.device)[:,:,None]).reshape(1,-1)
            top_scores,top_indices=torch.topk(accumulated,k=keep)
            # Transfer only 8 candidate scores and exact integer indices, in one payload.
            selected=torch.stack((top_scores,top_indices.float()),dim=-1).cpu()
            top_scores=selected[...,0].contiguous()
            selected_indices=selected[...,1].long()
            parents=selected_indices//vocab
            tokens=selected_indices%vocab
            top_running=book._gather_beams(running,parents)
            top_indices_history=book._gather_beams(running_indices,parents)
            top_running[:,:,step]=tokens
            top_indices_history[:,:,step]=parents.to(torch.int32)
            stopped=torch.isin(tokens,eos)
            if step+1>=limit:stopped.fill_(True)
            running,running_scores,running_indices=book._get_running_beams_for_next_iteration(
                top_scores,top_running,top_indices_history,stopped,beams)
            sequences,scores,indices,finished=book._update_finished_beams(
                sequences,top_running,scores,top_scores,indices,top_indices_history,
                possible,finished,stopped,top_mask,beams,step,0,1.0,True)
            possible=book._check_early_stop_heuristic(possible,running_scores,scores,finished,
                step+1,limit,0,True,1.0)
            if not bool(book._beam_search_has_unfinished_sequences(possible,finished,stopped,True)):
                break
            # One H2D packet for next-token IDs and cache-parent IDs.
            packet=torch.stack((running_indices[0,:,step].long(),running[0,:,step])).to(embeddings.device)
            cache.reorder_cache(packet[0])
            hidden=self.llm.model.embed_tokens(packet[1].reshape(beams,1))
            seen=end
        length=int((indices[0,0]>=0).sum())
        return sequences[0,0,:length].tolist()
