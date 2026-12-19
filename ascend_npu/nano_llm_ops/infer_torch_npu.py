"""Resident base-Nano recognizer using a dedicated PyTorch NPU Qwen decoder."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
SHARED = Path('/home/HwHiAiUser/work/htw_hjh/asr')
sys.path.insert(0, str(SHARED / 'src'))
os.environ.update(TORCH_DEVICE_BACKEND_AUTOLOAD='0', HF_HUB_OFFLINE='1', MODELSCOPE_OFFLINE='1')
os.environ.setdefault('TSASR_OP_CACHE', str(ROOT / 'op_cache'))


class NanoNpuRecognizer:
    def __init__(self, model_root=SHARED / 'model', max_tokens=64, prepack_encoder=True, fused_rms=False, encoder_backend='torch',num_beams=1,beam_backend='hf'):
        import torch
        from funasr import AutoModel
        from transformers.modeling_utils import no_init_weights
        from tsasr_f210.device import accelerator
        from tsasr_f210.npu_ops import adapt_nano, optimize_nano
        from torch_npu_engine import NanoQwenEngine, prepack_qwen_weights
        self.torch = torch
        torch.set_num_threads(4)
        accelerator('npu:0')
        with no_init_weights():
            self.wrapper = AutoModel(model=str(Path(model_root) / 'nano/Fun-ASR-Nano-2512'),
                device='cpu', disable_update=True,
                llm_conf={'llm_dtype':'fp32','load_kwargs':{'attn_implementation':'eager'}})
        self.nano = self.wrapper.model.eval()
        self.nano.llm.half()
        self.nano.llm_dtype = 'fp16'
        self.nano.to('npu:0')
        adapt_nano(self.nano)
        optimize_nano(self.nano)
        self.prepacked_matrices = prepack_qwen_weights(self.nano.llm)
        if prepack_encoder:
            prepack_qwen_weights(self.nano.audio_encoder)
        if fused_rms:
            from fused_runtime import load_fused_library,fusion_candidates,apply_fusion
            load_fused_library()
            apply_fusion(fusion_candidates(self.nano.llm),rms=True,silu=False)
        if encoder_backend == 'auto':
            from om_encoder import HybridOmEncoder
            self.nano.audio_encoder=HybridOmEncoder(self.nano.audio_encoder,ROOT/'encoder_64.om')
        elif encoder_backend != 'torch':
            raise ValueError('encoder_backend must be torch or auto')
        self.engine = NanoQwenEngine(self.nano.llm, max_tokens=max_tokens, reuse_kv=False)
        self.tokenizer = self.wrapper.kwargs['tokenizer']
        eos = self.nano.llm.generation_config.eos_token_id
        self.eos = eos if isinstance(eos, list) else [eos]
        if num_beams not in (1,4):
            raise ValueError('num_beams must be 1 or 4')
        self.num_beams=num_beams
        if beam_backend not in ('hf','shared'):raise ValueError('beam_backend must be hf or shared')
        self.beam_backend=beam_backend
        self.beam_adapter_ready=False
        if num_beams==4:
            self._enable_beam_adapter()

    def _enable_beam_adapter(self):
        if not self.beam_adapter_ready:
            from tsasr_f210.npu_ops import adapt_beam_search
            adapt_beam_search(self.nano.llm)
            self.beam_adapter_ready=True

    def transcribe(self, audio,num_beams=None):
        torch = self.torch
        beams=self.num_beams if num_beams is None else num_beams
        if beams not in (1,4):raise ValueError('num_beams must be 1 or 4')
        if beams==4:self._enable_beam_adapter()
        with torch.inference_mode(), torch.autocast('npu', dtype=torch.float16):
            torch.npu.synchronize()
            start = time.perf_counter()
            runtime = dict(self.wrapper.kwargs)
            runtime.pop('frontend', None)
            runtime.pop('tokenizer', None)
            runtime.update(device='npu:0', language=None, use_itn=False)
            embeds, _, batch, _, _ = self.nano.inference_prepare(
                [self.nano.generate_chatml(self.nano.get_prompt([], None, True), str(audio))],
                key=['input'], tokenizer=self.tokenizer, frontend=self.wrapper.kwargs['frontend'], **runtime)
            mask = batch.get('attention_mask')
            if mask is not None and not bool(mask.all()):
                raise ValueError('Only unpadded batch=1 is supported')
            embeds = embeds.to(next(self.nano.llm.parameters()).dtype)
            torch.npu.synchronize()
            frontend_end = time.perf_counter()
            if beams==1:
                self.engine.prepare(embeds)
                ids = self.engine.generate(embeds, self.eos)
            else:
                def generate_beams():
                    return self.nano.llm.generate(inputs_embeds=embeds,attention_mask=mask,
                        max_new_tokens=self.engine.max_tokens,do_sample=False,num_beams=4,
                        num_return_sequences=1,use_cache=True,length_penalty=1.0,early_stopping=True,
                        pad_token_id=self.nano.llm.config.pad_token_id or self.eos[0])[0].cpu().tolist()
                if self.beam_backend=='shared':
                    from beam_prefix import shared_beam_prefill
                    with shared_beam_prefill(self.nano.llm) as state:
                        ids=generate_beams()
                    if not state['used']:raise RuntimeError('Beam prefill sharing was not applied')
                else:ids=generate_beams()
            torch.npu.synchronize()
            text = self.tokenizer.decode(ids, skip_special_tokens=True)
            end = time.perf_counter()
            return dict(text=text, ids=ids, device='npu:0',num_beams=beams, seconds=end-start,
                beam_backend=self.beam_backend if beams==4 else 'greedy',
                prepare_seconds=frontend_end-start, decode_seconds=end-frontend_end,
                encoder_backend=getattr(self.nano.audio_encoder,'last_backend','torch_npu'),
                truncated=bool(ids and ids[-1] not in self.eos))

    def close(self):
        if hasattr(self.nano.audio_encoder,'close'):
            self.nano.audio_encoder.close()


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--audio', required=True, action='append')
    p.add_argument('--runs', type=int, default=3)
    p.add_argument('--warmup', type=int, default=1)
    p.add_argument('--model-root', type=Path, default=SHARED / 'model')
    p.add_argument('--output', type=Path, default=ROOT / 'resident_npu_results.json')
    p.add_argument('--no-fused-rms',action='store_true',help='Disable the locally built RMSNorm kernel')
    p.add_argument('--no-prepack-encoder',action='store_true')
    p.add_argument('--num-beams',type=int,choices=[1,4],default=1)
    p.add_argument('--beam-backend',choices=['hf','shared'],default='hf',
        help='beam4: original HF search, or the same search with shared acoustic prefill')
    p.add_argument('--encoder-backend',choices=['torch','auto'],default='torch',
        help='auto: use experimental OM for <=64 frames, original NPU encoder for longer inputs')
    a = p.parse_args()
    if a.runs < 1 or a.warmup < 0:
        p.error('Invalid run count')
    recognizer = NanoNpuRecognizer(a.model_root,prepack_encoder=not a.no_prepack_encoder,
        fused_rms=not a.no_fused_rms,encoder_backend=a.encoder_backend,num_beams=a.num_beams,beam_backend=a.beam_backend)
    import soundfile as sf
    records = []
    try:
        for audio in a.audio:
            for iteration in range(a.warmup+a.runs):
                row = recognizer.transcribe(audio)
                row.update(audio=audio, audio_seconds=sf.info(audio).duration, warmup=iteration<a.warmup)
                row['rtf'] = row['seconds'] / row['audio_seconds']
                records.append(row)
                print(json.dumps(row, ensure_ascii=False), flush=True)
                a.output.write_text(json.dumps(records, ensure_ascii=False, indent=2))
    finally:
        recognizer.close()

if __name__ == '__main__':
    main()
