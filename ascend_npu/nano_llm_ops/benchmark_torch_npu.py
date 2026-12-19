"""Compare original HF generation and a dedicated PyTorch-NPU decode engine."""
import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parent
SHARED = Path('/home/HwHiAiUser/work/htw_hjh/asr')
sys.path.insert(0, str(SHARED / 'src'))
os.environ.update(TORCH_DEVICE_BACKEND_AUTOLOAD='0', HF_HUB_OFFLINE='1', MODELSCOPE_OFFLINE='1')
os.environ['TSASR_OP_CACHE'] = str(ROOT / 'op_cache')

def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--runs', type=int, default=3)
    p.add_argument('--audio', action='append')
    p.add_argument('--output', default=str(ROOT / 'torch_npu_results.json'))
    p.add_argument('--prepack', action='store_true', help='Also test preformatted NPU matrix weights')
    a = p.parse_args()
    if a.runs < 1:
        p.error('--runs must be positive')
    import torch
    from tsasr_f210.device import accelerator
    from tsasr_f210.npu_ops import adapt_nano, optimize_nano
    from funasr import AutoModel
    from transformers.modeling_utils import no_init_weights
    from torch_npu_engine import NanoQwenEngine
    import soundfile as sf
    torch.set_num_threads(4)
    torch.manual_seed(20260904)
    accelerator('npu:0')
    print('NPU initialized; loading original Nano checkpoint', flush=True)
    t = time.perf_counter()
    with no_init_weights():
        wrapper = AutoModel(model=str(SHARED / 'model/nano/Fun-ASR-Nano-2512'), device='cpu',
            disable_update=True, llm_conf={'llm_dtype':'fp32','load_kwargs':{'attn_implementation':'eager'}})
    nano = wrapper.model.eval()
    nano.llm.half()
    nano.llm_dtype = 'fp16'
    nano.to('npu:0')
    adapt_nano(nano)
    optimize_nano(nano)
    torch.npu.synchronize()
    load_s = time.perf_counter() - t
    engines = {'dedicated_dynamic': NanoQwenEngine(nano.llm, reuse_kv=False),
               'dedicated_reuse': NanoQwenEngine(nano.llm, reuse_kv=True)}
    packed_weights = []
    if a.prepack:
        import torch_npu
        from tsasr_f210.npu_ops import NpuLinear
        for module in nano.llm.modules():
            if isinstance(module, NpuLinear):
                original = module.weight
                packed = torch.nn.Parameter(torch_npu.npu_format_cast(original.detach(), 29), requires_grad=False)
                packed_weights.append((module, original, packed))
        torch.npu.synchronize()
        engines['dedicated_prepacked'] = NanoQwenEngine(nano.llm, reuse_kv=False)
        print(f'Prepared {len(packed_weights)} preformatted weights', flush=True)
    tokenizer = wrapper.kwargs['tokenizer']
    eos = nano.llm.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
    records = []
    output = Path(a.output)
    def save():
        summary = {}
        for audio in dict.fromkeys(row['audio'] for row in records):
            summary[audio] = {}
            for name in ['hf_generate', *engines]:
                rows = [row for row in records if row['audio'] == audio and row['engine'] == name and not row['warmup']]
                if rows:
                    summary[audio][name] = {'median_decode_seconds': statistics.median(row['seconds'] for row in rows),
                                           'all_ids_match': all(row['matches_reference'] for row in rows)}
        report = dict(device='npu:0', torch=torch.__version__, load_seconds=load_s, records=records, summary=summary,
            scope='Base Nano greedy beam=1, original weights, no LoRA, no CTC substitution. Decoder timings reuse identical acoustic embeddings. Preparation is timed separately; not microphone/VAD latency.')
        temporary = output.with_suffix('.tmp')
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        temporary.replace(output)
    with torch.inference_mode(), torch.autocast('npu', dtype=torch.float16):
        for audio in a.audio or [str(SHARED / 'examples/command.wav')]:
            runtime = dict(wrapper.kwargs)
            runtime.pop('frontend', None)
            runtime.pop('tokenizer', None)
            runtime.update(device='npu:0', language=None, use_itn=False)
            # Warm up frontend/encoder separately, retain a fresh measured preparation.
            def prepare():
                embeds, _, batch, _, _ = nano.inference_prepare(
                    [nano.generate_chatml(nano.get_prompt([], None, True), audio)],
                    key=['bench'], tokenizer=tokenizer, frontend=wrapper.kwargs['frontend'], **runtime)
                if batch.get('attention_mask') is not None and not bool(batch['attention_mask'].all()):
                    raise ValueError('Requires an unpadded single input')
                return embeds.to(next(nano.llm.parameters()).dtype), batch.get('attention_mask')
            prepare()
            torch.npu.synchronize()
            t = time.perf_counter()
            embeds, mask = prepare()
            torch.npu.synchronize()
            prepare_s = time.perf_counter() - t
            t = time.perf_counter()
            for engine in engines.values():
                engine.prepare(embeds)
            torch.npu.synchronize()
            engine_prepare_s = time.perf_counter() - t
            reference = None
            names = ['hf_generate', *engines]
            for iteration in range(a.runs + 1):
                order = names[iteration % len(names):] + names[:iteration % len(names)]
                for name in order:
                    for module, original, packed in packed_weights:
                        module.weight = packed if name == 'dedicated_prepacked' else original
                    print(f'{audio} iteration={iteration} engine={name}', flush=True)
                    torch.npu.synchronize()
                    t = time.perf_counter()
                    if name == 'hf_generate':
                        ids = nano.llm.generate(inputs_embeds=embeds, attention_mask=mask, max_new_tokens=64,
                            do_sample=False, num_beams=1, use_cache=True,
                            pad_token_id=nano.llm.config.pad_token_id or eos[0])[0].cpu().tolist()
                    else:
                        ids = engines[name].generate(embeds, eos)
                    torch.npu.synchronize()
                    seconds = time.perf_counter() - t
                    if reference is None:
                        reference = ids
                    row = dict(audio=audio, audio_seconds=sf.info(audio).duration, iteration=iteration, warmup=iteration==0,
                        engine=name, seconds=seconds, ids=ids, text=tokenizer.decode(ids, skip_special_tokens=True),
                        matches_reference=ids==reference, prepare_seconds=prepare_s, engine_prepare_seconds=engine_prepare_s)
                    records.append(row)
                    save()
                    print(json.dumps(row, ensure_ascii=False), flush=True)
    print(json.dumps(json.loads(output.read_text())['summary'], ensure_ascii=False, indent=2), flush=True)

if __name__ == '__main__':
    main()
