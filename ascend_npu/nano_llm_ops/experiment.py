"""Export the *loaded Nano decoder*, then compare identical embeddings, greedy decoding.

CPU is an explicit compatibility experiment, never an NPU fallback.
"""
import argparse
import contextlib
import ctypes as C
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
SHARED = Path('/home/HwHiAiUser/work/htw_hjh/asr')
os.environ.setdefault('TORCH_DEVICE_BACKEND_AUTOLOAD', '0')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('MODELSCOPE_OFFLINE', '1')
os.environ.setdefault('TSASR_OP_CACHE', str(ROOT / 'op_cache'))
sys.path.insert(0, str(SHARED / 'src'))

def main():
    import faulthandler
    faulthandler.enable()
    faulthandler.dump_traceback_later(120, repeat=True)
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--device', choices=['cpu', 'npu:0'], default='npu:0')
    p.add_argument('--audio', action='append')
    p.add_argument('--runs', type=int, default=3)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--export-only', action='store_true')
    p.add_argument('--library', default=str(ROOT / 'build/pocketllm/src/libpocketllm.so'))
    a = p.parse_args()
    os.environ['POCKETLLM_CPU_THREADS'] = str(a.threads)
    if a.runs < 1:
        p.error('--runs must be positive')
    import numpy as np
    import torch
    from funasr import AutoModel
    from transformers.modeling_utils import no_init_weights
    torch.set_num_threads(a.threads)
    torch.manual_seed(20260904)
    if a.device.startswith('npu'):
        from tsasr_f210.device import accelerator
        accelerator(a.device)
    print('Loading original Nano checkpoint', flush=True)
    with no_init_weights():
        wrapper = AutoModel(model=str(SHARED / 'model/nano/Fun-ASR-Nano-2512'),
            device='cpu', disable_update=True,
            llm_conf={'llm_dtype': 'fp32', 'load_kwargs': {'attn_implementation': 'eager'}})
    nano = wrapper.model.eval()
    gguf = ROOT / 'nano-qwen-f16.gguf'
    if not gguf.exists():
        hf = ROOT / 'exported-qwen'
        print('Exporting Nano-loaded Qwen weights (not a stock Qwen download)', flush=True)
        nano.llm.save_pretrained(hf, safe_serialization=True)
        wrapper.kwargs['tokenizer'].save_pretrained(hf)
        temporary = gguf.with_suffix('.partial.gguf')
        subprocess.run([sys.executable, str(SHARED / 'third_party/llama-ascendrc/convert_hf_to_gguf.py'),
            str(hf), '--outfile', str(temporary), '--outtype', 'f16'], check=True)
        temporary.replace(gguf)
    if a.export_only:
        return
    if a.device.startswith('npu'):
        nano.llm.half()
        nano.llm_dtype = 'fp16'
        nano.to(a.device)
        from tsasr_f210.npu_ops import adapt_nano, optimize_nano
        adapt_nano(nano)
        optimize_nano(nano)
    lib = C.CDLL(a.library)
    lib.nano_error.restype = C.c_char_p
    lib.nano_open.argtypes = [C.c_char_p, C.c_char_p]
    lib.nano_open.restype = C.c_void_p
    lib.nano_close.argtypes = [C.c_void_p]
    lib.nano_generate.argtypes = [C.c_void_p, C.c_void_p, C.c_int64, C.c_void_p, C.c_int, C.c_int, C.c_void_p]
    lib.nano_generate.restype = C.c_int
    before = time.perf_counter()
    print('Opening PocketLLM session', flush=True)
    handle = lib.nano_open(os.fsencode(gguf), b'ascend' if a.device.startswith('npu') else b'cpu')
    if not handle:
        raise RuntimeError(lib.nano_error().decode())
    load_seconds = time.perf_counter() - before
    print(f'PocketLLM loaded in {load_seconds:.3f}s', flush=True)
    eos = nano.llm.generation_config.eos_token_id
    eos = np.asarray(eos if isinstance(eos, list) else [eos], dtype=np.int32)
    records = []
    def sync():
        if a.device.startswith('npu'):
            torch.npu.synchronize()
    def autocast():
        return torch.autocast('npu', dtype=torch.float16) if a.device.startswith('npu') else contextlib.nullcontext()
    try:
        for audio in a.audio or [str(SHARED / 'examples/command.wav')]:
            print(f'Preparing embeddings: {audio}', flush=True)
            with torch.inference_mode(), autocast():
                runtime = dict(wrapper.kwargs)
                runtime.pop('frontend', None)
                runtime.pop('tokenizer', None)
                runtime.update(device=a.device, language=None, use_itn=False)
                sync()
                t = time.perf_counter()
                embeds, _, batch, _, _ = nano.inference_prepare(
                    [nano.generate_chatml(nano.get_prompt([], None, True), audio)],
                    key=['probe'], tokenizer=wrapper.kwargs['tokenizer'],
                    frontend=wrapper.kwargs['frontend'], **runtime)
                sync()
                prepare_s = time.perf_counter() - t
                mask = batch.get('attention_mask')
                if mask is not None and not bool(mask.all()):
                    raise RuntimeError('Prototype requires unpadded batch=1 embeddings')
                t = time.perf_counter()
                host = np.ascontiguousarray(embeds.float().cpu().numpy()[0])
                transfer_s = time.perf_counter() - t
                for iteration in range(a.runs + 1):
                    # Alternate order; iteration zero is warmup for both engines.
                    row = dict(audio=audio, iteration=iteration, warmup=iteration == 0,
                               prepare_seconds=prepare_s, embedding_transfer_seconds=transfer_s)
                    for engine in (['torch', 'pocketllm'] if iteration % 2 == 0 else ['pocketllm', 'torch']):
                        print(f'Iteration {iteration}, engine {engine}', flush=True)
                        sync()
                        t = time.perf_counter()
                        if engine == 'torch':
                            ids = nano.llm.generate(inputs_embeds=embeds.to(next(nano.llm.parameters()).dtype),
                                attention_mask=mask, max_new_tokens=64, do_sample=False, num_beams=1,
                                use_cache=True, pad_token_id=nano.llm.config.pad_token_id or int(eos[0]))[0].cpu().tolist()
                        else:
                            out = np.empty(64, dtype=np.int32)
                            count = lib.nano_generate(handle, host.ctypes.data, len(host), eos.ctypes.data,
                                                      len(eos), 64, out.ctypes.data)
                            if count < 0:
                                raise RuntimeError(lib.nano_error().decode())
                            ids = out[:count].tolist()
                        sync()
                        row[engine + '_seconds'] = time.perf_counter() - t
                        row[engine + '_ids'] = ids
                        row[engine + '_text'] = wrapper.kwargs['tokenizer'].decode(ids, skip_special_tokens=True)
                    row['ids_equal'] = row['torch_ids'] == row['pocketllm_ids']
                    records.append(row)
                    print(json.dumps(row, ensure_ascii=False), flush=True)
                    (ROOT / 'results.json').write_text(json.dumps(dict(device=a.device,
                        note=('NPU comparison; include embedding transfer overhead when estimating end-to-end latency.'
                              if a.device.startswith('npu') else
                              'CPU uses FP32 torch versus F16 GGUF; not an NPU speed result. Shared embeddings exclude repeated frontend work.'),
                        pocket_load_seconds=load_seconds, records=records), ensure_ascii=False, indent=2))
    finally:
        lib.nano_close(handle)

if __name__ == '__main__':
    main()
