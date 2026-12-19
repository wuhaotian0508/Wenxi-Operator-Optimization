"""Load once; use resident NPU CTC for wake detection and Nano/F210 for commands."""
from pathlib import Path
import tempfile
import os
import time


class ResidentBackend:
    def __init__(self, root, device='npu:0', command_decoder='llm', full_f210=False, pack_qwen=False, full_model=None):
        import torch
        from tsasr_f210.device import accelerator
        from tsasr_f210.npu_ops import adapt_nano, optimize_nano
        self.torch, self.device = torch, device
        print('Initializing NPU...', flush=True)
        self.accelerator = accelerator(device)
        print('NPU initialized; loading ASR...', flush=True)
        self.command_decoder = command_decoder
        self.speculative_enrollment = os.environ.get("TSASR_SPECULATIVE_ENROLLMENT", "0") == "1"
        self.last_f210_result = None
        self.scratch = tempfile.TemporaryDirectory(prefix='voice_assistant_')
        self.full = None
        root = Path(root).resolve()
        if full_f210:
            from tsasr_f210 import F210ModelPaths, F210TSASR
            self.full = full_model if full_model is not None else F210TSASR(F210ModelPaths.from_root(root), device=device)
            self.wrapper = self.full.nano_wrapper
        else:
            from funasr import AutoModel
            from transformers.modeling_utils import no_init_weights
            with no_init_weights():
                self.wrapper = AutoModel(model=str(root/'nano/Fun-ASR-Nano-2512'), device='cpu',
                    disable_update=True, llm_conf={'llm_dtype': 'fp32', 'load_kwargs': {'attn_implementation': 'eager'}})
            self.wrapper.model.llm.half()
            self.wrapper.model.llm_dtype = 'fp16'
            self.wrapper.model.to(device).eval()
            if device.startswith('npu'):
                adapt_nano(self.wrapper.model)
                optimize_nano(self.wrapper.model)
            self.wrapper.kwargs['device'] = device
        self.model = self.wrapper.model
        if self.full is not None:
            from tsasr_f210.dae_downsample import factor_from_env, install
            _dae_factor = factor_from_env()
            if _dae_factor > 1:
                install(self.full, _dae_factor)
            from tsasr_f210.demo_switches import install_from_env
            install_from_env(self.full)
        self.enrollment_future = None
        self.enrollment_worker = None
        self.prefetch_status = {
            'state': 'idle', 'submitted_at': None, 'started_at': None,
            'finished_at': None, 'wait_seconds': 0.0,
        }
        if self.full is not None:
            from concurrent.futures import ThreadPoolExecutor
            self.enrollment_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='f210_enrollment')
        if pack_qwen:
            from tsasr_f210.npu_ops import fuse_qwen
            fuse_qwen(self.model)
        if self.model.ctc_decoder is None:
            raise RuntimeError('CTC head required for resident wake-word recognition')

    def warmup(self, audio):
        print('Warming wake and command decoders...', flush=True)
        import soundfile as sf
        import numpy as np
        from scipy.signal import resample_poly
        import math
        wave, rate = sf.read(audio, dtype='float32', always_2d=True)
        wave = wave.mean(axis=1)
        if rate != 16000:
            g = math.gcd(rate, 16000)
            wave = resample_poly(wave, 16000//g, rate//g)
        pcm = (np.clip(wave, -1, 1)*32767).astype('<i2').tobytes()
        wake_text = self.transcribe(pcm, wake=True)
        command_text = self.transcribe(pcm, wake=False, enrollment=pcm, wake_word='你好科慕')
        print('Warmup:', {'wake_decoder': wake_text, 'command_decoder': command_text}, flush=True)

    def prepare_enrollment(self, pcm, wake_word):
        if self.full is None:
            return
        import numpy as np
        import soundfile as sf
        if self.enrollment_future is not None:
            self.enrollment_future.result()
        path = Path(self.scratch.name) / 'wake.wav'
        sf.write(path, np.frombuffer(pcm, dtype='<i2'), 16000, subtype='PCM_16')
        submitted = time.perf_counter()
        self.prefetch_status.update({
            'state': 'queued', 'submitted_at': submitted,
            'started_at': None, 'finished_at': None, 'wait_seconds': 0.0,
        })
        def prepare():
            started = time.perf_counter()
            self.prefetch_status.update({'state': 'running', 'started_at': started})
            if self.device.split(':')[0] in {'npu', 'cuda'}:
                self.accelerator.set_device(self.device)
            try:
                self.full.prepare_enrollment(path, wake_word)
            except BaseException:
                self.prefetch_status.update({'state': 'failed', 'finished_at': time.perf_counter()})
                raise
            self.prefetch_status.update({'state': 'ready', 'finished_at': time.perf_counter()})
        self.enrollment_future = self.enrollment_worker.submit(prepare)
        self._stream_wake_pcm = pcm
        self._stream_wake_word = wake_word
        self._stream = None
        self._stream_buf = []
        self._stream_a = None
        self._stream_refs = None

    def _maybe_start_stream(self):
        if self.full is None or getattr(self, '_stream', None) is not None:
            return
        if self.enrollment_future is not None and not self.enrollment_future.done():
            return
        prepared = getattr(self.full, '_prepared_enrollment', None)
        if prepared is None:
            return
        from voice_assistant.streaming_dae import StreamingDAE
        self._stream_a = prepared.get('path')
        self._stream_refs = prepared.get('references')
        self._stream = StreamingDAE(self.full, prepared, self._stream_wake_word,
                                    Path(self.scratch.name) / 'stream')
        if self._stream_a is None:
            self._stream = None
            return
        for chunk in getattr(self, '_stream_buf', []):
            self._stream.push(chunk)
        self._stream_buf = []

    def push_stream(self, pcm):
        import os
        if self.full is None or os.environ.get('TSASR_DAE_STREAM', '1') == '0':
            return
        self._stream_buf.append(pcm)
        self._maybe_start_stream()
        if getattr(self, '_stream', None) is not None and self._stream_buf:
            for chunk in self._stream_buf:
                self._stream.push(chunk)
            self._stream_buf = []

    def take_streamed_b(self):
        import os
        if os.environ.get('TSASR_DAE_STREAM', '1') == '0':
            return None
        # A short command can end before the enrollment prefetch (A) finishes;
        # wait for it (bounded) so the buffered audio can still be streamed.
        if (self.full is not None and getattr(self, '_stream', None) is None
                and self.enrollment_future is not None):
            try:
                self.enrollment_future.result(timeout=15)
            except BaseException:
                return None
        self._maybe_start_stream()
        stream = getattr(self, '_stream', None)
        self._stream = None
        if stream is None:
            return None
        try:
            return stream.finish()
        except BaseException:
            return None

    def transcribe(self, pcm, wake=False, enrollment=None, wake_word=None, b_path=None):
        import numpy as np
        torch, nano = self.torch, self.model
        audio = np.frombuffer(pcm, dtype='<i2').astype('float32')/32768
        with torch.inference_mode(), torch.autocast(self.device.split(':')[0], dtype=torch.float16):
            if wake or self.command_decoder == 'ctc' and self.full is None:
                from funasr.utils.load_utils import extract_fbank
                speech, lengths = extract_fbank(audio, frontend=self.wrapper.kwargs['frontend'])
                encoded, encoded_lengths = nano.encode(speech.to(self.device), lengths.to(self.device))
                decoded, _ = nano.ctc_decoder(encoded, encoded_lengths)
                ids = nano.ctc.ctc_lo(decoded).argmax(-1)[0]
                # Decode only valid frames; waveform is unpadded batch=1.
                ids = torch.unique_consecutive(ids).cpu().tolist()
                text = nano.ctc_tokenizer.decode([i for i in ids if i != nano.blank_id])
                return text.replace('<|nospeech|>', '').strip()
            if self.full is not None:
                import soundfile as sf
                if self.enrollment_future is not None:
                    wait_started = time.perf_counter()
                    self.enrollment_future.result()
                    waited = time.perf_counter() - wait_started
                    self.prefetch_status['wait_seconds'] = waited
                    self.enrollment_future = None
                wake_path, command_path = [Path(self.scratch.name)/p for p in ('wake.wav', 'command.wav')]
                sf.write(wake_path, np.frombuffer(enrollment, dtype='<i2'), 16000, subtype='PCM_16')
                sf.write(command_path, np.frombuffer(pcm, dtype='<i2'), 16000, subtype='PCM_16')
                if b_path is not None and getattr(self, '_stream_a', None) is not None:
                    original = self.full._extract
                    a_path, refs, streamed = Path(self._stream_a), self._stream_refs, Path(b_path)

                    def use_streamed(wake_audio, command_audio, text):
                        self.full._active_enrollment_references = refs
                        return a_path, streamed, [], []

                    self.full._extract = use_streamed
                    try:
                        result = self.full.infer(wake_path, command_path, wake_word)
                    finally:
                        self.full._extract = original
                else:
                    result = self.full.infer(wake_path, command_path, wake_word)
                result['enrollment_prefetch'] = dict(self.prefetch_status)
                self.last_f210_result = result
                return str(result['output'])
            decoder = nano.ctc_decoder
            try:
                # Text-only commands do not need CTC timestamps/forced alignment.
                nano.ctc_decoder = None
                result = self.wrapper.generate(input=torch.from_numpy(audio), device=self.device, llm_dtype='fp16',
                    max_length=64, llm_kwargs={'do_sample': False, 'num_beams': 1})
                self.accelerator.synchronize()
                return str(result[0].get('text', '')).strip()
            finally:
                nano.ctc_decoder = decoder

    def close(self):
        if self.enrollment_worker is not None:
            self.enrollment_worker.shutdown(wait=True, cancel_futures=True)
        if self.full is not None:
            self.full.close()
        self.scratch.cleanup()
