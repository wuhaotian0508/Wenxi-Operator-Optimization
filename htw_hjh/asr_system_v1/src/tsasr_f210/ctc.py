"""Text-only CTC decoding; an explicit alternative to Nano's Qwen decoder."""
import torch
from functools import lru_cache


@lru_cache(maxsize=16)
def _resampler(rate):
    import torchaudio
    return torchaudio.transforms.Resample(rate, 16000)


def load_waveform(path):
    import soundfile as sf
    waveform, rate = sf.read(str(path), dtype="float32", always_2d=True)
    waveform = torch.from_numpy(waveform.mean(axis=1))
    if waveform.numel() == 0:
        raise ValueError(f"Empty audio: {path}")
    return _resampler(rate)(waveform) if rate != 16000 else waveform


def decode_ctc(model, frontend, audio, device='npu:0'):
    from funasr.utils.load_utils import extract_fbank
    waveform = load_waveform(audio)
    speech, lengths = extract_fbank(waveform, frontend=frontend)
    encoded, lengths = model.encode(speech.to(device), lengths.to(device))
    decoded, _ = model.ctc_decoder(encoded, lengths)
    ids = model.ctc.ctc_lo(decoded).argmax(dim=-1)[0]
    ids = torch.unique_consecutive(ids)
    ids = ids[ids != model.blank_id].cpu().tolist()
    return [{'text': model.ctc_tokenizer.decode(ids).replace('<|nospeech|>', '')}]


def prepare_ctc(model, device='npu:0'):
    from .npu_ops import replace_linear, NpuLinear
    # The CTC route never invokes the language decoder or audio-to-LLM adapter.
    model.llm = None
    model.audio_adaptor = None
    replace_linear(model)
    for module in model.modules():
        if isinstance(module, NpuLinear):
            module.weight.data = module.weight.data.half()
            if module.bias is not None:
                module.bias.data = module.bias.data.half()
    return model.to(device).eval()
