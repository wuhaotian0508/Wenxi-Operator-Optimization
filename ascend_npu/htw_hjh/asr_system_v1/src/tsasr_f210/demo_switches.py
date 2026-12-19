"""Demo switches: high-confidence presence early-accept and CTC fast decode.

Installed by ResidentBackend from env vars:

  TSASR_PRESENCE_EARLY=1        presence on the first 2 s; p >= 0.95 -> accept
  TSASR_PRESENCE_EARLY_THR=0.95
  TSASR_PRESENCE_EARLY_SEC=2.0
  TSASR_ASR_MODE=ctc            decode the command with the CTC head (fast, less accurate)
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import soundfile as sf


def install_presence_early(model, threshold: float = 0.95, seconds: float = 2.0):
    if getattr(model, "_presence_early", None) is not None:
        return
    scratch = (
        Path(model._scratch.name)
        if hasattr(model, "_scratch")
        else Path("/dev/shm/tsasr-f210")
    )
    scratch.mkdir(parents=True, exist_ok=True)
    original = model._presence_scores

    def fast(enrollment_path, command_path, extracted_path):
        try:
            stamp = time.time_ns()
            cmd2 = scratch / f"early_cmd_{stamp}.wav"
            b2 = scratch / f"early_b_{stamp}.wav"
            for source, dest in ((command_path, cmd2), (extracted_path, b2)):
                audio, rate = sf.read(str(source), dtype="float32")
                sf.write(
                    str(dest), audio[: int(seconds * rate)], rate, subtype="PCM_16"
                )
            scores = original(enrollment_path, cmd2, b2)
            probability, _ = model._presence(*scores)
            if float(probability) >= threshold:
                return scores
        except BaseException:
            pass
        return original(enrollment_path, command_path, extracted_path)

    model._presence_scores = fast
    model._presence_early = (float(threshold), float(seconds))


def install_ctc_decode(model):
    if getattr(model, "_ctc_decode", False):
        return
    import torch

    def ctc(path, num_beams=None, cancel_event=None):
        from funasr.utils.load_utils import extract_fbank

        nano = model.nano_wrapper.model
        audio, _rate = sf.read(str(path), dtype="float32")
        with torch.inference_mode(), torch.autocast("npu", dtype=torch.float16):
            speech, lengths = extract_fbank(
                audio, frontend=model.nano_wrapper.kwargs["frontend"]
            )
            encoded, encoded_lengths = nano.encode(
                speech.to(model.device), lengths.to(model.device)
            )
            decoded, _ = nano.ctc_decoder(encoded, encoded_lengths)
            ids = nano.ctc.ctc_lo(decoded).argmax(-1)[0]
            ids = torch.unique_consecutive(ids).cpu().tolist()
            text = nano.ctc_tokenizer.decode([i for i in ids if i != nano.blank_id])
        return text.replace("<|nospeech|>", "").strip()

    model._transcribe = ctc
    model._ctc_decode = True


def _ctc_with_conf(model, path):
    """CTC text plus mean max-prob over non-blank frames (probability, not log)."""
    import torch
    from funasr.utils.load_utils import extract_fbank

    nano = model.nano_wrapper.model
    audio, _rate = sf.read(str(path), dtype="float32")
    with torch.inference_mode(), torch.autocast("npu", dtype=torch.float16):
        speech, lengths = extract_fbank(
            audio, frontend=model.nano_wrapper.kwargs["frontend"]
        )
        encoded, encoded_lengths = nano.encode(
            speech.to(model.device), lengths.to(model.device)
        )
        decoded, _ = nano.ctc_decoder(encoded, encoded_lengths)
        logits = nano.ctc.ctc_lo(decoded)
        logp = logits.float().log_softmax(-1)
        maxp = logp.max(-1).values[0]
        frame_ids = logits[0].argmax(-1)
        mask = frame_ids.ne(nano.blank_id)
        conf = (
            float(torch.exp(maxp[mask]).mean().item())
            if mask.any()
            else float(torch.exp(maxp).mean().item())
        )
        ids = torch.unique_consecutive(frame_ids).cpu().tolist()
        text = nano.ctc_tokenizer.decode([i for i in ids if i != nano.blank_id])
    return text.replace("<|nospeech|>", "").strip(), conf


def install_ctc_cascade(model, threshold: float = 0.85):
    if getattr(model, "_ctc_cascade", None) is not None:
        return
    original = model._transcribe

    def cascade(path, num_beams=None, cancel_event=None):
        try:
            text, conf = _ctc_with_conf(model, path)
            if conf >= threshold:
                return text
        except BaseException:
            pass
        return original(path, num_beams=num_beams, cancel_event=cancel_event)

    model._transcribe = cascade
    model._ctc_cascade = float(threshold)


def install_from_env(model) -> None:
    if os.environ.get("TSASR_PRESENCE_EARLY") == "1":
        install_presence_early(
            model,
            float(os.environ.get("TSASR_PRESENCE_EARLY_THR", "0.95")),
            float(os.environ.get("TSASR_PRESENCE_EARLY_SEC", "2.0")),
        )
    mode = os.environ.get("TSASR_ASR_MODE", "llm").lower()
    if mode == "ctc":
        install_ctc_decode(model)
    elif mode == "cascade":
        install_ctc_cascade(model, float(os.environ.get("TSASR_CTC_CONF", "0.85")))


def uninstall(model) -> None:
    if getattr(model, "_presence_early", None) is not None:
        # the wrapper closes over the original; re-bind from the class
        model._presence_scores = type(model)._presence_scores.__get__(
            model, type(model)
        )
        model._presence_early = None
    if getattr(model, "_ctc_decode", False):
        model._transcribe = type(model)._transcribe.__get__(model, type(model))
        model._ctc_decode = False
