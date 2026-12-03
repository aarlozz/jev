"""ASR backends behind one tiny interface:  asr.transcribe(float32_16k_array) -> str

ct2 : faster-whisper / CTranslate2 folder (the usual int8 "quantized" format; fastest on CPU)
hf  : Hugging Face Whisper folder or hub id (optionally torch int8 dynamic quantization on CPU)
"""
from __future__ import annotations

import os
import time

import numpy as np

SR = 16000


def detect_backend(path):
    if os.path.isdir(path):
        return "ct2" if "model.bin" in set(os.listdir(path)) else "hf"
    if os.path.isfile(path):
        raise ValueError(
            f"{path} is a single file (GGML/GGUF/.pt). whisper.cpp files are not supported here; "
            "convert to CTranslate2 (ct2-transformers-converter) or point --asr-path at a HF folder.")
    return "hf"   # looks like a hub id


class CT2ASR:
    def __init__(self, cfg):
        try:
            from faster_whisper import WhisperModel
        except ImportError as e:
            raise RuntimeError("pip install faster-whisper") from e
        self.beam = cfg.beam_size
        self.name = f"ct2:{cfg.asr_path} ({cfg.device}, {cfg.compute_type})"
        self.model = WhisperModel(cfg.asr_path, device=cfg.device, compute_type=cfg.compute_type)

    def transcribe(self, audio):
        segs, _ = self.model.transcribe(
            audio, language="ne", task="transcribe", beam_size=self.beam, temperature=0.0,
            condition_on_previous_text=False, without_timestamps=True, vad_filter=False)
        return " ".join(s.text.strip() for s in segs).strip()


class HFASR:
    def __init__(self, cfg):
        import torch
        from transformers import pipeline
        use_gpu = cfg.device == "cuda" and torch.cuda.is_available()
        if cfg.device == "cuda" and not use_gpu:
            print("[warn] --device cuda requested but torch has no CUDA; running on CPU")
        dtype = torch.float16 if use_gpu else torch.float32
        kw = dict(model=cfg.asr_path, device=0 if use_gpu else -1)
        try:
            self.pipe = pipeline("automatic-speech-recognition", dtype=dtype, **kw)
        except TypeError:                                   # older transformers
            self.pipe = pipeline("automatic-speech-recognition", torch_dtype=dtype, **kw)
        quant = ""
        if cfg.hf_dynamic_quant and not use_gpu:
            self.pipe.model = torch.quantization.quantize_dynamic(
                self.pipe.model, {torch.nn.Linear}, dtype=torch.qint8)
            quant = ", int8-dynamic"
        self.beam = cfg.beam_size
        self.name = f"hf:{cfg.asr_path} ({'cuda' if use_gpu else 'cpu'}{quant})"

    def transcribe(self, audio):
        out = self.pipe({"raw": audio, "sampling_rate": SR},
                        generate_kwargs={"language": "nepali", "task": "transcribe",
                                         "num_beams": self.beam, "max_new_tokens": 64})
        return out["text"].strip()


def load_asr(cfg):
    backend = cfg.asr_backend
    if backend == "auto":
        backend = detect_backend(cfg.asr_path)
    t0 = time.perf_counter()
    asr = {"ct2": CT2ASR, "hf": HFASR}[backend](cfg)
    asr.transcribe((np.random.randn(SR) * 0.005).astype(np.float32))   # warm-up: first call is slow
    asr.load_s = time.perf_counter() - t0
    return asr
