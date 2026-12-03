"""One place for every knob. Precedence: defaults < settings.json < command line."""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, field, fields


@dataclass
class Config:
    # browser
    url: str = "https://duckduckgo.com"
    cdp: bool = False
    cdp_url: str = "http://localhost:9222"
    profile_dir: str = "jev_profile"          # persistent Chromium profile (stay logged in)
    # ASR
    asr_path: str = "himalaya-ai/whisper-medium-nepali-final"
    asr_backend: str = "auto"                 # auto | ct2 | hf
    device: str = "cpu"                       # cpu | cuda
    compute_type: str = "int8"                # ct2 only: int8 | int8_float16 | float16 | float32 | default
    hf_dynamic_quant: bool = False            # hf backend on CPU: torch int8 dynamic quantization
    beam_size: int = 1
    # audio
    mode: str = "ptt"                         # ptt | auto
    ptt_key: str = "f9"
    mic: int | None = None                    # None = system default; see --list-mics
    thresh: float | None = None               # None = auto-calibrate
    silence_s: float = 0.7
    max_s: float = 12.0
    min_s: float = 0.3
    preroll_s: float = 0.4
    use_vad: bool = True
    save_audio: bool = False
    # policy
    t_intent: float = 0.8
    t_risky: float = 0.5
    confirm_timeout_s: float = 8.0
    allowed_sites: list = field(default_factory=list)   # [] = no restriction
    # files
    ckpt: str = "jev_lite.pt"
    aliases_file: str = "aliases.json"
    log_file: str = "logs.jsonl"
    audio_dir: str = "audio_logs"
    beep: bool = False
    # read aloud (Himalaya TTS, cloned voice)
    tts_repo: str = "himalaya-ai/himalaya-tts-115m"
    tts_voice: str = "voices/my_voice.wav"   # 3-5 s of clean speech from a voice you may clone
    tts_voice_en: str | None = None           # optional different voice prompt for English
    tts_device: str | None = None             # None = cuda if available, else cpu
    tts_max_chars: int = 3000                 # how much of a page to read at once
    tts_popup_timeout_s: float = 20.0
    tts_preload: bool = False                 # load the TTS model at startup instead of on first use
    speaker: int | None = None                # output device index (None = system default)
    use_rules: bool = True                    # high-precision rules for search / sites / dictation


def _parser():
    ap = argparse.ArgumentParser(description="JEV-lite voice browser agent")
    ap.add_argument("url", nargs="?", help="page to open first (ignored with --cdp)")
    ap.add_argument("--settings", default="settings.json")
    ap.add_argument("--list-mics", action="store_true")
    ap.add_argument("--cdp", action="store_true", default=None, help="attach to your own Chrome")
    ap.add_argument("--cdp-url", dest="cdp_url")
    ap.add_argument("--asr-path", dest="asr_path", help="folder of your quantized model (or hub id)")
    ap.add_argument("--asr-backend", dest="asr_backend", choices=["auto", "ct2", "hf"])
    ap.add_argument("--device", choices=["cpu", "cuda"])
    ap.add_argument("--compute-type", dest="compute_type")
    ap.add_argument("--hf-dynamic-quant", dest="hf_dynamic_quant", action="store_true", default=None)
    ap.add_argument("--beam-size", dest="beam_size", type=int)
    ap.add_argument("--mode", choices=["ptt", "auto"])
    ap.add_argument("--ptt-key", dest="ptt_key")
    ap.add_argument("--mic", type=int)
    ap.add_argument("--thresh", type=float)
    ap.add_argument("--no-vad", dest="use_vad", action="store_false", default=None)
    ap.add_argument("--save-audio", dest="save_audio", action="store_true", default=None)
    ap.add_argument("--t-intent", dest="t_intent", type=float)
    ap.add_argument("--allow", dest="allowed_sites", action="append", help="allowed site (repeatable)")
    ap.add_argument("--ckpt")
    ap.add_argument("--beep", action="store_true", default=None)
    ap.add_argument("--no-rules", dest="use_rules", action="store_false", default=None)
    ap.add_argument("--tts-voice", dest="tts_voice")
    ap.add_argument("--tts-voice-en", dest="tts_voice_en")
    ap.add_argument("--tts-preload", dest="tts_preload", action="store_true", default=None)
    ap.add_argument("--speaker", type=int)
    return ap


def load_config(argv=None):
    args = _parser().parse_args(argv)
    cfg = Config()
    names = {f.name for f in fields(Config)}
    if os.path.exists(args.settings):
        try:
            with open(args.settings, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            raise SystemExit(f"cannot read {args.settings}: {e}")
        for k, v in data.items():
            if k in names:
                setattr(cfg, k, v)
            else:
                print(f"[warn] unknown key in {args.settings}: {k}")
    for k, v in vars(args).items():
        if k in names and v is not None:
            setattr(cfg, k, v)
    if cfg.mode not in ("ptt", "auto"):
        raise SystemExit("mode must be ptt or auto")
    cfg.allowed_sites = [s.lower().removeprefix("www.") for s in cfg.allowed_sites]
    return cfg, args