"""
Record the short voice sample the TTS will clone.

  python record_voice.py --mic 2            # records 6 s and saves voices/my_voice.wav
  python record_voice.py --mic 2 --out voices/english.wav

Only record a voice you have permission to clone (your own is best).
Speak naturally and clearly, in a quiet room, no music. Then set it in settings.json:
  "tts_voice": "voices/my_voice.wav"
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import sounddevice as sd
import soundfile as sf

SAMPLE = "नमस्ते, आज मौसम निकै राम्रो छ। म आफ्नो आवाज रेकर्ड गर्दैछु।"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mic", type=int, default=None)
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--out", default="voices/my_voice.wav")
    a = ap.parse_args()

    sr = None
    for rate in (24000, 16000):
        try:
            sd.check_input_settings(device=a.mic, channels=1, samplerate=rate)
            sr = rate
            break
        except Exception:
            continue
    if sr is None:
        raise SystemExit("this microphone supports neither 24 kHz nor 16 kHz; try another --mic (python voice_agent.py --list-mics)")

    print("\nRead this naturally when recording starts:\n")
    print("   ", SAMPLE, "\n")
    input("Press Enter to start recording ... ")
    audio = sd.rec(int(a.seconds * sr), samplerate=sr, channels=1, dtype="float32", device=a.mic)
    print(f"recording {a.seconds:.0f} s ...")
    sd.wait()
    x = audio[:, 0]

    loud = np.flatnonzero(np.abs(x) > 0.02)                   # trim leading/trailing silence
    if len(loud) == 0:
        raise SystemExit("recorded only silence. Wrong --mic, or the mic is muted.")
    x = x[max(0, loud[0] - int(0.15 * sr)): min(len(x), loud[-1] + int(0.15 * sr))]
    peak = float(np.abs(x).max())
    x = x * (0.9 / peak)
    dur = len(x) / sr
    if dur < 3:
        print(f"[warn] only {dur:.1f} s of speech; 3-5 s works best. Record again and talk longer.")
    if peak < 0.05:
        print("[warn] very quiet recording; raise the microphone volume in Windows.")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    sf.write(a.out, x, sr)
    print(f"\nsaved {a.out} ({dur:.1f} s, {sr} Hz). Playing it back ...")
    sd.play(x, sr)
    sd.wait()
    print("Happy with it? Put this in settings.json:  \"tts_voice\": \"" + a.out.replace("\\", "/") + "\"")


if __name__ == "__main__":
    main()