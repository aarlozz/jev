"""
Mic test for the voice agent. Run it from the same folder and environment.

  python mic_test.py              # list mics, test the default one
  python mic_test.py 1            # test input device number 1
  python mic_test.py 1 --asr      # also run Himalaya Whisper + JEV on what you said

It tells you: which mic is used, the background noise level, your speech level,
a suggested `thresh` for voice_agent.py, and saves mic_test.wav so you can listen back.
"""
import sys
import wave

import numpy as np
import sounddevice as sd

SR = 16000


def rms(x):
    return float(np.sqrt((x ** 2).mean()))


def record(seconds, device):
    a = sd.rec(int(seconds * SR), samplerate=SR, channels=1, dtype="float32", device=device)
    sd.wait()
    return a[:, 0]


args = [a for a in sys.argv[1:] if not a.startswith("--")]
device = int(args[0]) if args else None

print("Input devices:")
default_in = sd.default.device[0]
for i, d in enumerate(sd.query_devices()):
    if d["max_input_channels"] > 0:
        print(f"  {i}: {d['name']}" + ("   <- default" if i == default_in else ""))
print("\nUsing device:", device if device is not None else f"default ({default_in})")

print("\nStay SILENT for 2 seconds...")
noise = record(2, device)
nf = rms(noise)

input("\nPress Enter, then say a command (e.g. 'तल जाउ') within 3 seconds... ")
speech = record(3, device)
print("recorded.")

chunks = [rms(speech[i:i + 1600]) for i in range(0, len(speech) - 1599, 1600)]
peak = max(chunks)
print("\nlevel per 0.1s:", " ".join(f"{c:.3f}" for c in chunks))
print(f"noise floor : {nf:.4f}")
print(f"speech peak : {peak:.4f}")

if peak < 0.002:
    print("\nRESULT: almost silent. Wrong device, or Windows is blocking the mic.")
    print("  -> try another device number: python mic_test.py <number>")
    print("  -> Windows Settings > Privacy & security > Microphone > allow desktop apps")
elif peak < 2 * nf:
    print("\nRESULT: speech is barely above the background noise. Move closer or pick another mic.")
else:
    suggested = round(float(np.sqrt(max(nf, 1e-4) * peak)), 4)
    print("\nRESULT: mic works.")
    print(f"  -> in voice_agent.py use thresh={suggested}")
    if device is not None:
        print(f"  -> and add near the top of voice_agent.py:  sd.default.device = ({device}, None)")

with wave.open("mic_test.wav", "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes((np.clip(speech, -1, 1) * 32767).astype(np.int16).tobytes())
print("\nsaved mic_test.wav (play it to hear what the program hears)")

if "--asr" in sys.argv:
    from transformers import pipeline
    from voice_agent import ASR_MODEL
    from jev_lite import JEVLite, decide

    print("\nloading Whisper...")
    asr = pipeline("automatic-speech-recognition", model=ASR_MODEL)
    text = asr({"raw": speech, "sampling_rate": SR},
               generate_kwargs={"language": "nepali", "task": "transcribe"})["text"].strip()
    print("Whisper heard:", repr(text))
    o = JEVLite().ask(text)
    print("JEV decision :", decide(o), o)