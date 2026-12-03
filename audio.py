"""Audio capture.

* Mic        - one persistent input stream (no 100 ms open delay that clips the first syllable)
* PushToTalk - global hold-to-talk key (pynput)
* Recorder   - turns the stream into one utterance (push-to-talk or auto/energy mode)
* SpeechGate - Silero VAD (or an energy fallback): rejects noise, trims silence, normalises
"""
from __future__ import annotations

import queue
import threading
import time
from collections import deque

import numpy as np

from ui import say

SR = 16000
BLOCK = 1600  # 0.1 s


def rms(x):
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0


def list_mics():
    import sounddevice as sd
    print(sd.query_devices())
    print("\nuse:  python voice_agent.py --mic <index>")


class Mic:
    def __init__(self, device=None):
        import sounddevice as sd
        self.q = queue.Queue()
        self.overflows = 0
        self.stream = sd.InputStream(samplerate=SR, channels=1, dtype="float32",
                                     blocksize=BLOCK, device=device, callback=self._cb)

    def _cb(self, indata, frames, time_info, status):
        if status:
            self.overflows += 1
        self.q.put(indata[:, 0].copy())

    def __enter__(self):
        self.stream.start()
        return self

    def __exit__(self, *exc):
        self.stream.stop()
        self.stream.close()

    def flush(self):
        while self.read_nowait() is not None:
            pass

    def read_nowait(self):
        try:
            return self.q.get_nowait()
        except queue.Empty:
            return None

    def read(self, timeout=0.1):
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return None


class PushToTalk:
    def __init__(self, key_name="f9"):
        from pynput import keyboard
        self.key = self._parse(keyboard, key_name)
        self.held = threading.Event()
        self._listener = keyboard.Listener(on_press=self._press, on_release=self._release)
        self._listener.daemon = True
        self._listener.start()

    @staticmethod
    def _parse(keyboard, name):
        k = getattr(keyboard.Key, name.lower(), None)
        if k is not None:
            return k
        if len(name) == 1:
            return keyboard.KeyCode.from_char(name.lower())
        raise ValueError(f"unknown key {name!r} (try f9, f8, space, ctrl_r ...)")

    def _press(self, k):
        if k == self.key:
            self.held.set()

    def _release(self, k):
        if k == self.key:
            self.held.clear()


class Recorder:
    def __init__(self, mic, cfg, ptt=None):
        self.mic, self.cfg, self.ptt = mic, cfg, ptt
        self.thresh = cfg.thresh or 0.01
        self.preroll_blocks = max(1, int(cfg.preroll_s * SR / BLOCK))
        self.on_start = None          # called the moment you start talking (stops read-aloud)

    def calibrate(self, seconds=1.0):
        """Measure room noise and set the auto-mode loudness threshold above it."""
        self.mic.flush()
        end, chunks = time.monotonic() + seconds, []
        while time.monotonic() < end:
            c = self.mic.read(0.1)
            if c is not None:
                chunks.append(c)
        noise = rms(np.concatenate(chunks)) if chunks else 0.0
        if not self.cfg.thresh:
            self.thresh = max(0.005, 3.0 * noise)
        say("mic", f"room noise rms={noise:.4f} -> speech threshold {self.thresh:.4f}")
        return self.thresh

    def listen(self, timeout=None):
        """One utterance as float32 16 kHz, or None (timeout / too short)."""
        audio = self._listen_ptt(timeout) if self.ptt else self._listen_auto(timeout)
        if audio is None or len(audio) < self.cfg.min_s * SR:
            return None
        return audio

    def _started(self):
        if self.on_start:
            try:
                self.on_start()
            except Exception:
                pass

    def _listen_ptt(self, timeout):
        self.mic.flush()
        pre = deque(maxlen=self.preroll_blocks)
        t_end = None if timeout is None else time.monotonic() + timeout
        while not self.ptt.held.is_set():
            if t_end is not None and time.monotonic() > t_end:
                return None
            c = self.mic.read(0.05)
            if c is not None:
                pre.append(c)
        self._started()
        chunks = list(pre)
        t0 = time.monotonic()
        while self.ptt.held.is_set() and time.monotonic() - t0 < self.cfg.max_s:
            c = self.mic.read(0.05)
            if c is not None:
                chunks.append(c)
        tail = time.monotonic() + 0.15           # don't clip the last syllable
        while time.monotonic() < tail:
            c = self.mic.read(0.03)
            if c is not None:
                chunks.append(c)
        while (c := self.mic.read_nowait()) is not None:
            chunks.append(c)
        if self.ptt.held.is_set():
            say("warn", f"max length {self.cfg.max_s:.0f}s reached - release the key")
            while self.ptt.held.is_set():
                time.sleep(0.05)
        return np.concatenate(chunks) if chunks else None

    def _listen_auto(self, timeout):
        self.mic.flush()
        pre = deque(maxlen=self.preroll_blocks)
        chunks, started, quiet, total = [], False, 0.0, 0.0
        t_wait = time.monotonic()
        while True:
            c = self.mic.read(0.1)
            if not started and timeout is not None and time.monotonic() - t_wait > timeout:
                return None
            if c is None:
                continue
            loud = rms(c) > self.thresh
            if not started:
                pre.append(c)
                if not loud:
                    continue
                started = True
                self._started()
                chunks.extend(pre)
                continue
            chunks.append(c)
            quiet = 0.0 if loud else quiet + len(c) / SR
            total += len(c) / SR
            if quiet >= self.cfg.silence_s or total >= self.cfg.max_s:
                break
        return np.concatenate(chunks)


class SpeechGate:
    """Decides 'is there real speech in this clip?' and returns the cleaned clip."""

    def __init__(self, use_vad=True, thresh=0.01):
        self.thresh = thresh
        self.model = None
        if use_vad:
            try:
                import torch
                from silero_vad import get_speech_timestamps, load_silero_vad
                self._torch, self._ts = torch, get_speech_timestamps
                self.model = load_silero_vad()
                say("vad", "Silero VAD loaded")
            except Exception as e:
                say("vad", f"Silero unavailable ({type(e).__name__}); using energy fallback")

    def segment(self, audio):
        if self.model is not None:
            x = self._torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
            ts = self._ts(x, self.model, sampling_rate=SR, min_speech_duration_ms=150)
            return (ts[0]["start"], ts[-1]["end"]) if ts else None
        hop = int(0.02 * SR)
        n = len(audio) // hop
        if n == 0:
            return None
        frames = audio[: n * hop].reshape(n, hop)
        idx = np.flatnonzero(np.sqrt((frames ** 2).mean(axis=1)) > self.thresh)
        if len(idx) * 0.02 < 0.15:
            return None
        return int(idx[0] * hop), int((idx[-1] + 1) * hop)

    def prepare(self, audio, pad_s=0.25):
        seg = self.segment(audio)
        if seg is None:
            return None
        s = max(0, seg[0] - int(pad_s * SR))
        e = min(len(audio), seg[1] + int(pad_s * SR))
        clip = audio[s:e]
        peak = float(np.abs(clip).max())
        if peak > 1e-4:
            clip = clip * min(0.9 / peak, 20.0)
        return clip.astype(np.float32)