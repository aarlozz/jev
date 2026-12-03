"""
Read text aloud with Himalaya TTS (pocket-tts) in the voice of a short audio sample.

It follows the model card: eos_threshold=0.0, normalize(keep_latin=True), assert_clean(model=tokenizer).

  pip install "pocket-tts==3.3.0" huggingface_hub
  set HF_TOKEN=hf_xxx          (only if the TTS repo is private; or run `hf auth login` once)

Try it without the agent:
  python tts.py "नमस्ते, तपाईंलाई कस्तो छ?" --lang ne
  python tts.py "Hello, how are you today?" --lang en --tts-voice voices/my_voice.wav
"""
from __future__ import annotations

import logging
import os
import queue
import sys
import threading
import time

import numpy as np

from ui import say

log = logging.getLogger("jev")


class TTSReader:
    def __init__(self, cfg):
        self.cfg = cfg
        self.model = None
        self.sr = 24000
        self.stopped_at = 0.0
        self._states = {}
        self._stop = threading.Event()
        self._thread = None
        self._load_lock = threading.Lock()

    # ------------------------------------------------------------ status
    @property
    def busy(self):
        return self._thread is not None and self._thread.is_alive()

    def voice_for(self, lang):
        if lang == "en" and self.cfg.tts_voice_en:
            return self.cfg.tts_voice_en
        return self.cfg.tts_voice

    def check(self, lang=None):
        """Error message if reading cannot work yet, else None. Cheap: loads nothing."""
        import importlib.util
        if importlib.util.find_spec("pocket_tts") is None:
            return 'pocket-tts is not installed:  pip install "pocket-tts==3.3.0"'
        path = self.voice_for(lang or "ne")
        if not path or not os.path.isfile(path):
            return f"voice file not found: {path!r} - record one with  python record_voice.py"
        return None

    # ------------------------------------------------------------- model
    def load(self):
        with self._load_lock:
            if self.model is not None:
                return
            import torch
            from huggingface_hub import hf_hub_download, login

            token = os.environ.get("HF_TOKEN")
            if token:
                login(token=token)
            repo = self.cfg.tts_repo
            frontend = hf_hub_download(repo, "ne_frontend.py")
            self.tokenizer_path = hf_hub_download(repo, "tokenizer/ne_en_9682.model")
            if os.path.dirname(frontend) not in sys.path:
                sys.path.insert(0, os.path.dirname(frontend))
            import ne_frontend
            from pocket_tts.models.tts_model import TTSModel

            device = self.cfg.tts_device or ("cuda" if torch.cuda.is_available() else "cpu")
            if device == "cpu":
                torch.set_num_threads(4)          # unpinned threads are very slow on CPU (model card)
            t0 = time.perf_counter()
            model = TTSModel.load_model(config=f"hf://{repo}/config.yaml",
                                        eos_threshold=0.0)   # REQUIRED: default -4.0 cuts English short
            model.to(device)
            self._normalize, self._assert_clean = ne_frontend.normalize, ne_frontend.assert_clean
            self._torch = torch
            self.sr = model.config.mimi.sample_rate
            self.model = model
            say("tts", f"voice model loaded in {time.perf_counter() - t0:.1f}s on {device}")

    def _state(self, lang):
        path = self.voice_for(lang)
        if path not in self._states:
            say("tts", f"learning the voice from {path} ...")
            self._states[path] = self.model.get_state_for_audio_prompt(path)   # slow once per voice
        return self._states[path]

    def _generate(self, text, lang):
        t = self._normalize(text, keep_latin=True)         # keep_latin=True REQUIRED
        if not t.strip():
            return None
        self._assert_clean(t, model=self.tokenizer_path)   # raises if a piece would become <unk>
        self._torch.manual_seed(0)
        audio = self.model.generate_audio(self._state(lang), t, copy_state=True)
        return audio.detach().cpu().numpy().squeeze().astype("float32")

    # ----------------------------------------------------------- playing
    def speak(self, chunks, lang):
        """Start reading in the background and return immediately."""
        self.stop()
        if self._thread is not None:
            self._thread.join(timeout=5)
        ev = threading.Event()
        self._stop = ev
        self._thread = threading.Thread(target=self._run, args=(list(chunks), lang, ev), daemon=True)
        self._thread.start()

    def stop(self):
        """Stop reading now (safe to call any time). True if something was playing."""
        was = self.busy
        self._stop.set()
        if was:
            self.stopped_at = time.time()
        return was

    def join(self):
        if self._thread is not None:
            self._thread.join()

    def _run(self, chunks, lang, ev):
        try:
            if self.model is None:
                say("tts", "loading the voice model (first time only) ...")
                self.load()
            q = queue.Queue(maxsize=3)
            player = threading.Thread(target=self._play, args=(q, ev), daemon=True)
            player.start()
            done = skipped = 0
            for c in chunks:                                # generate the next sentence while one plays
                if ev.is_set():
                    break
                try:
                    x = self._generate(c, lang)
                except Exception as e:
                    skipped += 1
                    log.debug("tts skipped %r: %s: %s", c[:60], type(e).__name__, e)
                    continue
                if x is None:
                    continue
                while not ev.is_set():
                    try:
                        q.put(x, timeout=0.1)
                        break
                    except queue.Full:
                        pass
                done += 1
            while not ev.is_set():
                try:
                    q.put(None, timeout=0.1)
                    break
                except queue.Full:
                    pass
            player.join()
            if ev.is_set():
                say("read", "stopped")
            else:
                say("read", f"finished ({done} sentences" + (f", {skipped} skipped" if skipped else "") + ")")
        except Exception as e:
            log.exception("read-aloud failed")
            say("error", f"read-aloud failed: {type(e).__name__}: {str(e)[:160]} (details in agent.log)")

    def _play(self, q, ev):
        import sounddevice as sd
        blk = int(self.sr * 0.1)
        out = sd.OutputStream(samplerate=self.sr, channels=1, dtype="float32", device=self.cfg.speaker)
        out.start()
        try:
            while not ev.is_set():
                try:
                    x = q.get(timeout=0.1)
                except queue.Empty:
                    continue
                if x is None:
                    break
                x = np.clip(x, -1.0, 1.0)
                for i in range(0, len(x), blk):
                    if ev.is_set():
                        break
                    out.write(np.ascontiguousarray(x[i:i + blk].reshape(-1, 1)))
        finally:
            if ev.is_set():
                out.abort()
            else:
                out.stop()
            out.close()


def main():
    import argparse

    from config import load_config
    from reader import pick_chunks, suggest_lang
    from ui import fix_console

    fix_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    ap.add_argument("--lang", choices=["ne", "en"])
    args, rest = ap.parse_known_args()
    cfg, _ = load_config(rest)
    lang = args.lang or suggest_lang(args.text)
    tts = TTSReader(cfg)
    err = tts.check(lang)
    if err:
        raise SystemExit(err)
    chunks, _ = pick_chunks(args.text, lang, cfg.tts_max_chars)
    if not chunks:
        raise SystemExit(f"no {lang} text in that input")
    tts.speak(chunks, lang)
    try:
        tts.join()
    except KeyboardInterrupt:
        tts.stop()


if __name__ == "__main__":
    main()