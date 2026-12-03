"""
Voice-controlled browser:
  mic -> VAD gate -> Whisper (your quantized Himalaya model) -> JEV-lite -> decide() -> Playwright

  python voice_agent.py https://duckduckgo.com      # push-to-talk: hold F9 and speak
  python voice_agent.py --mode auto                 # always listening
  python voice_agent.py --cdp                       # drive your own Chrome
  python voice_agent.py --list-mics

Every command ends with a [done]/[failed] line and then [ready] = waiting for new input.
See README.md.
"""
from __future__ import annotations

import threading
import time
from collections import Counter

from commands import decide, dictation_control, is_yes, looks_like_garbage
from config import load_config
from logs import log_event
from reader import pick_chunks, suggest_lang
from rules import apply_rules
from sites import load_book
from tts import TTSReader
from ui import beep, fix_console, say, setup_logging

SR = 16000


class Agent:
    def __init__(self, cfg, asr, jev, gate, rec, book, ctx, page, log, tts):
        self.cfg, self.asr, self.jev, self.gate, self.rec = cfg, asr, jev, gate, rec
        self.book, self.ctx, self.page, self.log = book, ctx, page, log
        self.dictating = False
        self.tts = tts
        self.stats = Counter()

    # ------------------------------------------------------------ loop
    def run(self):
        from browser_agent import BrowserGone
        while True:
            key = self.cfg.ptt_key.upper()
            hint = f"hold {key} and speak" if self.cfg.mode == "ptt" else "listening - just speak"
            if self.dictating:
                hint += "  [dictation ON]"
            say("ready", f"waiting for new input - {hint}  (Ctrl+C to quit)")
            audio = self.rec.listen()
            if audio is None:
                continue
            try:
                self.handle(audio)
            except BrowserGone:
                say("error", "the browser window was closed - exiting")
                return
            except Exception as e:
                self.log.exception("turn failed")
                self.stats["errors"] += 1
                say("error", f"{type(e).__name__}: {str(e)[:150]} (details in agent.log)")

    # ------------------------------------------------------------ turn
    def handle(self, audio):
        from browser_agent import dictate, dictate_start, ensure_page, execute, toast
        cfg = self.cfg
        t0 = time.perf_counter()
        t = {}

        prepared = self.gate.prepare(audio)
        if prepared is None:
            self.stats["ignored"] += 1
            say("ignored", "no speech detected (noise or key tap)")
            return
        wav = self._save_audio(prepared)

        say("asr", f"transcribing {len(prepared) / SR:.1f}s of speech ...")
        s = time.perf_counter()
        text = self.asr.transcribe(prepared)
        t["asr"] = (time.perf_counter() - s) * 1000
        if looks_like_garbage(text):
            self._finish(text=text, o=None, action="ignore", ok=False, tag="ignored",
                         msg=f"unusable transcript {text!r}", t=t, t0=t0, wav=wav)
            return

        s = time.perf_counter()
        o = self.jev.ask(text)
        why = None
        if cfg.use_rules:
            o, why = apply_rules(text, o, self.book)
        t["jev"] = (time.perf_counter() - s) * 1000
        action = decide(o, t_complete=0.0, t_intent=cfg.t_intent, t_risky=cfg.t_risky)
        say("heard", f"{text!r} -> {o['intent']} (p={o['intent_p']:.2f}, risky={o['destructive']:.2f}) => {action}"
                     + (f"  [rule: {why}]" if why else ""))
        common = dict(text=text, o=o, t=t, t0=t0, wav=wav)
        self.page = ensure_page(self.page)

        # ---- dictation mode: everything is typed, except a confident "stop writing"
        if self.dictating:
            ctl = dictation_control(text)          # exact control phrases are NEVER typed as text
            if ctl == "off" or (o["intent"] == "dictate_off" and o["intent_p"] >= cfg.t_intent):
                self.dictating = False
                self._finish(action="act", ok=True, msg="dictation OFF", **common)
            elif ctl == "enter":
                res = execute(self.page, "press_enter", text, book=self.book, allowed_sites=cfg.allowed_sites)
                self.page = res.page
                self._finish(action="act", ok=res.ok, msg=res.message, **common)
            elif ctl == "on":
                self._finish(action="ignore", ok=False, tag="ignored", msg="dictation is already on", **common)
            else:
                res = dictate(self.page, text)
                self._finish(action="dictate", ok=res.ok, msg=res.message, **common)
            return

        if action == "ignore":
            self._finish(action=action, ok=False, tag="ignored",
                         msg="not a confident command - ignored", **common)
            return
        if o["intent"] == "dictate_on":
            res = dictate_start(self.page)
            self.dictating = res.ok
            self._finish(action=action, ok=res.ok, msg=res.message, **common)
            return
        if o["intent"] == "dictate_off":
            self._finish(action=action, ok=False, msg="dictation was not on", **common)
            return

        if o["intent"] == "stop_reading":
            was = self.tts.stop() or (time.time() - self.tts.stopped_at < 15)   # the talk key may have stopped it already
            self._finish(action=action, ok=True, msg="stopped reading" if was else "nothing is being read", **common)
            return
        if o["intent"] == "read_aloud":
            self._read_aloud(common)
            return

        confirmed = False
        if action == "ask":
            if not self.confirm(f"'{text}' is risky or irreversible. Do it?"):
                self._finish(action=action, ok=False, tag="cancelled", msg="not confirmed", **common)
                return
            confirmed = True

        toast(self.page, f"{text} -> {o['intent']}")
        s = time.perf_counter()
        kw = dict(book=self.book, allowed_sites=cfg.allowed_sites)
        res = execute(self.page, o["intent"], text, confirmed=confirmed, **kw)
        if res.needs_confirm:
            self.page = res.page
            if not self.confirm(f"{res.message}. Do it?"):
                t["act"] = (time.perf_counter() - s) * 1000
                self._finish(action=action, ok=False, tag="cancelled", msg="not confirmed", **common)
                return
            res = execute(self.page, o["intent"], text, confirmed=True, **kw)
        t["act"] = (time.perf_counter() - s) * 1000
        self.page = res.page
        self._finish(action=action, ok=res.ok, msg=res.message, **common)

    # ------------------------------------------------------ read aloud
    def _read_aloud(self, common):
        from browser_agent import ask_language, get_page_text
        cfg = self.cfg
        err = self.tts.check()
        if err:
            self._finish(action="act", ok=False, msg=err, **common)
            return
        body, source = get_page_text(self.page)
        if not body.strip():
            self._finish(action="act", ok=False, msg="nothing to read here (select some text first)", **common)
            return
        suggested = suggest_lang(body)
        names = {"ne": "Nepali", "en": "English"}
        say("read", f"{len(body)} characters from {source}. Pick a language in the browser popup "
                    f"(suggested: {names[suggested]}; keys N / E / Esc)")
        s = time.perf_counter()
        lang = ask_language(self.page, suggested, cfg.tts_popup_timeout_s)
        common["t"]["popup"] = (time.perf_counter() - s) * 1000
        if lang is None:
            self._finish(action="act", ok=False, tag="cancelled", msg="no language chosen", **common)
            return
        err = self.tts.check(lang)
        if err:
            self._finish(action="act", ok=False, msg=err, **common)
            return
        chunks, shortened = pick_chunks(body, lang, cfg.tts_max_chars)
        if not chunks:
            self._finish(action="act", ok=False, msg=f"no {names[lang]} text found on this page", **common)
            return
        self.tts.speak(chunks, lang)
        key = cfg.ptt_key.upper()
        self._finish(action="act", ok=True, **common,
                     msg=f"reading {len(chunks)} {names[lang]} sentences" + (" (shortened)" if shortened else "")
                         + f" - press {key} or say 'पढ्न रोक' to stop")

    # --------------------------------------------------------- helpers
    def confirm(self, question):
        key = self.cfg.ptt_key.upper()
        say("confirm", question)
        how = f"hold {key} and say " if self.cfg.mode == "ptt" else "say "
        say("confirm", f"{how}'हो' (yes) or 'होइन' (no) within {self.cfg.confirm_timeout_s:.0f}s")
        audio = self.rec.listen(timeout=self.cfg.confirm_timeout_s)
        if audio is None:
            return False
        audio = self.gate.prepare(audio)
        if audio is None:
            return False
        ans = self.asr.transcribe(audio)
        ok = is_yes(ans)
        say("confirm", f"heard {ans!r} -> {'YES' if ok else 'NO'}")
        return ok

    def _save_audio(self, audio):
        if not self.cfg.save_audio:
            return None
        import datetime
        import os
        import soundfile as sf
        os.makedirs(self.cfg.audio_dir, exist_ok=True)
        name = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".wav"
        path = os.path.join(self.cfg.audio_dir, name)
        sf.write(path, audio, SR)
        return path

    def _finish(self, *, text, o, action, ok, msg, t, t0, wav=None, tag=None):
        from browser_agent import toast
        t["total"] = (time.perf_counter() - t0) * 1000
        tag = tag or ("done" if ok else "failed")
        say(tag, f"{msg} | " + " ".join(f"{k} {v:.0f}ms" for k, v in t.items()))
        self.stats[tag] += 1
        o = o or {}
        log_event(self.cfg.log_file, text=text, intent=o.get("intent"), intent_p=o.get("intent_p"),
                  complete=o.get("complete"), destructive=o.get("destructive"), action=action,
                  ok=ok, message=msg, asr_ms=round(t.get("asr", 0)), jev_ms=round(t.get("jev", 0)),
                  act_ms=round(t.get("act", 0)), total_ms=round(t["total"]), wav=wav, mode=self.cfg.mode)
        if tag in ("done", "failed"):
            beep("done" if ok else "fail", self.cfg.beep)
        try:
            if not self.page.is_closed():
                toast(self.page, ("OK: " if ok else "X: ") + msg)
        except Exception:
            pass


def main():
    cfg, args = load_config()
    fix_console()
    log = setup_logging()
    if args.list_mics:
        from audio import list_mics
        list_mics()
        return

    say("init", "loading models (first start is slow) ...")
    from asr import load_asr
    from audio import Mic, PushToTalk, Recorder, SpeechGate
    from browser_agent import index_page, open_browser
    from jev_lite import JEVLite
    from playwright.sync_api import sync_playwright

    asr = load_asr(cfg)
    say("init", f"ASR ready in {asr.load_s:.1f}s: {asr.name}")
    jev = JEVLite(cfg.ckpt)
    jev.warmup()
    say("init", "JEV-lite ready")
    book = load_book(cfg.aliases_file)
    gate = SpeechGate(cfg.use_vad, cfg.thresh or 0.01)

    ptt = None
    if cfg.mode == "ptt":
        try:
            ptt = PushToTalk(cfg.ptt_key)
        except ImportError:
            raise SystemExit("push-to-talk needs pynput:  pip install pynput   (or run with --mode auto)")

    try:
        mic_cm = Mic(cfg.mic)
    except Exception as e:
        raise SystemExit(f"cannot open the microphone ({e}).\nTry:  python voice_agent.py --list-mics")

    agent = None
    with mic_cm as mic, sync_playwright() as p:
        rec = Recorder(mic, cfg, ptt)
        if cfg.mode == "auto" or gate.model is None:
            gate.thresh = rec.calibrate()
        ctx, page = open_browser(p, cfg)
        index_page(page)
        tts = TTSReader(cfg)
        rec.on_start = tts.stop                    # pressing the talk key interrupts reading
        if cfg.tts_preload:
            def _preload():
                try:
                    tts.load()
                except Exception as e:
                    say("error", f"TTS preload failed: {type(e).__name__}: {str(e)[:120]}")
            threading.Thread(target=_preload, daemon=True).start()
        agent = Agent(cfg, asr, jev, gate, rec, book, ctx, page, log, tts)
        say("init", f"mode={cfg.mode}  allowed_sites={cfg.allowed_sites or 'any'}  log={cfg.log_file}")
        try:
            agent.run()
        except KeyboardInterrupt:
            pass
        finally:
            tts.stop()
            say("bye", f"session summary: {dict(agent.stats)}")
            if not cfg.cdp:
                try:
                    ctx.close()
                except Exception:
                    pass


if __name__ == "__main__":
    main()