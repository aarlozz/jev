"""
Evaluation toolkit.

  python eval.py jev [--csv eval.csv] [--sweep]     intent accuracy, false triggers, threshold sweep
  python eval.py asr [--csv asr_eval.csv]           WER / CER / latency / RTF of the loaded ASR model
  python eval.py latency                            JEV-lite speed
  python eval.py report                             summary of real usage from logs.jsonl

ASR flags (--asr-path, --asr-backend, --compute-type, --device ...) work here too, so you can compare
the original model with your quantized one on the same audio.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import os
import time
from collections import Counter

from commands import INTENTS, decide
from config import load_config
from logs import read_logs
from rules import apply_rules
from sites import load_book
from metrics import cer, confusion, percentile, prf, wer

NAN = float("nan")


def pct(x):
    return "  n/a" if x != x else f"{100 * x:5.1f}%"


# ----------------------------------------------------------------- data
def load_text_rows(csv_path, logs_path, use_logs=True):
    rows = []
    if os.path.exists(csv_path):
        with open(csv_path, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                text, intent = (r.get("text") or "").strip(), (r.get("intent") or "").strip()
                if not text:
                    continue
                if intent not in INTENTS:
                    print(f"[warn] unknown intent {intent!r} for {text!r} - skipped")
                    continue
                rows.append((text, intent))
    if use_logs:
        for r in read_logs(logs_path):
            if r.get("label") in INTENTS and r.get("split") == "eval":
                rows.append((r["text"], r["label"]))
    return rows


# -------------------------------------------------------------- scoring
def predict(o, t_intent=0.8, t_risky=0.5):
    """What the live agent would do: an action counts as 'executed' for act or ask."""
    d = decide(o, t_complete=0.0, t_intent=t_intent, t_risky=t_risky)
    return o["intent"] if d in ("act", "ask") else "none"


def score(rows, outs, t_intent=0.8, t_risky=0.5):
    y = [r[1] for r in rows]
    p = [predict(o, t_intent, t_risky) for o in outs]
    cmd = [i for i, a in enumerate(y) if a != "none"]
    non = [i for i, a in enumerate(y) if a == "none"]
    n = len(y)
    m = {
        "n": n,
        "accuracy": sum(a == b for a, b in zip(y, p)) / n if n else NAN,
        "cmd_n": len(cmd),
        "cmd_recall": sum(p[i] == y[i] for i in cmd) / len(cmd) if cmd else NAN,
        "miss_rate": sum(p[i] == "none" for i in cmd) / len(cmd) if cmd else NAN,
        "wrong_action_rate": sum(p[i] not in ("none", y[i]) for i in cmd) / len(cmd) if cmd else NAN,
        "non_n": len(non),
        "false_trigger_rate": sum(p[i] != "none" for i in non) / len(non) if non else NAN,
    }
    return m, y, p


# ------------------------------------------------------------- commands
def cmd_jev(args, cfg):
    from jev_lite import JEVLite
    rows = load_text_rows(args.csv, cfg.log_file, not args.no_logs)
    if not rows:
        raise SystemExit(f"no eval rows. Create {args.csv} (text,intent) or label logs with label_logs.py")
    jev = JEVLite(cfg.ckpt)
    outs = jev.ask_batch([r[0] for r in rows])
    if cfg.use_rules:
        book = load_book(cfg.aliases_file)
        outs = [apply_rules(r[0], o, book)[0] for r, o in zip(rows, outs)]
        print('(rules ON, as in the live agent; add --no-rules to score the raw model)')
    m, y, p = score(rows, outs, cfg.t_intent, cfg.t_risky)

    print(f"\n== JEV end-to-end  (t_intent={cfg.t_intent}, t_risky={cfg.t_risky}, {m['n']} rows) ==")
    print(f"accuracy                      {pct(m['accuracy'])}")
    print(f"command recall                {pct(m['cmd_recall'])}   ({m['cmd_n']} spoken commands run correctly)")
    print(f"  missed (ignored)            {pct(m['miss_rate'])}")
    print(f"  WRONG action executed       {pct(m['wrong_action_rate'])}   <- the dangerous one")
    print(f"false-trigger rate            {pct(m['false_trigger_rate'])}   ({m['non_n']} non-commands acted on)")
    if m["non_n"] < 30:
        print("  (fewer than 30 'none' rows: add chatter/TV/small-talk lines or this number means little)")

    labels = [l for l in INTENTS if l in set(y) | set(p)]
    print(f"\n{'intent':<14}{'prec':>7}{'recall':>8}{'f1':>7}{'n':>5}")
    for lab, (pr, rc, f1, sup) in prf(y, p, labels).items():
        print(f"{lab:<14}{pct(pr):>7}{pct(rc):>8}{pct(f1):>7}{sup:>5}")

    print("\nmistakes (expected -> got):")
    bad = [(rows[i][0], y[i], p[i], outs[i]["intent"], outs[i]["intent_p"]) for i in range(len(y)) if y[i] != p[i]]
    for text, exp, got, raw, rp in bad[:40]:
        print(f"  {text!r}: {exp} -> {got}   (model said {raw} p={rp})")
    if not bad:
        print("  none")
    conf = confusion(y, p)
    off = {k: v for k, v in conf.items() if k[0] != k[1]}
    if off:
        print("\nmost common confusions:")
        for (a, b), c in Counter(off).most_common(8):
            print(f"  {a} -> {b}: {c}")

    if args.sweep:
        print("\n== threshold sweep (pick the lowest false-trigger rate you can live with) ==")
        print(f"{'t_intent':>9}{'recall':>9}{'miss':>8}{'wrong':>8}{'false-trig':>12}")
        for t in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98):
            s, _, _ = score(rows, outs, t, cfg.t_risky)
            print(f"{t:>9.2f}{pct(s['cmd_recall']):>9}{pct(s['miss_rate']):>8}"
                  f"{pct(s['wrong_action_rate']):>8}{pct(s['false_trigger_rate']):>12}")


def cmd_latency(args, cfg):
    from jev_lite import JEVLite
    jev = JEVLite(cfg.ckpt)
    jev.warmup()
    texts = [r[0] for r in load_text_rows(args.csv, cfg.log_file)] or ["तल जाउ", "नेपाल समाचार खोज", "३ नम्बर खोल"]
    ms = []
    for i in range(200):
        t0 = time.perf_counter()
        jev.ask(texts[i % len(texts)])
        ms.append((time.perf_counter() - t0) * 1000)
    print(f"JEV-lite single-text latency over 200 calls: p50 {percentile(ms, 50):.1f} ms | "
          f"p95 {percentile(ms, 95):.1f} ms | max {max(ms):.1f} ms")


def _read_wav(path):
    import numpy as np
    import soundfile as sf
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != 16000:
        x = np.interp(np.linspace(0, len(x) - 1, int(len(x) * 16000 / sr)), np.arange(len(x)), x).astype("float32")
    return x


def cmd_asr(args, cfg):
    from asr import load_asr
    items = []
    if os.path.exists(args.csv):
        base = os.path.dirname(os.path.abspath(args.csv))
        with open(args.csv, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                wav = r["wav"] if os.path.isabs(r["wav"]) else os.path.join(base, r["wav"])
                items.append((wav, r["text"], (r.get("intent") or None)))
    for r in read_logs(cfg.log_file):
        if r.get("label") in INTENTS and r.get("split") == "eval" and r.get("wav") and r.get("ref_text"):
            items.append((r["wav"], r["ref_text"], r["label"]))
    items = [i for i in items if os.path.exists(i[0])]
    if args.limit:
        items = items[: args.limit]
    if not items:
        raise SystemExit(f"no audio rows. Make {args.csv} (wav,text[,intent]) or run voice_agent with "
                         "--save-audio, then label_logs.py")

    asr = load_asr(cfg)
    print(f"model: {asr.name}")
    jev = None
    try:
        from jev_lite import JEVLite
        jev = JEVLite(cfg.ckpt)
    except SystemExit:
        pass
    refs, hyps, lat, rtf, e2e = [], [], [], [], []
    book = load_book(cfg.aliases_file)
    for wav, ref, intent in items:
        x = _read_wav(wav)
        t0 = time.perf_counter()
        hyp = asr.transcribe(x)
        dt = time.perf_counter() - t0
        refs.append(ref)
        hyps.append(hyp)
        lat.append(dt * 1000)
        rtf.append(dt / max(len(x) / 16000, 1e-6))
        if jev and intent:
            o = jev.ask(hyp)
            if cfg.use_rules:
                o = apply_rules(hyp, o, book)[0]
            e2e.append(predict(o, cfg.t_intent, cfg.t_risky) == intent)
    print(f"\n== ASR on {len(items)} clips ==")
    print(f"WER {pct(wer(refs, hyps))} | CER {pct(cer(refs, hyps))}")
    print(f"latency p50 {percentile(lat, 50):.0f} ms | p95 {percentile(lat, 95):.0f} ms | "
          f"real-time factor p50 {percentile(rtf, 50):.2f} (below 1.0 = faster than speech)")
    if e2e:
        print(f"speech -> correct action (ASR + JEV together): {pct(sum(e2e) / len(e2e))}  ({len(e2e)} clips)")
    worst = sorted(range(len(refs)), key=lambda i: -abs(len(refs[i]) - len(hyps[i])))[:5]
    print("\nlargest length mismatches (ref | hyp):")
    for i in worst:
        print(f"  {refs[i]!r} | {hyps[i]!r}")


def cmd_report(args, cfg):
    rows = read_logs(cfg.log_file)
    if not rows:
        raise SystemExit(f"{cfg.log_file} is empty - use the agent first")
    print(f"== usage report: {len(rows)} logged utterances ==")
    print("actions:", dict(Counter(r.get("action") for r in rows)))
    ex = [r for r in rows if r.get("action") in ("act", "ask", "dictate")]
    if ex:
        print(f"executed {len(ex)}; succeeded {pct(sum(bool(r.get('ok')) for r in ex) / len(ex))}")
        fails = Counter(r.get("message") for r in ex if not r.get("ok"))
        for msg, c in fails.most_common(5):
            print(f"  failure x{c}: {msg}")
    for key in ("asr_ms", "jev_ms", "act_ms", "total_ms"):
        v = [r[key] for r in rows if isinstance(r.get(key), (int, float)) and r[key] > 0]
        if v:
            print(f"{key:<9} p50 {percentile(v, 50):6.0f} | p95 {percentile(v, 95):6.0f}")
    lab = [r for r in rows if r.get("label") in INTENTS]
    if lab:
        fire = [r for r in lab if r.get("action") in ("act", "ask")]
        false = [r for r in fire if r["label"] == "none"]
        wrong = [r for r in fire if r["label"] not in ("none", r.get("intent"))]
        print(f"\nlabelled {len(lab)}: executed {len(fire)} | false triggers {len(false)} | wrong action {len(wrong)}")
        try:
            ts = [datetime.datetime.fromisoformat(r["t"]) for r in rows]
            hours = max((max(ts) - min(ts)).total_seconds() / 3600, 1e-6)
            print(f"false triggers per hour of logged use (rough): {len(false) / hours:.1f}")
        except (KeyError, ValueError):
            pass
    else:
        print("\nno labelled lines yet - run label_logs.py for accuracy / false-trigger numbers")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["jev", "asr", "latency", "report"])
    ap.add_argument("--csv")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--no-logs", action="store_true")
    ap.add_argument("--limit", type=int)
    args, rest = ap.parse_known_args()
    cfg, _ = load_config(rest)
    args.csv = args.csv or ("asr_eval.csv" if args.cmd == "asr" else "eval.csv")
    {"jev": cmd_jev, "asr": cmd_asr, "latency": cmd_latency, "report": cmd_report}[args.cmd](args, cfg)


if __name__ == "__main__":
    main()