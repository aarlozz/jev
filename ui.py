"""Terminal status lines + rotating debug log."""
from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler


def fix_console():
    """Devanagari must not crash print() on Windows consoles."""
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def say(tag, msg):
    print(f"{'[' + tag + ']':<11}{msg}", flush=True)


def setup_logging(path="agent.log"):
    log = logging.getLogger("jev")
    log.setLevel(logging.DEBUG)
    if not log.handlers:
        h = RotatingFileHandler(path, maxBytes=1_000_000, backupCount=2, encoding="utf-8")
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        log.addHandler(h)
    return log


def beep(kind="done", enabled=True):
    if not enabled:
        return
    try:
        import winsound
        winsound.Beep({"done": 900, "fail": 400}.get(kind, 700), 60)
    except Exception:
        pass
