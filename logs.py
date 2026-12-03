"""logs.jsonl helpers: append events, read them back, rewrite atomically."""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import tempfile


def split_of(text, eval_frac=0.2):
    """Deterministic train/eval assignment by text hash, so a sentence never
    lands in both sets (that would inflate your accuracy numbers)."""
    h = int(hashlib.md5(text.strip().lower().encode("utf-8")).hexdigest(), 16) % 1000
    return "eval" if h < eval_frac * 1000 else "train"


def log_event(path, **fields):
    row = {"t": datetime.datetime.now().isoformat(timespec="seconds")}
    row.update(fields)
    row.setdefault("label", None)       # filled by label_logs.py
    row.setdefault("ref_text", None)
    row.setdefault("risky", None)
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    except OSError:
        pass                              # logging must never crash the agent


def read_logs(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue                  # a half-written line must not break training
    return rows


def write_logs(path, rows):
    d = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    os.replace(tmp, path)
