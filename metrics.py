"""Small, dependency-free metric helpers used by eval.py."""
from __future__ import annotations

import re
from collections import Counter


def normalize(text):
    """Lowercase, drop punctuation (incl. the Devanagari danda), collapse spaces."""
    t = re.sub(r"[.,।?!:;\"'()\-]", " ", text.lower())
    return " ".join(t.split())


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def error_rate(refs, hyps, unit="word"):
    """Corpus-level WER (unit='word') or CER (unit='char')."""
    errs = total = 0
    for r, h in zip(refs, hyps):
        r, h = normalize(r), normalize(h)
        rs, hs = (r.split(), h.split()) if unit == "word" else (list(r), list(h))
        errs += edit_distance(rs, hs)
        total += len(rs)
    return errs / max(total, 1)


def wer(refs, hyps):
    return error_rate(refs, hyps, "word")


def cer(refs, hyps):
    return error_rate(refs, hyps, "char")


def percentile(xs, q):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = min(len(xs) - 1, max(0, int(round(q / 100 * (len(xs) - 1)))))
    return xs[k]


def prf(y_true, y_pred, labels):
    """Per-label precision / recall / F1 / support."""
    out = {}
    for lab in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lab and p == lab)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lab and p == lab)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lab and p != lab)
        pr = tp / (tp + fp) if tp + fp else float("nan")
        rc = tp / (tp + fn) if tp + fn else float("nan")
        f1 = 2 * pr * rc / (pr + rc) if pr == pr and rc == rc and pr + rc else float("nan")
        out[lab] = (pr, rc, f1, tp + fn)
    return out


def confusion(y_true, y_pred):
    return Counter(zip(y_true, y_pred))
