"""High-precision rules that sit between JEV-lite and decide().

They only fire on unmistakable patterns (an explicit search word, an 'open' word plus a
site name or the word साइट, the exact dictation phrases), so the model does not have to
have seen every query or site name in training. Disable with --no-rules to see the raw model.
"""
from __future__ import annotations

from commands import (OPEN_TRIGGERS, SITE_MARKERS, _words, dictation_control, has_search_trigger,
                      read_control)
from sites import split_site_query

_DICT_INTENT = {"on": "dictate_on", "off": "dictate_off", "enter": "press_enter"}
_READ_INTENT = {"read": "read_aloud", "stop": "stop_reading"}   # rule-only: no retraining needed


def apply_rules(text, o, book=None):
    """Returns (output_dict, reason or None). The input dict is never modified."""
    words = _words(text)
    intent = reason = None

    rc = read_control(text)
    ctl = dictation_control(text)
    if rc:
        intent, reason = _READ_INTENT[rc], "read-aloud phrase"
    elif ctl:
        intent, reason = _DICT_INTENT[ctl], "dictation phrase"
    elif has_search_trigger(text):
        site, query = split_site_query(text, book)
        if query or site:
            intent, reason = "search", "search word" + (f" + site {site.name}" if site else "")
    elif any(w in OPEN_TRIGGERS for w in words) and not any(ch.isdigit() for ch in text):
        site = book.find(text.split()) if book else None
        if any(w in SITE_MARKERS for w in words):
            intent, reason = "open_site", "site word"
        elif site and len(words) <= 4:
            intent, reason = "open_site", f"known site {site[0].name}"

    if intent is None or intent == o["intent"]:
        return o, None
    out = dict(o, intent=intent, intent_p=max(o["intent_p"], 0.95), complete=1.0, destructive=0.0)
    return out, reason