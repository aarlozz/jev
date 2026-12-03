"""Pure text helpers for "read this out for me" (no torch, no audio, no browser).

The TTS model has no language switch: it reads whatever script it is given.
So the Nepali / English choice in the popup decides WHICH sentences of the
page get read (Devanagari sentences or Latin-script sentences).
"""
from __future__ import annotations

import re

_DEVA = re.compile(r"[\u0900-\u097F]")
_LATIN = re.compile(r"[A-Za-z]")
_URL = re.compile(r"https?://\S+|www\.\S+")
_CITE = re.compile(r"\[\d+\]")
# Anything else (emoji, arrows, bullets ...) is replaced by a space so the tokenizer never sees it.
_UNKNOWN = re.compile(r"[^\u0900-\u097FA-Za-z0-9\s.,!?;:'\"()\-\u2013\u2014%/&+=*_@#$]")


def sanitize(text):
    """Drop URLs, [1]-style citations and characters the TTS tokenizer would not know."""
    t = _URL.sub(" ", text)
    t = _CITE.sub(" ", t)
    t = _UNKNOWN.sub(" ", t)
    return re.sub(r"[ \t]+", " ", t).strip()


def lang_of(sentence):
    """'ne' (mostly Devanagari), 'en' (mostly Latin) or None (no letters at all)."""
    d, l = len(_DEVA.findall(sentence)), len(_LATIN.findall(sentence))
    if d + l == 0:
        return None
    return "ne" if d >= l else "en"


def suggest_lang(text):
    """Which popup button to highlight: the script that dominates the page text."""
    return lang_of(sanitize(text)) or "en"


def split_sentences(text, max_len=220):
    """Sentences (। . ! ? and line breaks), long ones cut at a comma or space."""
    out = []
    for block in re.split(r"\n+", text):
        for part in re.split(r"(?<=[।.!?])\s+", block):
            part = part.strip()
            while len(part) > max_len:
                cut = max(part.rfind(",", 0, max_len), part.rfind(" ", 0, max_len))
                if cut < 40:
                    cut = max_len
                out.append(part[:cut].strip(" ,"))
                part = part[cut:].strip(" ,")
            if part:
                out.append(part)
    return out


def pick_chunks(text, lang, max_chars=3000, min_letters=2):
    """Sentences of the chosen language, up to max_chars. Returns (chunks, was_shortened)."""
    chunks, total, truncated = [], 0, False
    for s in split_sentences(sanitize(text)):
        if len(re.findall(r"[A-Za-z\u0900-\u097F]", s)) < min_letters:
            continue                      # page numbers, bullets, lone digits
        if lang_of(s) != lang:
            continue
        if total + len(s) > max_chars:
            truncated = True
            break
        chunks.append(s)
        total += len(s)
    return chunks, truncated