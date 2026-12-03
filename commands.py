"""Pure logic shared by the agent, the evaluator and the tests.

Nothing here imports torch, sounddevice or playwright, so it is fast to import
and fully unit-tested (see test_logic.py).
"""
from __future__ import annotations

import re
from urllib.parse import urlparse

from rapidfuzz import fuzz

INTENTS = [
    "click", "click_number", "search", "open_site",
    "scroll_down", "scroll_up", "scroll_top", "scroll_bottom",
    "go_back", "go_forward", "refresh",
    "new_tab", "close_tab", "play_pause", "press_enter",
    "dictate_on", "dictate_off",
    "none",
]

# Intents that always need a spoken "yes" first, whatever the model says.
CONFIRM_INTENTS = {"close_tab"}


# ---------------------------------------------------------------- policy
def decide(o, t_complete=0.7, t_intent=0.8, t_risky=0.5):
    """The ONLY place that chooses what happens. Plain code, fully auditable.

    Returns one of: wait | ignore | ask | act
    """
    if o["complete"] < t_complete:
        return "wait"
    if o["intent"] == "none" or o["intent_p"] < t_intent:
        return "ignore"
    if o["intent"] in CONFIRM_INTENTS:
        return "ask"
    if o["intent"] == "click" and o["destructive"] > t_risky:
        return "ask"
    return "act"


# --------------------------------------------------------------- numbers
_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_SPLIT = re.compile(r"[\s,।.?!:;]+")
NUMBER_WORDS = {
    "एक": 1, "दुई": 2, "तीन": 3, "चार": 4, "पाँच": 5, "पाच": 5, "छ": 6, "सात": 7,
    "आठ": 8, "नौ": 9, "दश": 10, "दस": 10, "एघार": 11, "बाह्र": 12, "तेह्र": 13,
    "चौध": 14, "पन्ध्र": 15, "सोह्र": 16, "सत्र": 17, "अठार": 18, "उन्नाइस": 19, "बीस": 20,
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10,
}


def extract_number(text):
    """Whisper may write ३, 3 or तीन. Handle all three. Returns int or None."""
    s = text.translate(_DIGITS)
    m = re.search(r"\d+", s)
    if m:
        return int(m.group())
    for w in _SPLIT.split(s.lower()):
        if w in NUMBER_WORDS:
            return NUMBER_WORDS[w]
    return None


# ------------------------------------------------------- query / target
SEARCH_WORDS = {"खोज", "खोज्नुस्", "सर्च", "सर्च्", "सर्ड्स", "सार्च", "गर", "गर्नुस्", "search"}
CLICK_WORDS = {
    "क्लिक", "क्लीक", "क्लिक्", "click", "गर", "गर्नुस्", "थिच", "थिच्", "थिच्नुस्",
    "खोल", "खोल्नुस्", "मा", "बटन", "बटनमा", "लिङ्क", "लिंक", "link", "button", "जाउ", "लाई",
}
_PUNCT = ".,।?!"


def _strip_words(text, drop):
    return " ".join(w for w in text.split() if w.strip(_PUNCT).lower() not in drop)


def extract_query(text):
    """Plain code, not a model: drop the command words, keep the query."""
    return _strip_words(text, SEARCH_WORDS)


def extract_target(text):
    """'लगइन मा क्लिक गर' -> 'लगइन'"""
    return _strip_words(text, CLICK_WORDS)


# ------------------------------------------- Nepali <-> English matching
_DEVA = re.compile(r"[\u0900-\u097F]")
_VOWEL_NORM = str.maketrans({"ी": "ि", "ू": "ु", "ई": "इ", "ऊ": "उ", "ँ": "", "ं": "", "़": "", "ॉ": "ा"})
_DEVA_MAP = {
    "क": "k", "ख": "k", "ग": "g", "घ": "g", "ङ": "n", "च": "C", "छ": "C", "ज": "j", "झ": "j",
    "ञ": "n", "ट": "t", "ठ": "t", "ड": "d", "ढ": "d", "ण": "n", "त": "t", "थ": "t", "द": "d",
    "ध": "d", "न": "n", "प": "p", "फ": "f", "ब": "b", "भ": "b", "म": "m", "य": "y", "र": "r",
    "ल": "l", "व": "v", "श": "s", "ष": "s", "स": "s", "ह": "h",
}
_LATIN_DIGRAPHS = [("ch", "C"), ("ph", "f"), ("sh", "s"), ("th", "t"), ("kh", "k"), ("gh", "g"),
                   ("dh", "d"), ("bh", "b"), ("jh", "j"), ("ck", "k"), ("x", "ks"), ("q", "k"),
                   ("z", "s"), ("w", "v")]


def has_deva(s):
    return bool(_DEVA.search(s))


def norm_deva(s):
    """Collapse long/short vowel spelling variants so यूट्यूब == युट्युब."""
    return s.translate(_VOWEL_NORM)


def _latin_key(run):
    s = re.sub(r"[^a-z]", "", run)
    for a, b in _LATIN_DIGRAPHS:
        s = s.replace(a, b)
    s = re.sub(r"c(?=[eiy])", "s", s).replace("c", "k")
    return re.sub(r"[aeiou]", "", s)


def phonetic_key(text):
    """Consonant skeleton that is the same for 'लगइन' and 'login', 'फेसबुक' and 'facebook'.
    Lets Nepali speech match English page text with no training."""
    parts = []
    for run in re.findall(r"[\u0900-\u097F]+|[^\u0900-\u097F]+", text.lower()):
        if _DEVA.match(run):
            parts.append("".join(_DEVA_MAP.get(c, "") for c in run))
        else:
            parts.append(_latin_key(run))
    return re.sub(r"(.)\1+", r"\1", "".join(parts))


def phonetic_score(a, b):
    ka, kb = phonetic_key(a), phonetic_key(b)
    n = min(len(ka), len(kb))
    if n < 2:
        return 0.0
    if n < 3:
        return fuzz.ratio(ka, kb)
    return max(fuzz.ratio(ka, kb), 0.9 * fuzz.partial_ratio(ka, kb))


def _score(label, target):
    l, t = label.lower().strip(), target.lower().strip()
    if len(l) < 2 or not t:
        return 0.0
    if len(l) < 4:                       # tiny labels must match almost exactly
        s = fuzz.ratio(l, t)
    else:
        s = 0.7 * fuzz.partial_ratio(l, t) + 0.3 * fuzz.ratio(l, t)
    if has_deva(l) != has_deva(t):       # Nepali speech vs English label (or the reverse)
        s = max(s, 0.92 * phonetic_score(l, t))
    return s


def pick_target(target, labels, min_score=80, min_margin=5):
    """Index of the best label, or None if nothing matches OR two candidates tie."""
    scored = sorted(((_score(l, target), i) for i, l in enumerate(labels)), reverse=True)
    if not scored or scored[0][0] < min_score:
        return None
    if len(scored) > 1 and scored[0][0] - scored[1][0] < min_margin:
        return None
    return scored[0][1]


# ---------------------------------------------------------------- safety
RISKY_WORDS = [
    "delete", "remove", "pay", "buy", "order", "checkout", "purchase", "logout", "log out",
    "sign out", "unsubscribe", "send", "transfer", "withdraw", "deactivate",
    "मेटा", "डिलिट", "भुक्तानी", "किन", "अर्डर", "रद्द", "लगआउट", "पठाउ",
]


def is_risky_label(label):
    l = label.lower()
    for w in RISKY_WORDS:
        if w.isascii():
            if re.search(r"\b" + re.escape(w), l):
                return True
        elif w in l:
            return True
    return False


def site_allowed(url, allowed):
    """Empty allowlist = no restriction."""
    if not allowed:
        return True
    host = (urlparse(url).hostname or "").removeprefix("www.")
    return any(host == d or host.endswith("." + d) for d in allowed)


# ----------------------------------------------------- transcript hygiene
def looks_like_garbage(text):
    """Cheap filter for Whisper hallucinations on noise (empty, looping output)."""
    t = text.strip()
    if len(t) < 2:
        return True
    words = t.split()
    if len(words) >= 4 and len(set(words)) == 1:
        return True
    if re.search(r"(.{2,6})\1{3,}", t.replace(" ", "")):
        return True
    return False


YES_WORDS = {"हो", "हुन्छ", "ठिक", "ठीक", "हजुर", "गर", "yes", "ok", "okay", "confirm", "sure"}
NO_WORDS = {"होइन", "नगर", "नगर्नु", "रद्द", "रद", "नाइँ", "पर्दैन", "no", "cancel", "stop"}


def is_yes(text):
    """Spoken confirmation. Any 'no' word wins over a 'yes' word."""
    words = {w.strip(_PUNCT).lower() for w in text.split()}
    if words & NO_WORDS:
        return False
    return bool(words & YES_WORDS)


# --------------------------------------------------------------- aliases
def find_alias(text, aliases):
    """aliases = {spoken name: url}. Exact (longest) match first, then fuzzy."""
    hits = [n for n in aliases if n and n in text]
    if hits:
        n = max(hits, key=len)
        return n, aliases[n]
    best = None
    for n, u in aliases.items():
        if len(n) < 4:
            continue
        s = fuzz.partial_ratio(n.lower(), text.lower())
        if s >= 85 and (best is None or s > best[0]):
            best = (s, n, u)
    return (best[1], best[2]) if best else None


# ------------------------------------------------------ rule triggers
SEARCH_TRIGGERS = {"खोज", "खोज्नुस्", "सर्च", "सर्च्", "सर्ड्स", "सार्च", "search"}
OPEN_TRIGGERS = {"खोल", "खोल्नुस्", "जाउ", "open", "go"}
SITE_MARKERS = {"साइट", "साईट", "वेबसाइट", "वेबसाईट", "website", "site"}


def _words(text):
    return [w.strip(_PUNCT).lower() for w in text.split()]


def has_search_trigger(text):
    return any(w in SEARCH_TRIGGERS for w in _words(text))


_DICT_PHRASES = {
    "on": ["लेख्न सुरु गर", "लेख्न सुरु गर्नुस्", "लेख्न शुरु गर", "टाइप गर्न सुरु गर", "डिक्टेसन सुरु गर",
           "लेख्न थाल", "डिक्टेसन अन गर", "dictation on", "start typing"],
    "off": ["लेख्न बन्द गर", "लेख्न बन्द गर्नुस्", "टाइप बन्द गर", "डिक्टेसन बन्द गर", "लेख्न रोक",
            "लेख्न रोक्नुस्", "dictation off", "stop typing"],
    "enter": ["इन्टर थिच", "इन्टर थिच्नुस्", "इन्टर गर", "enter थिच", "press enter"],
}


def dictation_control(text, min_score=82, min_margin=5):
    """'on' | 'off' | 'enter' | None. Whole-utterance fuzzy match, so the phrase that
    STARTS dictation can never be typed into the box as text."""
    t = " ".join(norm_deva(text).lower().strip(_PUNCT + " ").split())
    if not t:
        return None
    scores = sorted(
        ((max(fuzz.ratio(t, norm_deva(p).lower()) for p in ps), k) for k, ps in _DICT_PHRASES.items()),
        reverse=True)
    if scores[0][0] < min_score or scores[0][0] - scores[1][0] < min_margin:
        return None
    return scores[0][1]


# ----------------------------------------------- read aloud (rule-only)
_READ_PHRASES = {
    "read": ["यो पढेर सुनाउ", "पढेर सुनाउ", "पढेर सुनाउनुस्", "मलाई पढेर सुनाउ", "यो पेज पढेर सुनाउ",
             "पढेर सुनाइदेउ", "यो पढिदेउ", "पढिदेउ", "यो लेख पढेर सुनाउ", "यो लेख पढिदेउ",
             "यो समाचार पढेर सुनाउ", "read this out", "read this out for me",
             "read it for me", "read this for me", "read it out", "read aloud", "read this page",
             "read it out loud", "read out loud"],
    "stop": ["पढ्न बन्द गर", "पढ्न रोक", "पढ्न रोक्नुस्", "पढ्ने बन्द गर", "पढाइ रोक",
             "stop reading", "stop reading please", "stop the reading"],
}


def read_control(text, min_score=85, min_margin=5):
    """'read' | 'stop' | None. Whole-utterance fuzzy match (same idea as dictation_control)."""
    t = " ".join(norm_deva(text).lower().strip(_PUNCT + " ").split())
    if not t:
        return None
    scores = sorted(
        ((max(fuzz.ratio(t, norm_deva(p).lower()) for p in ps), k) for k, ps in _READ_PHRASES.items()),
        reverse=True)
    if scores[0][0] < min_score or scores[0][0] - scores[1][0] < min_margin:
        return None
    return scores[0][1]