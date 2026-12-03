"""Website knowledge WITHOUT training.

* A built-in book of common sites (Nepali + English spellings + search URLs).
* aliases.json adds your own (string URL, or {"url", "search", "names"}).
* Spoken names are matched exactly, then by sound (phonetic_key), so
  'यूट्यूब', 'युट्युब' and 'youtube' all resolve to the same site.
* Unknown site names fall back to a "first result" web search; unknown
  search targets fall back to a `site:` search. So nothing needs retraining.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from urllib.parse import quote, quote_plus, urlparse

from rapidfuzz import fuzz

from commands import (OPEN_TRIGGERS, SEARCH_WORDS, SITE_MARKERS, _PUNCT, extract_query,
                      norm_deva, phonetic_key)

BUILTIN = {
    "google": dict(url="https://www.google.com", search="https://www.google.com/search?q={q}",
                   names=["google", "गुगल", "गूगल"]),
    "youtube": dict(url="https://www.youtube.com", search="https://www.youtube.com/results?search_query={q}",
                    names=["youtube", "युट्युब", "यूट्युब", "यूट्यूब", "युट्यूब"]),
    "facebook": dict(url="https://www.facebook.com", search="https://www.facebook.com/search/top?q={q}",
                     names=["facebook", "फेसबुक"]),
    "gmail": dict(url="https://mail.google.com", search="https://mail.google.com/mail/u/0/#search/{q}",
                  names=["gmail", "जिमेल", "जीमेल"]),
    "wikipedia": dict(url="https://en.wikipedia.org", search="https://en.wikipedia.org/w/index.php?search={q}",
                      names=["wikipedia", "विकिपेडिया"]),
    "maps": dict(url="https://www.google.com/maps", search="https://www.google.com/maps/search/{q}",
                 names=["maps", "google maps", "गुगल म्याप", "म्याप", "नक्सा"]),
    "github": dict(url="https://github.com", search="https://github.com/search?q={q}",
                   names=["github", "गिटहब"]),
    "amazon": dict(url="https://www.amazon.com", search="https://www.amazon.com/s?k={q}",
                   names=["amazon", "अमेजन", "एमेजन"]),
    "daraz": dict(url="https://www.daraz.com.np", search="https://www.daraz.com.np/catalog/?q={q}",
                  names=["daraz", "दराज"]),
    "twitter": dict(url="https://x.com", search="https://x.com/search?q={q}", names=["twitter", "ट्विटर"]),
    "ekantipur": dict(url="https://ekantipur.com", names=["ekantipur", "kantipur", "कान्तिपुर", "इकान्तिपुर"]),
    "onlinekhabar": dict(url="https://www.onlinekhabar.com",
                         names=["onlinekhabar", "online khabar", "अनलाइनखबर", "अनलाइन खबर"]),
    "setopati": dict(url="https://www.setopati.com", names=["setopati", "सेतोपाटी"]),
    "ratopati": dict(url="https://www.ratopati.com", names=["ratopati", "रातोपाटी"]),
    "hamrobazar": dict(url="https://hamrobazar.com", names=["hamrobazar", "hamro bazar", "हाम्रोबजार", "हाम्रो बजार"]),
    "instagram": dict(url="https://www.instagram.com", names=["instagram", "इन्स्टाग्राम", "इन्स्टा"]),
    "whatsapp": dict(url="https://web.whatsapp.com", names=["whatsapp", "व्हाट्सएप", "ह्वाट्सएप"]),
    "linkedin": dict(url="https://www.linkedin.com", names=["linkedin", "लिङ्क्डइन", "लिंक्डइन"]),
    "netflix": dict(url="https://www.netflix.com", names=["netflix", "नेटफ्लिक्स"]),
    "chatgpt": dict(url="https://chatgpt.com", names=["chatgpt", "च्याटजिपिटी", "चयाटजिपिटी"]),
    "claude": dict(url="https://claude.ai", names=["claude", "क्लाउड"]),
}

SUFFIXES = ("मा", "मै", "बाट", "को", "ले", "लाई")
FILLER = {"मा", "मै", "बाट", "on", "in", "at", "from", "the", "to"}
OPEN_WORDS = OPEN_TRIGGERS | SITE_MARKERS | {"मा", "लाई", "पेज", "को", "the", "to"}
DOMAIN_RE = re.compile(r"\b((?:[a-z0-9-]+\.)+(?:com|np|org|net|edu|gov|io|co|info))\b")
DUCKY = "https://duckduckgo.com/?q="


@dataclass
class Site:
    name: str
    url: str
    search: str | None
    domain: str


def _make_site(name, spec):
    url = spec["url"] if spec["url"].startswith("http") else "https://" + spec["url"]
    domain = (urlparse(url).hostname or "").removeprefix("www.")
    return Site(name, url, spec.get("search"), domain)


def _norm(t):
    return norm_deva(t.lower()).strip(_PUNCT + " ")


class SiteBook:
    def __init__(self, specs):
        self.entries = []        # (normalised name, phonetic key, Site) - user entries come first
        self.names = []          # raw spoken names, used to build training data
        for key, spec in specs.items():
            site = _make_site(key, spec)
            for n in dict.fromkeys([key] + list(spec.get("names", []))):
                self.entries.append((_norm(n), phonetic_key(n), site))
                self.names.append(n)

    def match(self, token):
        t = _norm(token)
        cands = [t] + [t[: -len(s)] for s in SUFFIXES if t.endswith(s) and len(t) - len(s) >= 2]
        for c in cands:                                   # 1) exact (with 'मा' etc. removed)
            for name, _, site in self.entries:
                if c == name:
                    return site
        for c in cands:                                   # 2) by sound
            k = phonetic_key(c)
            if len(k) < 3:
                continue
            for _, nk, site in self.entries:
                if len(nk) >= 3 and k[0] == nk[0] and fuzz.ratio(k, nk) >= 85:
                    return site
        return None

    def find(self, tokens):
        """First site mentioned in the tokens -> (Site, start_index, n_tokens) or None."""
        for i in range(len(tokens)):
            if i + 1 < len(tokens):
                for cand in (tokens[i] + " " + tokens[i + 1], tokens[i] + tokens[i + 1]):
                    s = self.match(cand)
                    if s:
                        return s, i, 2
            s = self.match(tokens[i])
            if s:
                return s, i, 1
        return None


def load_book(path="aliases.json"):
    """aliases.json values: "https://site"  or  {"url": ..., "search": "https://site/?q={q}", "names": [...]}"""
    specs = {}
    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        for name, v in raw.items():
            specs[name] = {"url": v} if isinstance(v, str) else dict(v)
    except FileNotFoundError:
        pass
    except (OSError, json.JSONDecodeError, TypeError, KeyError) as e:
        print(f"[warn] cannot read {path}: {e}")
    for k, v in BUILTIN.items():          # user entries first so they win
        specs.setdefault(k, v)
    return SiteBook({k: v for k, v in specs.items() if "url" in v})


def training_names(path="aliases.json"):
    return load_book(path).names


def _spoken_domains(text):
    t = re.sub(r"\s+(?:डट|dot)\s+(?:कम|com)(?=\s|$)", ".com", text, flags=re.I)
    t = re.sub(r"\s+(?:डट|dot)\s+(?:नेट|net)(?=\s|$)", ".net", t, flags=re.I)
    return re.sub(r"\s+(?:डट|dot)\s+(?:ओआरजी|org)(?=\s|$)", ".org", t, flags=re.I)


def split_site_query(text, book):
    """'युट्युबमा बिरामी खोज' -> (Site(youtube), 'बिरामी').  No site -> (None, query)."""
    tokens = text.split()
    hit = book.find(tokens) if book else None
    if not hit:
        return None, extract_query(text)
    site, i, n = hit
    rest = tokens[:i] + tokens[i + n:]
    drop = SEARCH_WORDS | FILLER
    return site, " ".join(w for w in rest if w.strip(_PUNCT).lower() not in drop).strip()


def site_search_url(site, query):
    if site.search:
        return site.search.format(q=quote_plus(query))
    return DUCKY + quote_plus(f"site:{site.domain} {query}")      # works for ANY site


def open_target(text, book):
    """Where to go for 'open site' -> (url, label) or None if no name was heard."""
    t = _spoken_domains(text)
    tokens = t.split()
    hit = book.find(tokens) if book else None
    if hit:
        return hit[0].url, hit[0].name
    m = DOMAIN_RE.search(t.lower())
    if m:
        return "https://" + m.group(1), m.group(1)
    name = " ".join(w for w in tokens if w.strip(_PUNCT).lower() not in OPEN_WORDS).strip()
    if not name:
        return None
    return DUCKY + quote("\\" + name), f"best match for '{name}'"   # DuckDuckGo "\" = first result