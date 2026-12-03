"""Tests for website handling, cross-script matching, rules and dictation control.   pytest -q"""
from commands import (dictation_control, has_search_trigger, phonetic_key, phonetic_score, pick_target)
from rules import apply_rules
from sites import load_book, open_target, site_search_url, split_site_query

BOOK = load_book("does-not-exist.json")


def o(intent="none", p=0.5):
    return {"intent": intent, "intent_p": p, "complete": 0.9, "destructive": 0.0}


# ---------------------------------------------------- cross-script matching
def test_phonetic_keys_agree_across_scripts():
    assert phonetic_key("लगइन") == phonetic_key("Login") == "lgn"
    assert phonetic_key("फेसबुक") == phonetic_key("facebook")
    assert phonetic_key("सबमिट") == phonetic_key("submit")
    assert phonetic_key("होम") == phonetic_key("Home")
    assert phonetic_score("युट्युब", "YouTube") >= 85


def test_pick_target_nepali_speech_english_page():
    labels = ["Home", "Login", "Login with Google", "Settings", "Contact us"]
    assert pick_target("लगइन", labels) == 1
    assert pick_target("होम", labels) == 0
    assert pick_target("सेटिङ", labels) == 3


# ---------------------------------------------------------------- dictation
def test_dictation_control_phrases():
    assert dictation_control("लेख्न सुरु गर") == "on"
    assert dictation_control("लेख्न सुरु गर।") == "on"
    assert dictation_control("लेख्न बन्द गर") == "off"
    assert dictation_control("लेख्न बन्द गर्नुस्") == "off"
    assert dictation_control("इन्टर थिच") == "enter"
    assert dictation_control("नेपाल समाचार") is None
    assert dictation_control("आज मौसम राम्रो छ") is None
    assert dictation_control("") is None


# ------------------------------------------------------------------- sites
def test_site_matching_variants():
    for spoken in ("युट्युब", "यूट्यूब", "youtube", "युट्युबमा"):
        assert BOOK.match(spoken).name == "youtube", spoken
    assert BOOK.match("फेसबुक").name == "facebook"
    assert BOOK.match("तल") is None
    assert BOOK.match("लगइन") is None


def test_split_site_query():
    site, q = split_site_query("युट्युबमा बिरामी खोज", BOOK)
    assert site.name == "youtube" and q == "बिरामी"
    site, q = split_site_query("search nepali songs on youtube", BOOK)
    assert site.name == "youtube" and q == "nepali songs"
    site, q = split_site_query("नेपाल समाचार सर्च गर", BOOK)
    assert site is None and q == "नेपाल समाचार"
    site, q = split_site_query("गुगल मा काठमाडौं मौसम खोज", BOOK)
    assert site.name == "google" and q == "काठमाडौं मौसम"


def test_site_search_urls():
    yt = BOOK.match("youtube")
    assert site_search_url(yt, "बिरामी").startswith("https://www.youtube.com/results?search_query=")
    kp = BOOK.match("कान्तिपुर")                      # no search template -> site: fallback
    assert "site%3Aekantipur.com" in site_search_url(kp, "चुनाव")


def test_open_target():
    assert open_target("युट्युब साइट खोल", BOOK)[0] == "https://www.youtube.com"
    assert open_target("hamrobazar डट कम खोल", BOOK)[0] == "https://hamrobazar.com"
    assert open_target("example डट कम खोल", BOOK)[0] == "https://example.com"
    url, label = open_target("नेपाल टेलिकम साइट खोल", BOOK)          # unknown -> first-result fallback
    assert url.startswith("https://duckduckgo.com/?q=%5C") and "best match" in label
    assert open_target("साइट खोल", BOOK) is None


# ------------------------------------------------------------------- rules
def test_rules_search_with_free_query():
    out, why = apply_rules("बिरामी सर्च गर", o("none", 0.4), BOOK)
    assert out["intent"] == "search" and why
    out, why = apply_rules("युट्युबमा गीत खोज", o("click", 0.9), BOOK)
    assert out["intent"] == "search"


def test_rules_dictation_phrase_never_becomes_search():
    out, _ = apply_rules("लेख्न सुरु गर", o("search", 0.99), BOOK)
    assert out["intent"] == "dictate_on"


def test_rules_open_site():
    out, _ = apply_rules("कान्तिपुर खोल", o("click", 0.9), BOOK)
    assert out["intent"] == "open_site"
    out, _ = apply_rules("फलाना साइट खोल", o("none", 0.3), BOOK)
    assert out["intent"] == "open_site"


def test_rules_leave_normal_commands_alone():
    for text, intent in [("तल जाउ", "scroll_down"), ("पछाडि जाउ", "go_back"),
                         ("३ नम्बर खोल", "click_number"), ("लगइन मा क्लिक गर", "click"),
                         ("म खोज्दै छु", "none"), ("आज मौसम राम्रो छ", "none")]:
        out, why = apply_rules(text, o(intent, 0.97), BOOK)
        assert out["intent"] == intent and why is None, text


def test_search_trigger():
    assert has_search_trigger("नेपाल सर्च गर")
    assert not has_search_trigger("म खोज्दै छु")