"""Tests for read-aloud text handling and the read / stop voice phrases.   pytest -q"""
from commands import dictation_control, read_control
from reader import lang_of, pick_chunks, sanitize, split_sentences, suggest_lang
from rules import apply_rules
from sites import load_book

BOOK = load_book("does-not-exist.json")


def o(intent="none", p=0.5):
    return {"intent": intent, "intent_p": p, "complete": 0.9, "destructive": 0.0}


PAGE = """नेपाल हिमाल, पहाड र तराई गरी तीन भौगोलिक क्षेत्रमा विभाजित छ। काठमाडौं राजधानी हो।
Kathmandu is the capital of Nepal. It has many temples! See https://example.com for more [1].
12
• 😀"""


def test_sanitize_removes_urls_citations_and_symbols():
    t = sanitize(PAGE)
    assert "http" not in t and "[1]" not in t and "😀" not in t and "•" not in t


def test_lang_of_and_suggest():
    assert lang_of("काठमाडौं राजधानी हो।") == "ne"
    assert lang_of("Kathmandu is the capital.") == "en"
    assert lang_of("12 !!") is None
    assert suggest_lang(PAGE) == "ne"
    assert suggest_lang("Hello there. This is English text.") == "en"


def test_pick_chunks_filters_by_chosen_language():
    ne, cut = pick_chunks(PAGE, "ne")
    en, _ = pick_chunks(PAGE, "en")
    assert len(ne) == 2 and all(lang_of(c) == "ne" for c in ne) and not cut
    assert en == ["Kathmandu is the capital of Nepal.", "It has many temples!", "See for more ."] or \
        all(lang_of(c) == "en" for c in en)
    assert not any(c.strip() in ("12", "") for c in ne + en)


def test_pick_chunks_respects_max_chars():
    text = " ".join(f"Sentence number {i} is here." for i in range(50))
    chunks, cut = pick_chunks(text, "en", max_chars=100)
    assert cut and sum(len(c) for c in chunks) <= 100


def test_split_long_sentence():
    long = ", ".join(["word"] * 120)
    parts = split_sentences(long, max_len=100)
    assert len(parts) > 1 and all(len(p) <= 100 for p in parts)


def test_read_phrases():
    for t in ("यो पढेर सुनाउ", "पढेर सुनाउनुस्", "read this out for me", "Read it for me.", "read aloud"):
        assert read_control(t) == "read", t
    for t in ("पढ्न रोक", "पढ्न बन्द गर", "stop reading"):
        assert read_control(t) == "stop", t
    for t in ("तल जाउ", "नेपाल समाचार सर्च गर", "लेख्न सुरु गर", "आज मौसम राम्रो छ", ""):
        assert read_control(t) is None, t


def test_dictation_phrases_not_confused_with_reading():
    assert dictation_control("लेख्न बन्द गर") == "off"
    assert dictation_control("लेख्न सुरु गर") == "on"
    assert read_control("लेख्न बन्द गर") is None


def test_rules_turn_phrases_into_read_intents():
    out, why = apply_rules("यो पढेर सुनाउ", o("none", 0.3), BOOK)
    assert out["intent"] == "read_aloud" and why
    out, _ = apply_rules("पढ्न रोक", o("none", 0.3), BOOK)
    assert out["intent"] == "stop_reading"
    out, why = apply_rules("तल जाउ", o("scroll_down", 0.97), BOOK)
    assert out["intent"] == "scroll_down" and why is None