"""Fast unit tests for everything that needs no mic, model or browser.   pytest -q"""
import math

from commands import (decide, extract_number, extract_query, extract_target, find_alias,
                      is_risky_label, is_yes, looks_like_garbage, pick_target, site_allowed)
from eval import score
from logs import split_of
from metrics import cer, edit_distance, percentile, prf, wer


def o(intent="scroll_down", p=0.95, complete=0.9, destructive=0.0):
    return {"intent": intent, "intent_p": p, "complete": complete, "destructive": destructive}


# ---------------------------------------------------------------- policy
def test_decide_basic():
    assert decide(o()) == "act"
    assert decide(o(complete=0.2)) == "wait"
    assert decide(o(intent="none")) == "ignore"
    assert decide(o(p=0.5)) == "ignore"
    assert decide(o(intent="click", destructive=0.9)) == "ask"
    assert decide(o(intent="click", destructive=0.1)) == "act"


def test_decide_voice_mode_ignores_complete_head():
    assert decide(o(complete=0.0), t_complete=0.0) == "act"


def test_close_tab_always_asks():
    assert decide(o(intent="close_tab")) == "ask"


# --------------------------------------------------------------- parsing
def test_extract_number():
    assert extract_number("३ नम्बर खोल") == 3
    assert extract_number("तीन नम्बर खोल") == 3
    assert extract_number("नम्बर 12 थिच") == 12
    assert extract_number("१० नम्बर क्लिक गर") == 10
    assert extract_number("number five") == 5
    assert extract_number("नम्बर खोल") is None


def test_extract_query_and_target():
    assert extract_query("नेपाल समाचार सर्च गर") == "नेपाल समाचार"
    assert extract_query("search weather") == "weather"
    assert extract_query("सर्च गर") == ""
    assert extract_target("लगइन मा क्लिक गर") == "लगइन"


def test_pick_target():
    labels = ["Home", "Login", "Login with Google", "Settings"]
    assert pick_target("login", labels) == 1
    assert pick_target("nonexistent thing", labels) is None
    assert pick_target("home", ["Home", "Home"]) is None      # tie -> ambiguous
    assert pick_target("x", ["a", "b"]) is None               # tiny labels never match loosely
    assert pick_target("", labels) is None


# ---------------------------------------------------------------- safety
def test_risky_labels():
    assert is_risky_label("Delete account")
    assert is_risky_label("Payment details")
    assert is_risky_label("खाता मेटाउनुहोस्")
    assert not is_risky_label("Border colour")
    assert not is_risky_label("Home")


def test_site_allowed():
    allowed = ["youtube.com"]
    assert site_allowed("https://www.youtube.com/watch?v=1", allowed)
    assert site_allowed("https://m.youtube.com", allowed)
    assert not site_allowed("https://evil-youtube.com", allowed)
    assert not site_allowed("https://example.com", allowed)
    assert site_allowed("https://anything.com", [])


def test_garbage_and_confirmation():
    assert looks_like_garbage("")
    assert looks_like_garbage("a")
    assert looks_like_garbage("तल तल तल तल तल")
    assert not looks_like_garbage("तल जाउ")
    assert is_yes("हो")
    assert is_yes("ठीक छ")
    assert not is_yes("होइन")
    assert not is_yes("हो होइन")
    assert not is_yes("")


def test_find_alias():
    al = {"कान्तिपुर": "https://ekantipur.com", "युट्युब": "https://youtube.com"}
    assert find_alias("कान्तिपुर साइट खोल", al)[1] == "https://ekantipur.com"
    assert find_alias("कान्तीपुर खोल", al)[0] == "कान्तिपुर"       # Whisper spelling variant
    assert find_alias("तल जाउ", al) is None


# --------------------------------------------------------------- metrics
def test_metrics():
    assert edit_distance("abc", "abd") == 1
    assert math.isclose(wer(["a b c"], ["a x c"]), 1 / 3)
    assert cer(["abc"], ["abc"]) == 0
    assert wer(["तल जाउ।"], ["तल जाउ"]) == 0                     # punctuation ignored
    assert percentile([1, 2, 3, 4, 5], 50) == 3
    r = prf(["a", "a", "b"], ["a", "b", "b"], ["a", "b"])
    assert r["a"][1] == 0.5 and r["b"][0] == 0.5


def test_split_is_deterministic():
    assert split_of("तल जाउ") == split_of("  तल जाउ ")


def test_score():
    rows = [("a", "scroll_down"), ("b", "none"), ("c", "click"), ("d", "none")]
    outs = [o("scroll_down"), o("scroll_up"), o("none"), o("none")]
    m, y, p = score(rows, outs)
    assert p == ["scroll_down", "scroll_up", "none", "none"]
    assert m["cmd_recall"] == 0.5 and m["miss_rate"] == 0.5
    assert m["false_trigger_rate"] == 0.5 and m["wrong_action_rate"] == 0
