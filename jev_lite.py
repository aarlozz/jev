"""
JEV-lite v1: one small encoder, several typed heads, plain code decides.
No generation anywhere. Every question has a fixed answer type.

  intent       -> Choice (see commands.INTENTS)
  complete     -> yes/no (is the utterance finished?)
  destructive  -> yes/no (would acting on it be hard to undo?)

  python jev_lite.py train [--epochs 4]   # synthetic data + your labelled logs -> jev_lite.pt
  python jev_lite.py                      # type text, see answers + latency
"""
from __future__ import annotations

import argparse
import os
import random
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from commands import INTENTS, decide
from logs import read_logs, split_of
from sites import training_names

BASE = "distilbert-base-multilingual-cased"  # swap for a stronger Nepali encoder later
CKPT = "jev_lite.pt"

# ---------------------------------------------------------------- data
SAFE_T = ["लगइन", "सबमिट", "मेनु", "होम", "सेटिङ", "login", "next", "submit"]
RISKY_T = ["मेटाउनुहोस्", "डिलिट", "भुक्तानी", "अर्डर रद्द", "delete", "pay now", "logout"]
CLICK = ["{t} मा क्लिक गर", "{t} थिच", "{t} खोल", "{t} बटन थिच्नुस्", "click {t}", "{t} मा जाउ"]
CLICK_NUM = ["{n} नम्बर खोल", "{n} नम्बर क्लिक गर", "नम्बर {n} थिच", "{n} नम्बर थिच्नुस्",
             "{n} नम्बरमा क्लिक गर", "number {n}"]
NUMBERS = ["१", "२", "३", "४", "५", "६", "७", "८", "९", "१०", "१२", "एक", "दुई", "तीन",
           "चार", "पाँच", "1", "2", "3", "4", "5", "7", "9", "12"]
SEARCH = ["{q} खोज", "{q} सर्च गर", "{q} खोज्नुस्", "search {q}", "{q} search गर"]
SITE_SEARCH = ["{site} मा {q} खोज", "{site}मा {q} खोज", "{site} मा {q} सर्च गर", "{q} {site} मा खोज",
               "search {q} on {site}", "{site} मा {q} खोज्नुस्"]
QUERY_WORDS = ["बिरामी", "कविता", "गीत", "समाचार", "मौसम", "रिजल्ट", "परीक्षा", "नेपाल", "काठमाडौं", "पोखरा",
               "रेसिपी", "फिल्म", "भिडियो", "कम्प्युटर", "इन्जिनियरिङ", "छात्रवृत्ति", "भिसा", "जागिर", "बैंक",
               "football", "python", "weather", "news", "music", "laptop", "mobile", "price", "tutorial", "ai",
               "recipe", "movie", "song"]


def random_query(max_words=3):
    """Free-form queries so the model learns the PATTERN (words + a search word), not 8 fixed queries."""
    return " ".join(random.sample(QUERY_WORDS, random.randint(1, max_words)))
QUERIES = ["काठमाडौं मौसम", "नेपाल समाचार", "लोकसेवा तयारी", "भिसा आवेदन",
           "weather", "football score", "himalaya ai", "बालुवाटार"]
OPEN = ["{name} खोल", "{name} साइट खोल", "{name} वेबसाइट खोल", "{name} मा जाउ", "open {name}"]

FIXED = {
    "scroll_down": ["तल जाउ", "तल स्क्रोल गर", "scroll down", "अलि तल सार"],
    "scroll_up": ["माथि जाउ", "माथि स्क्रोल गर", "scroll up", "अलि माथि सार"],
    "scroll_top": ["माथिसम्म जाउ", "सबैभन्दा माथि जाउ", "पेजको माथि जाउ", "top मा जाउ"],
    "scroll_bottom": ["तलसम्म जाउ", "सबैभन्दा तल जाउ", "पेजको अन्त्यमा जाउ", "bottom मा जाउ"],
    "go_back": ["पछाडि जाउ", "फर्क", "back जाउ", "अघिल्लो पेजमा जाउ"],
    "go_forward": ["अगाडि जाउ", "फेरि अगाडि जाउ", "forward जाउ", "अर्को पेजमा जाउ"],
    "refresh": ["पेज रिफ्रेस गर", "रिफ्रेस गर", "पेज रिलोड गर", "refresh गर", "फेरि लोड गर"],
    "press_enter": ["इन्टर थिच", "इन्टर थिच्नुस्", "enter थिच", "इन्टर गर"],
    "play_pause": ["भिडियो रोक", "भिडियो चलाउ", "भिडियो रोक्नुस्", "pause गर", "play गर", "भिडियो पज गर"],
    "new_tab": ["नयाँ ट्याब खोल", "नयाँ ट्याब खोल्नुस्", "new tab खोल", "अर्को ट्याब खोल"],
    "close_tab": ["ट्याब बन्द गर", "यो ट्याब बन्द गर", "ट्याब बन्द गर्नुस्", "close tab"],
    "dictate_on": ["लेख्न सुरु गर", "टाइप गर्न सुरु गर", "डिक्टेसन सुरु गर", "लेख्न थाल", "लेख्न शुरु गर", "लेख्न सुरु गर्नुस्"],
    "dictate_off": ["लेख्न बन्द गर", "टाइप बन्द गर", "डिक्टेसन बन्द गर", "लेख्न रोक", "लेख्न बन्द गर्नुस्", "लेख्न रोक्नुस्"],
}
NONE_PHRASES = [
    "आज मौसम कस्तो छ", "ठीक छ", "हजुर के भन्नु भयो", "अलि पर्खनुस्", "यो राम्रो छ",
    "म खाना खाँदै छु", "hello testing", "मैले तल जानु पर्छ", "उसले पछाडि हेर्यो",
    "आज समाचार हेरें", "खाना खायौ", "के छ खबर", "भोलि भेटौंला", "यो पेज राम्रो छ",
    "हल्लो हल्लो", "अनि के छ", "म अलि बाहिर जान्छु", "तिमीले के भन्यौ", "म खोज्दै छु", "साइट राम्रो छ",
]
MISHEAR = {  # typical Whisper spellings of command words
    "सर्च": ["सर्ड्स", "सर्च्", "सार्च"], "क्लिक": ["क्लीक", "क्लिक्", "किलक"],
    "स्क्रोल": ["स्क्रल", "स्क्रोल्"], "नम्बर": ["नंबर", "नम्बर्"],
    "जाउ": ["जाऊ", "जाउँ"], "थिच": ["थिच्"], "खोल": ["खोल्"],
}


def load_site_names(path="aliases.json"):
    """Built-in site names + yours from aliases.json (both scripts)."""
    return training_names(path)


def make_example(sites):
    r = random.random()
    if r < 0.14:
        if random.random() < 0.4:
            return random.choice(SITE_SEARCH).format(site=random.choice(sites), q=random_query()), "search", 0
        q = random.choice(QUERIES) if random.random() < 0.3 else random_query()
        return random.choice(SEARCH).format(q=q), "search", 0
    if r < 0.32:
        risky = random.random() < 0.3
        t = random.choice(RISKY_T) if risky else (random.choice(SAFE_T) if random.random() < 0.5 else random_query(2))
        return random.choice(CLICK).format(t=t), "click", int(risky)
    if r < 0.42:
        return random.choice(CLICK_NUM).format(n=random.choice(NUMBERS)), "click_number", 0
    if r < 0.47:
        return random.choice(OPEN).format(name=random.choice(sites)), "open_site", 0
    if r < 0.70:
        return random.choice(NONE_PHRASES), "none", 0
    intent = random.choice(list(FIXED))
    return random.choice(FIXED[intent]), intent, 0


def augment(text):
    """Imitate ASR noise on 30% of training utterances."""
    if random.random() > 0.3:
        return text
    words = text.split()
    i = random.randrange(len(words))
    w = words[i]
    if w in MISHEAR and random.random() < 0.7:
        words[i] = random.choice(MISHEAR[w])
    elif len(w) > 3:
        j = random.randrange(len(w))
        words[i] = w[:j] + w[j + 1:] if random.random() < 0.5 else w[:j] + w[j] + w[j:]
    return " ".join(words)


def sample_utterances(n, want, sites):
    """Sample n utterances whose CLEAN text belongs to the 'train' or 'eval' hash split."""
    out = []
    while len(out) < n:
        text, intent, risky = make_example(sites)
        if split_of(text, 0.1) == want:
            out.append((text, intent, risky))
    return out


def explode(utts, noisy=False):
    """Every utterance becomes word-by-word prefixes, mimicking streaming ASR.
    Only the full utterance is labelled complete=1."""
    rows = []
    for text, intent, risky in utts:
        w = (augment(text) if noisy else text).split()
        for k in range(1, len(w) + 1):
            rows.append((" ".join(w[:k]), INTENTS.index(intent), float(k == len(w)), float(risky)))
    return rows


def real_rows(path="logs.jsonl", repeat=5):
    """Your own labelled mistakes, up-weighted. Rows in the 'eval' split are NEVER used for training."""
    rows = []
    for r in read_logs(path):
        if r.get("label") not in INTENTS or r.get("split", split_of(r["text"])) == "eval":
            continue
        intent = INTENTS.index(r["label"])
        risky = float(bool(r.get("risky")) and r["label"] == "click")
        w = r["text"].split()
        for _ in range(repeat):
            for k in range(1, len(w) + 1):
                rows.append((" ".join(w[:k]), intent, float(k == len(w)), risky))
    return rows


# --------------------------------------------------------------- model
class JEV(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = AutoModel.from_pretrained(BASE)
        h = self.enc.config.hidden_size
        self.intent = nn.Linear(h, len(INTENTS))
        self.complete = nn.Linear(h, 1)
        self.destructive = nn.Linear(h, 1)

    def forward(self, **batch):
        x = self.enc(**batch).last_hidden_state[:, 0]
        return self.intent(x), self.complete(x).squeeze(-1), self.destructive(x).squeeze(-1)


@torch.inference_mode()
def _validate(model, tok, rows, dev, bs=128):
    model.eval()
    ci = cc = cd = n = ni = 0
    for i in range(0, len(rows), bs):
        b = rows[i:i + bs]
        enc = tok([r[0] for r in b], padding=True, truncation=True, max_length=48, return_tensors="pt")
        li, lc, ld = model(**{k: v.to(dev) for k, v in enc.items()})
        yi = torch.tensor([r[1] for r in b]).to(dev)
        yc = torch.tensor([r[2] for r in b]).to(dev)
        yd = torch.tensor([r[3] for r in b]).to(dev)
        full = yc > 0.5                                     # judge intent on finished utterances only
        ci += int(((li.argmax(-1) == yi) & full).sum())
        ni += int(full.sum())
        cc += int(((lc > 0) == (yc > 0.5)).sum())
        cd += int(((ld > 0) == (yd > 0.5)).sum())
        n += len(b)
    model.train()
    return {"intent_acc": ci / max(ni, 1), "complete_acc": cc / max(n, 1), "destructive_acc": cd / max(n, 1)}


def train(epochs=4, bs=64, lr=5e-5, n_train=8000, n_val=800, use_logs=True, seed=0, aliases="aliases.json"):
    random.seed(seed)
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(BASE)
    sites = load_site_names(aliases)
    rows = explode(sample_utterances(n_train, "train", sites), noisy=True)
    val = explode(sample_utterances(n_val, "eval", sites))
    if use_logs:
        extra = real_rows()
        print(f"real labelled rows from logs: {len(extra)}")
        rows += extra
    print(f"train rows {len(rows)} | val rows {len(val)} | device {dev}")

    model = JEV().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    ce, bce = nn.CrossEntropyLoss(), nn.BCEWithLogitsLoss()

    def collate(b):
        enc = tok([r[0] for r in b], padding=True, truncation=True, max_length=48, return_tensors="pt")
        return (enc, torch.tensor([r[1] for r in b]),
                torch.tensor([r[2] for r in b]), torch.tensor([r[3] for r in b]))

    dl = DataLoader(rows, batch_size=bs, shuffle=True, collate_fn=collate)
    total = epochs * len(dl)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
    best, best_state = -1.0, None
    model.train()
    for ep in range(epochs):
        for i, (enc, yi, yc, yd) in enumerate(dl):
            enc = {k: v.to(dev) for k, v in enc.items()}
            li, lc, ld = model(**enc)
            loss = ce(li, yi.to(dev)) + bce(lc, yc.to(dev)) + bce(ld, yd.to(dev))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if i % 100 == 0:
                print(f"ep {ep} step {i}/{len(dl)} loss {loss.item():.4f}")
        m = _validate(model, tok, val, dev)
        print(f"== epoch {ep} validation: {m}")
        score = m["intent_acc"] + m["destructive_acc"]
        if score > best:
            best = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save({"state": best_state, "intents": INTENTS, "base": BASE}, CKPT)
    print("saved", CKPT, "(best epoch)")
    print("NOTE: synthetic validation is easy. Trust eval.py on real, held-out sentences instead.")


class JEVLite:
    def __init__(self, ckpt=CKPT):
        if not os.path.exists(ckpt):
            raise SystemExit(f"{ckpt} not found. Train first:  python jev_lite.py train")
        ck = torch.load(ckpt, map_location="cpu")
        if not isinstance(ck, dict) or "intents" not in ck:
            raise SystemExit(f"{ckpt} is from the old format. Retrain:  python jev_lite.py train")
        if ck["intents"] != INTENTS:
            raise SystemExit("The intent list changed since this checkpoint was trained. "
                             "Retrain:  python jev_lite.py train")
        self.tok = AutoTokenizer.from_pretrained(ck.get("base", BASE))
        self.model = JEV()
        self.model.load_state_dict(ck["state"])
        self.model.eval()

    def warmup(self):
        self.ask("तल जाउ")

    def ask(self, text):
        return self.ask_batch([text])[0]

    @torch.inference_mode()
    def ask_batch(self, texts, bs=64):
        out = []
        for i in range(0, len(texts), bs):
            chunk = [t if t.strip() else "." for t in texts[i:i + bs]]
            enc = self.tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=48)
            li, lc, ld = self.model(**enc)
            conf, idx = li.softmax(-1).max(-1)
            for j in range(len(chunk)):
                out.append({
                    "intent": INTENTS[int(idx[j])],
                    "intent_p": round(float(conf[j]), 3),
                    "complete": round(float(lc[j].sigmoid()), 3),
                    "destructive": round(float(ld[j].sigmoid()), 3),
                })
        return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="repl", choices=["train", "repl"])
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--no-logs", action="store_true")
    a = ap.parse_args()
    if a.cmd == "train":
        train(epochs=a.epochs, use_logs=not a.no_logs)
    else:
        jev = JEVLite()
        jev.warmup()
        while True:
            text = input("text> ")
            t0 = time.perf_counter()
            o = jev.ask(text)
            ms = (time.perf_counter() - t0) * 1000
            print(f"{decide(o, t_complete=0.0):7} {ms:5.0f}ms {o}")