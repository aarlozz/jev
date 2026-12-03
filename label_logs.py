"""
Label what the agent heard, so you can retrain on your real mistakes and measure honestly.

  python label_logs.py                 # label every unlabelled line in logs.jsonl
  python label_logs.py --only-wrong    # only lines the agent acted on or ignored suspiciously

Close voice_agent.py first (both write logs.jsonl).

For each line:
  Enter = the model's intent was right (and the transcript is right)
  number = the correct intent       n = none (should have been ignored)
  t = fix the transcript (gives you a reference for WER)     s = skip forever     q = quit
Progress is saved after every line.
"""
from __future__ import annotations

import argparse

from commands import INTENTS
from logs import read_logs, split_of, write_logs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default="logs.jsonl")
    ap.add_argument("--only-wrong", action="store_true",
                    help="skip lines that were acted on successfully")
    a = ap.parse_args()

    rows = read_logs(a.logs)
    todo = [r for r in rows if r.get("label") is None and r.get("text")]
    if a.only_wrong:
        todo = [r for r in todo if not (r.get("action") in ("act", "ask") and r.get("ok"))]
    print(f"{len(todo)} unlabelled lines\n")
    print("  ".join(f"{i}:{n}" for i, n in enumerate(INTENTS)), "\n")

    for k, r in enumerate(todo, 1):
        print(f"[{k}/{len(todo)}] heard {r['text']!r}  ->  {r.get('intent')} "
              f"(p={r.get('intent_p')}) action={r.get('action')} ok={r.get('ok')}")
        while True:
            ans = input("  label [Enter/number/n/t/s/q]> ").strip().lower()
            if ans == "t":
                fixed = input("  correct transcript> ").strip()
                if fixed:
                    r["ref_text"] = fixed
                continue
            break
        if ans == "q":
            break
        if ans == "s":
            r["label"] = "skip"
        elif ans == "n":
            r["label"] = "none"
        elif ans == "":
            r["label"] = r.get("intent") or "none"
        elif ans.isdigit() and int(ans) < len(INTENTS):
            r["label"] = INTENTS[int(ans)]
        else:
            print("  not understood, skipping this line for now")
            continue
        if r["label"] in INTENTS:
            r["ref_text"] = r.get("ref_text") or r["text"]
            r["split"] = split_of(r["text"])
            if r["label"] == "click":
                r["risky"] = input("  destructive (hard to undo)? [y/N]> ").strip().lower() == "y"
        write_logs(a.logs, rows)

    write_logs(a.logs, rows)
    done = [r for r in rows if r.get("label") in INTENTS]
    ev = sum(1 for r in done if r.get("split") == "eval")
    print(f"\nsaved. labelled lines: {len(done)} (train {len(done) - ev}, held-out eval {ev})")
    print("next: python eval.py jev   |   python jev_lite.py train")


if __name__ == "__main__":
    main()
