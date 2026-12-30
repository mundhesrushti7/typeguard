"""How well did it do on YOUR computer?  python report.py"""

import json
from pathlib import Path

rows = [json.loads(line) for line in Path("data/attempts.jsonl").read_text().splitlines()]
for method in ("distance", "transformer"):
    for who, label in (("me", "me, wrongly stopped"), ("other", "others, wrongly allowed")):
        tries = [r[method]["decision"] for r in rows if r["who"] == who and method in r]
        if tries:
            wrong = sum((d != "allow") if who == "me" else (d == "allow") for d in tries)
            print(f"{method:<12}{label:<26}{wrong} of {len(tries)}")
