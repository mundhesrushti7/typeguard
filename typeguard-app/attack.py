"""Attack your own account:  python attack.py USERNAME

The attacker knows the password. First log in once as yourself with capture mode on
(see README), so that there is one "stolen" login to replay. Nothing is written to the database.
"""

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

import model

TRIES = 200
rng = np.random.default_rng(0)

user = sys.argv[1].lower()
db = sqlite3.connect("data/typeguard.db")
row = db.execute("SELECT profile FROM users WHERE name = ?", (user,)).fetchone()
if not row or not Path(f"data/stolen_{user}.json").exists():
    sys.exit("Need a complete profile and one captured login for this user.")
profile = json.loads(row[0])
own = np.array(profile["timings"])
stolen = sorted(json.loads(Path(f"data/stolen_{user}.json").read_text()), key=lambda k: k[1])
codes, n = [k[0] for k in stolen], len(stolen)
embed = model.load_transformer()


def make(holds, pauses):
    """Build a login from hold times and press-to-press pauses, in ms."""
    press = np.r_[0, np.cumsum(pauses)]
    return [[c, p, p + h] for c, p, h in zip(codes, press, holds)]


def replay(noise):
    return [[c, p + rng.normal(0, noise), r + rng.normal(0, noise)] for c, p, r in stolen]


ATTACKS = {
    "bot: perfectly even": lambda: make(np.full(n, 100.0), np.full(n - 1, 200.0)),
    "bot: random": lambda: make(rng.uniform(40, 200, n), rng.uniform(60, 500, n - 1)),
    "bot: human-like averages": lambda: make(rng.normal(100, 20, n), rng.normal(220, 60, n - 1).clip(30)),
    "replay: exact": lambda: replay(0),
    "replay: +-5 ms noise": lambda: replay(5),
    "replay: +-15 ms noise": lambda: replay(15),
    "replay: +-30 ms noise": lambda: replay(30),
}


def judge(keys):
    x = model.features(keys)
    times = model.timings(x, n)
    ok = [model.judge(model.distance, own, times)["decision"] == "allow"]
    if embed and len(profile["vectors"]) == len(own):
        ok.append(model.judge(model.euclid, np.array(profile["vectors"]), embed(x))["decision"] == "allow")
    else:
        ok.append(None)
    return ok, times


seen = np.vstack([own, model.timings(model.features(stolen), n)])
results = {name: [judge(build()) for _ in range(TRIES)] for name, build in ATTACKS.items()}

print(f"\nStep 1. No defence: share of attacks ALLOWED ({TRIES} each)")
print(f"{'attack':<28}{'distance':>10}{'transformer':>13}")
for name, tries in results.items():
    d = np.mean([ok[0] for ok, _ in tries])
    t = "-" if tries[0][0][1] is None else f"{np.mean([ok[1] for ok, _ in tries]):.0%}"
    print(f"{name:<28}{d:>10.0%}{t:>13}")

print("\nStep 2. Choose the replay limit: attacks caught vs real logins wrongly flagged")
genuine = [model.closest_ms(np.delete(own, i, 0), own[i]) for i in range(len(own))]
print(f"your own logins differ from each other by at least {min(genuine):.0f} ms")
for limit in (1, 4, 8, 15, 25):
    caught = {k: np.mean([model.closest_ms(seen, t) < limit for _, t in v])
              for k, v in results.items() if k.startswith("replay")}
    wrong = np.mean([g < limit for g in genuine])
    print(f"limit {limit:>2} ms | real flagged {wrong:.0%} | " +
          " | ".join(f"{k.split(': ')[1]} {v:.0%}" for k, v in caught.items()))

print(f"\nStep 3. With the defence (replay {model.REPLAY_MS:.0f} ms, regular {model.REGULAR_MS:.0f} ms)")
for name, tries in results.items():
    through = [ok[0] and not model.attack_reason(seen, t, n) for ok, t in tries]
    print(f"{name:<28}{np.mean(through):>10.0%}  (distance method)")

# Step 4: the distance limit was very loose. Try stricter limits, and require BOTH methods.
print("\nStep 4. Stricter limits and both methods together (with the replay and bot rules)")
has_net = bool(embed) and len(profile["vectors"]) == len(own)


def loo_scores(score, samples):
    """Your own enrolment logins, each scored against the other 14."""
    return [(score(np.delete(samples, i, 0), samples[i]), np.delete(samples, i, 0)) for i in range(len(samples))]


methods = [("distance", model.distance, own, lambda t, x: t)]
if has_net:
    methods.append(("transformer", model.euclid, np.array(profile["vectors"]), lambda t, x: embed(x)))

tries = {}
for name, build in ATTACKS.items():
    rows = []
    for _ in range(TRIES):
        x = model.features(build())
        t = model.timings(x, n)
        rows.append(([score(samples, prep(t, x)) for _, score, samples, prep in methods],
                     model.attack_reason(seen, t, n) is not None))
    tries[name] = rows

for factor in (1.1, 0.9, 0.75, 0.6):
    limits, own_ok = [], np.ones(len(own), bool)
    for _, score, samples, _ in methods:
        mine = loo_scores(score, samples)
        limit = np.quantile([s for s, _ in mine], 0.95) * factor
        limits.append(limit)
        own_ok &= np.array([s <= limit for s, _ in mine])
    print(f"\nlimit x{factor}: you would be stopped on {1 - own_ok.mean():.0%} of your own logins")
    for name, rows in tries.items():
        through = [not flagged and all(s <= l for s, l in zip(scores, limits)) for scores, flagged in rows]
        print(f"   {name:<28}{np.mean(through):>5.0%} allowed")
