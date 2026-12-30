import hashlib
import hmac
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

import model
import security

NEEDED = 15
DB = Path("data/typeguard.db")
MIN_LENGTH = 12
# Long but predictable. A real service would check a large list of leaked passwords.
COMMON = {"password1234", "password@123", "123456789012", "qwertyuiop12", "qwerty123456",
          "iloveyou1234", "welcome@1234", "letmein123456", "correcthorsebatterystaple"}
app = FastAPI()
embed = model.load_transformer()


def run(sql: str, values: tuple = ()) -> list:
    DB.parent.mkdir(exist_ok=True)
    with closing(sqlite3.connect(DB)) as db, db:
        return db.execute(sql, values).fetchall()


run("CREATE TABLE IF NOT EXISTS users (name TEXT PRIMARY KEY, profile TEXT)")
run("CREATE TABLE IF NOT EXISTS attempts (account TEXT, typist TEXT, result TEXT)")

run("CREATE TABLE IF NOT EXISTS seen (account TEXT, timing TEXT)")

# Carry over the single profile from the first version of the app.
OLD = Path("data/profile.json")
if OLD.exists():
    run("INSERT OR IGNORE INTO users VALUES ('owner', ?)", (OLD.read_text(),))
    OLD.rename("data/profile.old.json")


class Attempt(BaseModel):
    username: str
    password: str
    keys: list[tuple[int, float, float]]
    typist: str = ""
    pin: str = ""


def digest(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 200_000).hex()


def load(name: str) -> dict | None:
    rows = run("SELECT profile FROM users WHERE name = ?", (name,))
    return json.loads(rows[0][0]) if rows else None


def check_password(name: str, password: str) -> None:
    """Length over complexity, following NIST SP 800-63B-4."""
    simple = "".join(password.lower().split())
    if len(password) < MIN_LENGTH:
        raise HTTPException(400, f"Use at least {MIN_LENGTH} characters. A few unrelated words work well.")
    if name in simple:
        raise HTTPException(400, "The password must not contain the username.")
    if simple in COMMON or len(set(simple)) < 5:
        raise HTTPException(400, "That password is too easy to guess.")


def combine(result: dict) -> str:
    """Both methods must allow. attack.py showed that one alone is easy to fool."""
    decisions = [result[m]["decision"] for m in ("distance", "transformer") if m in result]
    if all(d == "allow" for d in decisions):
        return "allow"
    return "block" if all(d == "block" for d in decisions) else "second check"


def prepare(a: Attempt):
    if not 4 <= len(a.keys) <= 50:
        raise HTTPException(400, "Use a password of 4 to 50 key presses.")
    x = model.features(a.keys)
    return model.timings(x, len(a.keys)), embed(x) if embed else None


@app.get("/")
def page():
    return FileResponse("index.html")


@app.get("/lock/{name}")
def lock_left(name: str):
    return {"seconds": security.wait(name)}


@app.get("/users")
def users():
    return [{"name": n, "count": len(json.loads(p)["timings"]), "needed": NEEDED}
            for n, p in run("SELECT name, profile FROM users ORDER BY name")]


@app.post("/enrol")
def enrol(a: Attempt):
    name = a.username.strip().lower()
    if not name:
        raise HTTPException(400, "Enter a username.")
    times, vector = prepare(a)
    p = load(name)
    if not p:
        check_password(name, a.password)   # only when a user is created
        if not (a.pin.isdigit() and len(a.pin) == 6):
            raise HTTPException(400, "First choose a 6-digit security code.")
        salt = os.urandom(16).hex()
        p = {"salt": salt, "hash": digest(a.password, salt), "pin": digest(a.pin, salt),
             "timings": [], "vectors": []}
    if not hmac.compare_digest(p["hash"], digest(a.password, p["salt"])):
        raise HTTPException(400, "That is not the password this user started with.")
    if len(p["timings"]) >= NEEDED:
        raise HTTPException(400, "This profile is already complete.")
    if p["timings"] and len(p["timings"][0]) != len(times):
        raise HTTPException(400, "Different number of keys (check Shift). Type it the same way.")
    p["timings"].append(times.tolist())
    if vector is not None:
        p["vectors"].append(vector.tolist())
    run("INSERT OR REPLACE INTO users VALUES (?, ?)", (name, json.dumps(p)))  # no password stored
    return {"name": name, "count": len(p["timings"]), "needed": NEEDED}


@app.post("/check")
def check(a: Attempt):
    if security.wait(a.username):
        raise HTTPException(429, f"Too many failed tries. Wait {security.wait(a.username)} seconds.")
    p = load(a.username)
    if not p or len(p["timings"]) < NEEDED:
        raise HTTPException(400, "This user has no complete profile yet.")
    if not hmac.compare_digest(p["hash"], digest(a.password, p["salt"])):
        security.failed(a.username)
        return {"password": False}
    times, vector = prepare(a)
    if len(p["timings"][0]) != len(times):
        raise HTTPException(400, "Different number of keys (check Shift). Try again.")
    # Research mode: keep one real login, to play the part of a keylogger in attack.py.
    if os.environ.get("TYPEGUARD_CAPTURE") and a.typist == a.username:
        Path(f"data/stolen_{a.username}.json").write_text(json.dumps(a.keys))
    seen = p["timings"] + [json.loads(t) for (t,) in
                           run("SELECT timing FROM seen WHERE account = ?", (a.username,))]
    reason = model.attack_reason(seen, times, len(a.keys))
    run("INSERT INTO seen VALUES (?, ?)", (a.username, json.dumps(times.tolist())))
    if reason:
        security.failed(a.username)
        return {"password": True, "blocked_by": reason}
    result = {"password": True,
              "distance": model.judge(model.distance, np.array(p["timings"]), times)}
    if vector is not None and len(p["vectors"]) == len(p["timings"]):
        result["transformer"] = model.judge(model.euclid, np.array(p["vectors"]), vector)
    result["final"] = {"decision": combine(result)}
    run("INSERT INTO attempts VALUES (?, ?, ?)", (a.username, a.typist, json.dumps(result)))
    decision = result["final"]["decision"]
    if decision == "allow":
        security.failures.pop(a.username, None)
        result["session"] = security.new_session(a.username)
    elif decision == "block":
        security.failed(a.username)
    else:
        sample = {"timings": times.tolist(), "vector": None if vector is None else vector.tolist()}
        result["code_token"] = security.new_code(a.username, sample, show=not p.get("pin"))
        result["own_code"] = bool(p.get("pin"))
    result["has_code"] = bool(p.get("pin"))
    return {**result, "explain": model.explain(np.array(p["timings"]), times, len(a.keys))}


@app.get("/report")
def report():
    rows = [(account, typist, json.loads(r)) for account, typist, r in run("SELECT * FROM attempts")]
    out = {}
    for method in ("final", "distance", "transformer"):
        out[method] = {}
        for group, same in (("owner", True), ("other", False)):
            got = [r[method]["decision"] for a, t, r in rows if (a == t) == same and method in r]
            out[method][group] = {"in": got.count("allow"), "code": got.count("second check"),
                                  "blocked": got.count("block"), "total": len(got)}
    return out


class Pin(BaseModel):
    token: str
    pin: str


@app.post("/pin")
def set_pin(body: Pin):
    """Only someone already logged in can set or change the security code."""
    session = security.sessions.get(body.token)
    if not session or not (body.pin.isdigit() and len(body.pin) == 6):
        raise HTTPException(400, "Log in first, then choose 6 digits.")
    p = load(session["user"])
    p["pin"] = digest(body.pin, p["salt"])
    run("UPDATE users SET profile = ? WHERE name = ?", (json.dumps(p), session["user"]))
    return {"saved": True}


@app.delete("/users/{name}")
def delete(name: str):
    run("DELETE FROM users WHERE name = ?", (name,))
    run("DELETE FROM seen WHERE account = ?", (name,))
    run("DELETE FROM attempts WHERE account = ? OR typist = ?", (name, name))
    return users()


KEEP = 30          # newest logins kept in a profile


class Code(BaseModel):
    token: str
    code: str


@app.post("/verify")
def verify(c: Code):
    """A correct code proves who it is, so the profile may safely learn this login."""
    try:
        user, sample = security.use_code(c.token, c.code, lambda user, code: (
            None if not load(user).get("pin")
            else hmac.compare_digest(load(user)["pin"], digest(code.strip(), load(user)["salt"]))))
    except ValueError as error:
        raise HTTPException(400, str(error))
    p = load(user)
    p["timings"] = (p["timings"] + [sample["timings"]])[-KEEP:]
    if sample["vector"] is not None:
        p["vectors"] = (p["vectors"] + [sample["vector"]])[-KEEP:]
    run("UPDATE users SET profile = ? WHERE name = ?", (json.dumps(p), user))
    return {"session": security.new_session(user), "has_code": bool(p.get("pin"))}


