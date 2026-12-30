"""Lockout, one-time codes and sessions. Kept in memory: a restart clears them."""

import json
import os
import secrets
import time
from pathlib import Path

MAX_FAILURES, CODE_SECONDS = 5, 120
failures, locked_until, pending, sessions = {}, {}, {}, {}


STORE = Path("data/locks.json")   # so that a restart does not lift a lock
if STORE.exists():
    locked_until.update(json.loads(STORE.read_text()))


def lock(user: str) -> None:
    locked_until[user] = time.time() + lock_seconds()
    STORE.parent.mkdir(exist_ok=True)
    STORE.write_text(json.dumps(locked_until))


def lock_seconds() -> int:
    return int(os.environ.get("TYPEGUARD_LOCK_SECONDS", "60"))  # 0 switches lockout off


def wait(user: str) -> int:
    return max(0, round(locked_until.get(user, 0) - time.time()))


def failed(user: str) -> None:
    failures[user] = failures.get(user, 0) + 1
    if failures[user] >= MAX_FAILURES:
        failures[user] = 0
        lock(user)


def new_code(user: str, sample: dict, show: bool = True) -> str:
    """Users without their own security code get a one-time code in the server terminal."""
    token, code = secrets.token_hex(16), f"{secrets.randbelow(10**6):06d}"
    pending[token] = {"user": user, "code": code, "sample": sample,
                      "expires": time.time() + CODE_SECONDS}
    if show:
        print(f"\n  ONE-TIME CODE for {user}: {code}\n", flush=True)
    return token


def use_code(token: str, code: str, own_code_matches):
    """Returns (user, sample) if right. Raises ValueError otherwise."""
    item = pending.get(token)
    if not item or time.time() > item["expires"]:
        pending.pop(token, None)
        raise ValueError("The code has expired. Log in again.")
    right = own_code_matches(item["user"], code)
    if right is None:   # no code of their own: compare with the one-time code
        right = secrets.compare_digest(item["code"].encode(), code.strip().encode())
    if not right:   # one wrong code locks the account
        del pending[token]
        lock(item["user"])
        raise ValueError(f"Wrong code. The account is locked for {lock_seconds()} seconds.")
    del pending[token]
    failures.pop(item["user"], None)
    return item["user"], item["sample"]


def new_session(user: str) -> str:
    token = secrets.token_hex(16)
    sessions[token] = {"user": user, "risk": 0.0}
    return token
