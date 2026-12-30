"""Run with:  python -m pytest -q   (uses a temporary database, not yours)"""

import random

import numpy as np
import pytest
from fastapi.testclient import TestClient

import main
import model

PASSWORD = "river lamp demo"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.delenv("TYPEGUARD_CAPTURE", raising=False)
    monkeypatch.setattr(main, "DB", tmp_path / "test.db")
    monkeypatch.setattr(main, "embed", None)  # the distance method alone
    monkeypatch.setattr(main.security, "STORE", tmp_path / "locks.json")
    for store in (main.security.failures, main.security.locked_until, main.security.pending, main.security.sessions):
        store.clear()
    for table in ("users (name TEXT PRIMARY KEY, profile TEXT)",
                  "attempts (account TEXT, typist TEXT, result TEXT)", "seen (account TEXT, timing TEXT)"):
        main.run(f"CREATE TABLE IF NOT EXISTS {table}")
    return TestClient(main.app)


def attempt(rng, hold=90, gap=180, password=PASSWORD):
    t, keys = 0, []
    for i, ch in enumerate(PASSWORD.upper()):
        t += gap + i * 9 + rng.gauss(0, 30)
        keys.append([ord(ch), t, t + hold + (i % 4) * 20 + rng.gauss(0, 12)])
    return {"username": "mia", "password": password, "keys": keys, "typist": "mia", "pin": "482913"}


def enrol(client, rng):
    for _ in range(main.NEEDED):
        assert client.post("/enrol", json=attempt(rng)).status_code == 200


def test_weak_passwords_are_refused(client):
    for bad in ("short", "mia river lamp", "aaaaaaaaaaaaaa"):
        assert client.post("/enrol", json=attempt(random.Random(0), password=bad)).status_code == 400


def test_owner_and_stranger(client):
    rng = random.Random(1)
    enrol(client, rng)
    owner = client.post("/check", json=attempt(rng)).json()
    stranger = client.post("/check", json=attempt(rng, hold=170, gap=420)).json()
    assert owner["password"] and stranger["final"]["decision"] != "allow"
    assert client.post("/check", json=attempt(rng, password="wrong password")).json() == {"password": False}


def test_replay_and_bot_are_blocked(client):
    rng = random.Random(2)
    enrol(client, rng)
    login = attempt(rng)
    client.post("/check", json=login)
    assert "replay" in client.post("/check", json=login).json()["blocked_by"]
    bot = attempt(rng)
    bot["keys"] = [[k[0], i * 200, i * 200 + 100] for i, k in enumerate(bot["keys"])]
    assert "bot" in client.post("/check", json=bot).json()["blocked_by"]


def test_both_methods_must_agree():
    yes, no = {"decision": "allow"}, {"decision": "block"}
    assert main.combine({"distance": yes, "transformer": yes}) == "allow"
    assert main.combine({"distance": yes, "transformer": no}) == "second check"
    assert main.combine({"distance": no, "transformer": no}) == "block"
    assert not model.too_regular(np.random.default_rng(0).uniform(0.05, 0.3, 13), 5)


def test_lockout_after_five_failures(client):
    rng = random.Random(3)
    enrol(client, rng)
    for _ in range(5):
        client.post("/check", json=attempt(rng, password="wrong password"))
    assert client.post("/check", json=attempt(rng)).status_code == 429


def test_code_opens_a_session_and_teaches_the_profile(client, monkeypatch):
    rng = random.Random(4)
    enrol(client, rng)
    monkeypatch.setattr(main, "combine", lambda result: "second check")
    token = client.post("/check", json=attempt(rng)).json()["code_token"]
    code = "482913"   # the code chosen when the user was created
    assert "session" in client.post("/verify", json={"token": token, "code": code}).json()
    assert len(main.load("mia")["timings"]) == main.NEEDED + 1


def test_security_code_needs_a_login_to_change(client):
    assert client.post("/pin", json={"token": "x", "pin": "111111"}).status_code == 400
    enrol(client, random.Random(6))
    token = main.security.new_session("mia")
    assert client.post("/pin", json={"token": token, "pin": "111111"}).status_code == 200


def test_one_wrong_code_locks_the_account(client, monkeypatch):
    rng = random.Random(7)
    enrol(client, rng)
    monkeypatch.setattr(main, "combine", lambda result: "second check")
    token = client.post("/check", json=attempt(rng)).json()["code_token"]
    assert client.post("/verify", json={"token": token, "code": "000000"}).status_code == 400
    assert client.post("/verify", json={"token": token, "code": "482913"}).status_code == 400
    assert client.post("/check", json=attempt(rng)).status_code == 429


def test_lock_is_reported_and_saved(client):
    for _ in range(5):
        main.security.failed("mia")
    assert 0 < client.get("/lock/mia").json()["seconds"] <= 60
    assert "mia" in main.security.STORE.read_text()
