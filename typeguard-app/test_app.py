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
    for table in ("users (name TEXT PRIMARY KEY, profile TEXT)",
                  "attempts (account TEXT, typist TEXT, result TEXT)", "seen (account TEXT, timing TEXT)"):
        main.run(f"CREATE TABLE IF NOT EXISTS {table}")
    return TestClient(main.app)


def attempt(rng, hold=90, gap=180, password=PASSWORD):
    t, keys = 0, []
    for i, ch in enumerate(PASSWORD.upper()):
        t += gap + i * 9 + rng.gauss(0, 30)
        keys.append([ord(ch), t, t + hold + (i % 4) * 20 + rng.gauss(0, 12)])
    return {"username": "mia", "password": password, "keys": keys, "typist": "mia"}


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
