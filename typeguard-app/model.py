"""Turns a typed attempt into scores. LOW score = looks like the owner."""

from pathlib import Path

import numpy as np

MODEL = Path("model")


def features(keys):
    """keys: [keycode, press_ms, release_ms] in press order. Same numbers as in training."""
    code, press, release = np.array(sorted(keys, key=lambda k: k[1]), float).T
    press, release = press / 1000, release / 1000
    x = np.zeros((50, 4), np.float32)
    n = len(code)
    x[:n, 0] = np.clip(release - press, 0, 1)
    x[1:n, 1] = np.clip(press[1:] - release[:-1], -1, 2)
    x[1:n, 2] = np.clip(press[1:] - press[:-1], 0, 2)
    x[:n, 3] = code / 255
    return x


def timings(x, n):
    """The hold and gap times only, for the distance method."""
    return np.concatenate([x[:n, 0], x[1:n, 1], x[1:n, 2]])


def load_transformer():
    """Returns a function (attempt -> vector), or None if the model files are absent."""
    if not (MODEL / "final_transformer.pt").exists() or not (MODEL / "scaling.npz").exists():
        return None
    import torch
    from torch import nn

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.start = nn.Linear(4, 128)
            self.place = nn.Parameter(torch.zeros(50, 128))
            layer = nn.TransformerEncoderLayer(128, 4, 256, dropout=0.1, batch_first=True)
            self.body = nn.TransformerEncoder(layer, 3)
            self.head = nn.Linear(128, 128)

        def forward(self, x):
            mask = (x[..., 3] > 0).unsqueeze(-1).float()
            h = self.body(self.start(x) + self.place, src_key_padding_mask=mask[..., 0] == 0)
            return nn.functional.normalize(self.head((h * mask).sum(1) / mask.sum(1)), dim=1)

    net = Encoder().eval()
    net.load_state_dict(torch.load(MODEL / "final_transformer.pt", map_location="cpu", weights_only=True))
    scale = np.load(MODEL / "scaling.npz")

    def embed(x):
        y = x.copy()
        y[:, :3] = (x[:, :3] - scale["mean"]) / scale["std"]
        y[x[:, 3] == 0] = 0
        with torch.no_grad():
            return net(torch.tensor(y[None]))[0].numpy()

    return embed


def distance(samples, attempt):
    centre = samples.mean(0)
    spread = np.abs(samples - centre).mean(0) + 0.01
    return float((np.abs(attempt - centre) / spread).mean())


def euclid(samples, attempt):
    return float(np.linalg.norm(attempt - samples.mean(0)))


def explain(samples, attempt, n):
    """How each hold and each pause differs from the owner's habit, in key order."""
    centre = samples.mean(0)
    spread = np.abs(samples - centre).mean(0) + 0.01
    z = (attempt - centre) / spread
    def part(i):
        return {"now": round(float(attempt[i]) * 1000), "usual": round(float(centre[i]) * 1000),
                "z": round(float(z[i]), 2)}
    # layout of attempt: n holds, n-1 release-to-press gaps, n-1 press-to-press gaps
    return [{"hold": part(k), "pause": part(2 * n + k - 2) if k else None} for k in range(n)]


def judge(score, samples, attempt):
    """Thresholds come from leaving out one of YOUR samples at a time. A rule of thumb."""
    own = [score(np.delete(samples, i, 0), samples[i]) for i in range(len(samples))]
    limit = float(np.quantile(own, 0.95)) * 1.1
    value = score(samples, attempt)
    decision = "allow" if value <= limit else "second check" if value <= limit * 1.4 else "block"
    return {"score": round(value, 3), "limit": round(limit, 3), "decision": decision}


# ---- attack defences (measured with attack.py) ----
REPLAY_MS = 8.0     # a person never repeats a login this precisely
REGULAR_MS = 4.0    # a person's key holds always vary more than this


def closest_ms(seen, attempt):
    """Average timing difference, in ms, from the most similar attempt seen before."""
    return float(np.abs(np.asarray(seen) - attempt).mean(1).min() * 1000) if len(seen) else 1e9


def too_regular(attempt, n):
    """True if every key was held, or every pause lasted, almost exactly as long."""
    return bool(min(attempt[:n].std(), attempt[2 * n - 1:].std()) * 1000 < REGULAR_MS)


def attack_reason(seen, attempt, n):
    if too_regular(attempt, n):
        return "Timing is too regular for a person (looks like a bot)."
    if closest_ms(seen, attempt) < REPLAY_MS:
        return "Almost identical to an earlier login (looks like a replay)."
    return None
