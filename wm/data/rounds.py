"""From recorded 60 fps rounds to what the world model trains on: a short pause after
each round, keys between rounds that say nothing about when the next one starts, and fewer frames per second.

The recordings themselves are never changed. tools/encode_latents.py applies this while encoding."""
from __future__ import annotations

import numpy as np
import torch

RECORDED_FPS = 60
OLD_HOLD = 60  # identical frames after a round in recordings whose manifest has no "hold"


def between_rounds(n: int, last: np.ndarray | None, play: np.ndarray, following: np.ndarray | None, rng) -> np.ndarray:
    """(n, 4) keys for the frames between two rounds, where the game ignores them.

    Must not reveal the moment the next round starts: the player holds the last key all the way (3 in 10), lets go all
    the way (3 in 20), or changes keys at random moments, partly to none, and may already press the key that the next
    round starts with. `last`: key at the end of the round before; `following`: first key of the next round."""
    keys, kind = np.zeros((n, 4), np.uint8), rng.random()
    if kind < 0.3 and last is not None:
        keys[:] = last
    elif kind >= 0.45:
        t = 0
        while t < n:
            end = t + int(rng.integers(4, 31))
            keys[t:end] = 0 if rng.random() < 0.25 else play[rng.integers(len(play))]
            t = end
    if last is not None:
        keys[:int(rng.integers(16))] = last
    if following is not None:
        keys[n - int(rng.integers(min(n, 16))):] = following
    return keys


def match_keys(rounds: list[dict], pause: int, rng) -> list[np.ndarray]:
    """One player's keys for every frame of a match, per round; keys[t] leads from frame t to the next one, which for
    the last frame is the first of the next round. rounds: {"keys": recorded (T, 4), "intro", "hold"} in order."""
    play = [r["keys"][r["intro"]:len(r["keys"]) - r["hold"]] for r in rounds]
    everything = np.concatenate(play)
    gaps = [between_rounds((pause + 1 if i else 0) + (rounds[i]["intro"] if i < len(rounds) else 0),
                           play[i - 1][-1] if i else None, everything, play[i][0] if i < len(rounds) else None, rng)
            for i in range(len(rounds) + 1)]
    out = []
    for i, r in enumerate(rounds):
        before = gaps[i][len(gaps[i]) - r["intro"]:]
        out.append(np.concatenate([before, play[i], gaps[i + 1][:pause + 1]]))
    return out


def thin(frames: torch.Tensor, keys: np.ndarray, step: int, start: int) -> tuple[torch.Tensor, np.ndarray]:
    """Every step-th frame from `start`, an even number of them, with one key state per kept frame: what was held for
    most of the time until the next one."""
    at = np.arange(start, len(frames), step)
    at = at[:len(at) // 2 * 2]
    held = np.stack([keys[np.minimum(at + i, len(keys) - 1)] for i in range(step)])
    return frames[torch.from_numpy(at)], (2 * held.sum(0) > step).astype(np.uint8)


def prepare_match(games: list[dict], load, fps: int, pause: int, start: int, name: str) -> list[dict]:
    """The rounds of one match, ready to encode. games: its manifest entries in order; load(file) -> saved view;
    pause: recorded frames to keep after a round; start: which of the first RECORDED_FPS / fps frames to begin with."""
    assert RECORDED_FPS % fps == 0
    out = [{} for _ in games]
    for p in ("p0", "p1"):
        views = [load(g[p]["file"]) for g in games]
        rounds = [{"keys": v["actions_wasd"].numpy().astype(np.uint8), "intro": g["intro"], "hold": g.get("hold", OLD_HOLD)}
                  for g, v in zip(games, views)]
        rng = np.random.default_rng([start, *f"{name}_{p}".encode()])
        for i, (r, v, keys) in enumerate(zip(rounds, views, match_keys(rounds, pause, rng))):
            assert r["hold"] >= pause and len(v["frames"]) == len(r["keys"]) + 1
            frames = v["frames"][:len(v["frames"]) - r["hold"] + pause]
            assert len(frames) == len(keys), (name, len(frames), len(keys))
            out[i][p] = thin(frames, keys, RECORDED_FPS // fps, start)
    return out
