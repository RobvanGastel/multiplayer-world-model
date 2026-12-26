"""Record matches between the trained agents, as training data for the codec and the world model.

* physics from configs/env/arena.yml in ArenaOracle, and the agents of tools/agent/train_league.py;
* a mix of pairings and a fixed share of draws (configs/data/collect.yml): evenly matched agents would draw
  about 40% of their games;
* `actions_wasd` follows the screen: W is forward and D is right, for both players;
* a clock next to the score shows the time left, so a frame says when the round will end.

    python -m tools.agent.collect --out-dir data/train --shards 40 --shard 0
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from wm.data.actions import keys_to_wasd
from wm.env.arena import DROP_SPEED_MAX_FRAC, DROP_SPEED_MIN_FRAC, ArenaConfig, ArenaOracle, load_arena_config
from wm.env.batch_match import HOLD, KEYS, MAX_DELAY, STYLES, BatchMatch
from wm.env.render_iso import BACKGROUND_COLOR, render_iso
from wm.env.render_match import countdown_frames_raw, draw_ramp_iso, drop_preroll_frames, panel_frame
from wm.policies.style_policy import StylePolicy
from wm.utils import merge_config

# None of these is near the puck or mallet colours that tools/evaluation/evaluate_wm.py looks for.
TIMER_COLOR, RING_BACK, HEADER_COLOR = (226, 234, 248), (52, 58, 80), (22, 25, 34)


def _with_ramp_iso(frame: np.ndarray, cfg: ArenaConfig, agent_idx: int, puck_y) -> np.ndarray:
    """Draw the ramp the puck drops from on an already-rendered iso frame. It shrinks to nothing once the
    puck is about its own radius into the field, so most of a game doesn't show it."""
    im = Image.fromarray(frame, "RGB")
    dd = ImageDraw.Draw(im, "RGBA")
    draw_ramp_iso(dd, cfg, agent_idx, cfg.frame_size, puck_y)
    return np.array(im, dtype=np.uint8)


def intro_frames(oracle, cfg: ArenaConfig,
                  countdown: bool = True) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """The puck's drop down the ramp at the start of a round, from both players' iso views, with the
    "3, 2, 1, GO!" countdown in front for the first round of a match. Uses the drop speed and position that
    are already set on `oracle`. Returns (p0_frames, p1_frames). These aren't real steps: the puck's position
    is moved by hand, and the game ignores the keys."""
    speed = oracle.puck.velocity.y  # the drop is straight, vx is 0

    def snap():
        puck_y = oracle.puck.position.y
        return (_with_ramp_iso(render_iso(oracle, agent_idx=0), cfg, 0, puck_y),
                _with_ramp_iso(render_iso(oracle, agent_idx=1), cfg, 1, puck_y))

    ramp = drop_preroll_frames(oracle, snap, speed)
    p0_ramp, p1_ramp = (list(v) for v in zip(*ramp))

    if not countdown:
        return p0_ramp, p1_ramp

    fps = 1.0 / cfg.dt
    p0_count = countdown_frames_raw(p0_ramp[0], cfg, fps)
    p1_count = countdown_frames_raw(p1_ramp[0], cfg, fps)
    return p0_count + p0_ramp, p1_count + p1_ramp


def stamp_frames(frames: np.ndarray, cfg: ArenaConfig, score_before: tuple[int, int],
                  score_after: tuple[int, int], outcome: str, pad_height: int,
                  hold_frames: int) -> np.ndarray:
    """Put the running score (this player's first) in a header above every frame. The last frame is repeated
    `hold_frames` times with the new score and the outcome message. Then pad the bottom with the board's
    background colour up to `pad_height`, because the codec needs a multiple of its 32x downsampling."""
    before_text = f"{score_before[0]}-{score_before[1]}"
    after_text = f"{score_after[0]}-{score_after[1]}"
    banner = {"goal": "P0 SCORES", "conceded": "P1 SCORES"}.get(outcome, "TIME'S UP - DRAW")

    body = np.stack([
        np.array(panel_frame(frames[i], cfg, before_text), dtype=np.uint8)
        for i in range(frames.shape[0])
    ])
    hold_frame = np.array(panel_frame(frames[-1], cfg, after_text, overlay_text=banner),
                           dtype=np.uint8)
    stamped = np.concatenate([body, np.stack([hold_frame] * hold_frames)], axis=0)

    bottom_pad = pad_height - stamped.shape[1]
    if bottom_pad > 0:
        pad_rows = np.full((stamped.shape[0], bottom_pad, stamped.shape[2], 3),
                            BACKGROUND_COLOR, dtype=np.uint8)
        stamped = np.concatenate([stamped, pad_rows], axis=1)
    return stamped


def save_view(frames: np.ndarray, keys: np.ndarray, player: str, outcome: str, path: Path, extra: dict) -> dict:
    frames_t = torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous()
    payload = {"frames": frames_t, "outcome": outcome, "view": "iso", "player": player, **extra,
               "actions": torch.from_numpy(keys), "actions_wasd": torch.from_numpy(keys_to_wasd(keys))}
    torch.save(payload, path)
    return {"file": path.name, "length": frames_t.shape[0] - 1}


class Player:
    """One side of a game: a trained network (or None for an idle player), mixed with random keys."""

    def __init__(self, net, conf: dict | None, side: int, rng, args, random_frac: float):
        self.net, self.side, self.rng, self.args = net, side, rng, args
        lo, hi = args.random_hold
        mean, agent = (lo + hi) / 2, sum(args.hold) / 2
        self.p_random = random_frac * agent / ((1 - random_frac) * mean + random_frac * agent)
        self.key, self.last, self.wait = 0, [0, 0, 0], 0
        styles = (conf or {}).get("styles", {})
        self.style = [float(rng.uniform(*styles.get(s, (-1.0, 1.0)))) for s in STYLES]
        delay = (conf or {}).get("delay", [1, 1])
        self.delay = int(rng.integers(delay[0], delay[1] + 1))

    def act(self, history: list, encoder: BatchMatch, release: bool = False) -> tuple[int, int]:
        """Own-frame key for this frame, none with release. history: [(mallet, mallet, puck) states], newest last."""
        if release and self.key:
            self.wait = 0
        if self.wait == 0:
            if release:
                self.key, self.wait = 0, int(self.rng.integers(self.args.hold[0], self.args.hold[1] + 1))
            elif self.rng.random() < self.p_random:
                self.key, self.wait = int(self.rng.integers(len(KEYS))), int(self.rng.integers(self.args.random_hold[0], self.args.random_hold[1] + 1))
            else:
                self.key = self.decide(history, encoder) if self.net else 0
                self.wait = int(self.rng.integers(self.args.hold[0], self.args.hold[1] + 1))
            self.last = [self.key, *self.last[:2]]
        self.wait -= 1
        return KEYS[self.key]

    def decide(self, history: list, m: BatchMatch) -> int:
        def load(state):
            s = torch.tensor(state, dtype=torch.float32)[None]
            a = m.arena
            a.mallet, a.mallet_v, a.puck, a.puck_v = s[:, :2, :2], s[:, :2, 2:], s[:, 2, :2], s[:, 2, 2:]
        load(history[max(0, len(history) - 1 - self.delay * HOLD)])
        _, opp, puck = m._own()
        m.seen[:] = torch.cat([puck, opp], -1)[:, :, None]
        load(history[-1])
        m.arena.steps[:] = len(history) - 1
        m.last[:], m.delay[:] = torch.tensor(self.last), self.delay
        m.style[:] = torch.tensor(self.style)
        return int(self.net.act(m.obs()[0, self.side]))


@functools.lru_cache(maxsize=None)
def timer_patch(step: int, max_steps: int, seconds: int, height: int) -> np.ndarray:
    """The clock at the right of the score header: a ring that empties clockwise around the whole seconds left.
    Drawn 8x larger and scaled down, for smooth edges."""
    z, width = 8, 30
    im = Image.new("RGB", (width * z, height * z), HEADER_COLOR)
    d = ImageDraw.Draw(im)
    cx, cy, r = 17 * z, 11 * z, 10.5 * z
    box = (cx - r, cy - r, cx + r, cy + r)
    d.ellipse(box, fill=RING_BACK)
    if step < max_steps:
        d.pieslice(box, 360 * step / max_steps - 90, 270, fill=TIMER_COLOR)
    r = 7.8 * z
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=HEADER_COLOR)
    d.text((cx, cy + 0.2 * z), str(seconds), fill=TIMER_COLOR, font=ImageFont.load_default(size=11 * z), anchor="mm", stroke_width=2)
    return np.array(im.resize((width, height), Image.BOX))


def draw_timer(frames: np.ndarray, steps: np.ndarray, cfg: ArenaConfig) -> None:
    """Draw the clock on every frame, in place. steps: how many steps of the round each frame has behind it."""
    header = max(1, round(cfg.frame_size * 11 / 64))  # as in wm.env.render_match.panel_frame
    for f, step in zip(frames, steps.tolist()):
        patch = timer_patch(step, cfg.max_steps, math.ceil((cfg.max_steps - step) * cfg.dt - 1e-6), header)
        f[:header, -patch.shape[1]:] = patch


def release_plan(cfg: ArenaConfig, args, rng) -> np.ndarray:
    """(max_steps, 2) bool: when each player lets go of all keys. People do that, the agents almost never."""
    plan = np.zeros((cfg.max_steps, 2), bool)
    lo, hi = np.log(args.release_secs)
    t = rng.exponential(args.release_every)
    while t < cfg.max_steps * cfg.dt:
        end = t + float(np.exp(rng.uniform(lo, hi)))
        who = slice(None) if rng.random() < args.release_both else int(rng.integers(2))
        plan[round(t / cfg.dt):round(end / cfg.dt), who] = True
        t = end + rng.exponential(args.release_every)
    return plan


def simulate(cfg: ArenaConfig, players: list[Player], encoder: BatchMatch, seed: int, release: np.ndarray | None = None) -> dict:
    """Play one game without drawing it. history has one more entry than keys: the start of the round."""
    o = ArenaOracle(cfg, seed=seed)
    o.puck.position = (cfg.width * 0.5, cfg.puck_radius * 1.3)
    o.puck.velocity = (0.0, float(o.rng.uniform(DROP_SPEED_MIN_FRAC, DROP_SPEED_MAX_FRAC)) * cfg.puck_max_speed)
    state = lambda: [[*b.position, *b.velocity] for b in (*o.mallets, o.puck)]
    history, keys = [state()], []
    while not o.done:
        k = [p.act(history, encoder, release is not None and bool(release[len(keys), i])) for i, p in enumerate(players)]
        o.step([(k[0][0], k[0][1]), (-k[1][0], k[1][1])])  # own frame -> board frame
        history.append(state()); keys.append(k)
    return dict(history=history, keys=keys, outcome=o.outcome, seed=seed)


def render(cfg: ArenaConfig, game: dict, countdown: bool) -> dict:
    """Draw a simulated game from both sides, with the intro in front."""
    o = ArenaOracle(cfg, seed=game["seed"])

    def show(state):
        for b, (x, y, vx, vy) in zip((*o.mallets, o.puck), state):
            b.position, b.velocity = (x, y), (vx, vy)
        return [_with_ramp_iso(render_iso(o, agent_idx=i), cfg, i, o.puck.position.y) for i in (0, 1)]

    history = game["history"]
    show(history[0])
    intro = intro_frames(o, cfg, countdown=countdown)
    n = len(intro[0])
    drawn = [show(state) for state in history]
    return dict(frames=[np.stack([*intro[i], *(d[i] for d in drawn)]) for i in (0, 1)],
                keys=np.concatenate([np.zeros((n, 2, 2)), np.array(game["keys"])]).astype(np.float32),
                states=np.array([history[0]] * n + history, dtype=np.float32),
                steps=np.r_[np.zeros(n, int), np.arange(len(history))], intro=n, outcome=game["outcome"])


def fill_pauses(keys: np.ndarray, intro: int, hold: int, rng) -> np.ndarray:
    """keys (T, 2) of one player -> the same with key presses in the intro and in the pause after the round.

    The game ignores keys there. Recording none made "nobody presses a key" a sure sign of a goal, and the world
    model learned that instead of the puck crossing the line. So the player carries on as during play (a random
    stretch of its own keys), or lets go in 1 of 4 pauses, after up to half a second of its last key."""
    keys, play = keys.copy(), keys[intro:len(keys) - hold]

    def stretch(n: int) -> np.ndarray:
        if rng.random() < 0.25:
            return np.zeros((n, 2), keys.dtype)
        start = int(rng.integers(max(1, len(play) - n + 1)))
        return np.resize(play[start:start + n], (n, 2))
    if intro:
        keys[:intro] = stretch(intro)
    if hold:
        keys[-hold:] = stretch(hold)
        keys[-hold:][:int(rng.integers(hold // 2 + 1))] = play[-1]
    return keys


def pause_rng(name: str):
    """The random numbers for the pauses of one saved view, always the same for the same file name."""
    return np.random.default_rng(list(name.encode()))


def save_game(data: dict, cfg, score: list, after: list, name: str, out: Path, args) -> dict:
    hold = round(args.hold_secs / cfg.dt)
    pad = lambda x: np.concatenate([x, np.repeat(x[-1:], hold, 0)])
    entry = {"outcome": data["outcome"], "intro": data["intro"], "hold": hold}
    for i, player in enumerate(("p0", "p1")):
        flip = slice(None, None, -1 if i else 1)
        frames = stamp_frames(data["frames"][i], cfg, tuple(score[flip]), tuple(after[flip]), data["outcome"], args.pad_height, hold)
        draw_timer(frames, pad(data["steps"]), cfg)
        keys = np.concatenate([data["keys"][:, i], np.zeros((hold, 2), np.float32)])
        keys = fill_pauses(keys, data["intro"], hold, pause_rng(f"{name}_{player}.pt"))
        entry[player] = save_view(frames, keys, player, data["outcome"], out / f"{name}_{player}.pt",
                                  {"states": torch.from_numpy(pad(data["states"])), "intro": data["intro"]})
    return entry


class League:
    def __init__(self, args):
        self.root, self.args, self.nets = Path(args.league), args, {}
        names = sorted(p.parent.name for p in self.root.glob("*/last.pt"))
        self.names = [n for n in names if args.split == "test" or n != args.held_out]
        self.conf = {n: json.loads((self.root / n / "config.json").read_text()) for n in names}

    def net(self, name: str, file: str = "last.pt") -> StylePolicy:
        if (name, file) not in self.nets:
            net = StylePolicy(self.conf[name]["hidden"])
            net.load_state_dict(torch.load(self.root / name / file, map_location="cpu"))
            self.nets[name, file] = net
        return self.nets[name, file]

    def draw(self, kind: str, rng) -> list[dict]:
        """The two players of a match: who, which snapshot, how many random keys. Sides are random."""
        a, b = rng.choice(self.names, 2, replace=False).tolist()
        first, second = dict(name=a, file="last.pt", random=0.0), dict(name=b, file="last.pt", random=0.0)
        if self.args.split == "test" and self.args.held_out in self.names:
            first["name"] = self.args.held_out
        if kind == "uneven":
            lo, hi = self.args.early
            files = [p.name for p in sorted((self.root / b).glob("snap_*.pt")) if lo <= int(p.stem[5:]) <= hi]
            second["file"] = str(rng.choice(files))
        elif kind == "random_keys":
            first["random"] = second["random"] = self.args.random_frac
        elif kind == "passive":
            second = dict(name="idle", file="", random=float(rng.choice([0.0, 0.8])))
        return [first, second] if rng.random() < 0.5 else [second, first]


def collect(args) -> None:
    torch.set_num_threads(1)
    cfg = load_arena_config(args.env, frame_size=args.frame_size)
    out = Path(args.out_dir)
    (out / "matches").mkdir(parents=True, exist_ok=True)
    league, encoder = League(args), BatchMatch(cfg, 1)
    kinds, shares = list(args.mix), np.array(list(args.mix.values()))
    start, path = time.time(), out / f"manifest_{args.shard:04d}.jsonl"
    done = [json.loads(line) for line in open(path)] if path.exists() else []  # carry on after an interrupted run
    todo = len(range(args.shard, args.num_games, args.shards)) - sum(m["num_games"] for m in done)
    match = args.shard + len(done) * args.shards
    with open(path, "a") as manifest:
        while todo > 0:
            rng = np.random.default_rng([args.seed, match])
            torch.manual_seed(int(rng.integers(2 ** 31)))
            kind = str(rng.choice(kinds, p=shares / shares.sum()))
            who, score, games = league.draw(kind, rng), [0, 0], []
            while max(score) < args.win_games and len(games) < min(args.best_of, todo):
                draw = rng.random() < args.draws  # decided up front; games that end the other way are played again
                for tries in range(1, args.max_tries + 1):
                    players = [Player(None if w["name"] == "idle" else league.net(w["name"], w["file"]), league.conf.get(w["name"]),
                                      side, rng, args, w["random"]) for side, w in enumerate(who)]
                    release = release_plan(cfg, args, rng) if args.release_every else None
                    data = simulate(cfg, players, encoder, int(rng.integers(2 ** 31)), release)
                    if (data["outcome"] == "timeout") == draw:
                        break
                after = [score[0] + (data["outcome"] == "goal"), score[1] + (data["outcome"] == "conceded")]
                if args.dry_run:
                    entry = {"outcome": data["outcome"]}
                else:
                    entry = save_game(render(cfg, data, countdown=not games), cfg, score, after,
                                      f"match_{match:05d}_game{len(games) + 1}", out / "matches", args)
                entry |= {"seconds": round(len(data["keys"]) * cfg.dt, 2), "tries": tries}
                games.append({"game": len(games) + 1, **entry, "styles": [p.style for p in players], "delays": [p.delay for p in players]})
                score = after
            manifest.write(json.dumps({"match_id": match, "kind": kind, "players": who, "seed": args.seed,
                                       "final_score": score, "num_games": len(games), "games": games}) + "\n")
            manifest.flush()
            todo -= len(games)
            print(f"match {match} {kind} {who[0]['name']} {score[0]}-{score[1]} {who[1]['name']}  {time.time() - start:.0f}s", flush=True)
            match += args.shards


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="configs/data/collect.yml")
    ap.add_argument("--out-dir", type=str, required=True, help="gets manifest_<shard>.jsonl and matches/")
    ap.add_argument("--split", choices=("train", "test"), default="train", help="test: the held-out agent plays every match")
    ap.add_argument("--dry-run", action="store_true", help="play and write the manifest, but record no frames")
    ap.add_argument("--league", type=str)
    ap.add_argument("--num-games", type=int, help="over all shards; the last match of a shard is cut short to hit this exactly")
    ap.add_argument("--shards", type=int)
    ap.add_argument("--shard", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--release-every", type=float, help="seconds between moments where players let go of all keys")
    raw = ap.parse_args()
    collect(merge_config(raw.config, raw))
