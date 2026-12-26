"""Rank agents by playing them against each other, and measure how differently they play.

* tournament: every pair plays both sides in BatchArena, with styles and reaction times from each agent's
  own training ranges. A draw counts as half a win.
* behaviour: key changes, position, shot types and pace per agent, and what each style setting changes.
* check in the reference game: the best agents against the scripted bot in ArenaOracle (pymunk), one game
  at a time, to confirm that the ranking carries over to the simulator matches are recorded in.

    python -m tools.agent.eval_league --league runs/league
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from wm.env.arena import ArenaOracle, load_arena_config
from wm.env.batch_match import HOLD, MAX_DELAY, STYLES, BatchMatch, ScriptedBot
from wm.policies.style_policy import StylePolicy

FULL = [(-1.0, 1.0)] * len(STYLES)


def load_agents(league: Path, dev) -> dict:
    agents = {}
    for path in sorted(league.glob("*/last.pt")):
        conf = json.loads((path.parent / "config.json").read_text())
        net = StylePolicy(conf["hidden"]).to(dev)
        net.load_state_dict(torch.load(path, map_location=dev))
        style = [tuple(conf["styles"].get(s, (-1.0, 1.0))) for s in STYLES]
        agents[path.parent.name] = (net.act, style, tuple(conf["delay"]))
    return agents


def play(cfg, pairs: list, n: int, dev) -> list[dict]:
    """One full round in each of n games per (left, right) pair, all pairs in one batch.
    Returns both sides' results and behaviour for every pair."""
    match = BatchMatch(cfg, n * len(pairs), dev)
    rows = [slice(i * n, (i + 1) * n) for i in range(len(pairs))]
    for r, pair in zip(rows, pairs):
        for side, (_, style, delay) in enumerate(pair):
            match.limit(r, side, style, delay)
    match.reset(torch.ones(match.n, dtype=torch.bool, device=dev))
    live = torch.ones(match.n, dtype=torch.bool, device=dev)
    keys = ("won", "changed", "x", "hits", "banked", "corner")
    sums = {k: torch.zeros(match.n, 2, device=dev) for k in keys}
    steps, speed = torch.zeros(match.n, device=dev), torch.zeros(match.n, device=dev)
    for _ in range(cfg.max_steps // HOLD + 1):
        obs = match.obs()
        action = torch.stack([torch.cat([pair[side][0](obs[r, side]) for r, pair in zip(rows, pairs)])
                              for side in (0, 1)], 1)
        _, done, info = match.step(action)
        info["banked"] = info["won"] & info["banked"][:, None]
        for k in keys:
            sums[k] += info[k].float() * live[:, None]
        steps += live; speed += info["puck_speed"] * live
        live = live & ~done
    out = []
    for r in rows:
        t = {k: v[r].sum(0) for k, v in sums.items()}
        total = steps[r].sum()
        out.append(dict(won=(t["won"] / n).tolist(), seconds=(total / 10 / n).item(),
                        puck_speed=(speed[r].sum() / total).item(), keys_per_s=(t["changed"] / total * 10).tolist(),
                        forward=(t["x"] / total).tolist(), corner=(t["corner"] / total).tolist(), hits_per_s=(t["hits"] / total * 10).tolist(),
                        banked=(t["banked"] / t["won"].clamp_min(1)).tolist()))
    return out


def reference_game(cfg, agent, n: int) -> tuple[float, float]:
    """The agent (left) against the scripted bot in ArenaOracle, with BatchMatch only as observation encoder."""
    match, bot = BatchMatch(cfg, n), ScriptedBot(cfg)
    match.limit(slice(None), 0, *agent[1:]); match.reset(torch.ones(n, dtype=torch.bool))
    a = match.arena
    games = [ArenaOracle(cfg, seed=i) for i in range(n)]
    for o, v in zip(games, a.puck_v.tolist()):
        o.puck.position, o.puck.velocity = (cfg.width * 0.5, cfg.puck_radius * 1.3), tuple(v)
    while not all(o.done for o in games):
        obs = match.obs()
        action = torch.stack([agent[0](obs[:, 0]), bot(obs[:, 1])], 1)
        thrust = (match.keys[action] * match.flip).tolist()
        for o, t in zip(games, thrust):
            for _ in range(HOLD):
                if not o.done:
                    o.step(t)
        s = torch.tensor([[[*b.position, *b.velocity] for b in (*o.mallets, o.puck)] for o in games], dtype=torch.float32)
        a.mallet, a.mallet_v, a.puck, a.puck_v = s[:, :2, :2], s[:, :2, 2:], s[:, 2, :2], s[:, 2, 2:]
        a.steps = torch.tensor([o.steps for o in games])
        match.last = torch.cat([action[..., None], match.last[..., :2]], -1)
        _, opp, puck = match._own()
        match.seen = torch.cat([torch.cat([puck, opp], -1)[:, :, None], match.seen[:, :, :-1]], 2)
    out = [o.outcome for o in games]
    return out.count("goal") / n, out.count("conceded") / n


@torch.no_grad()
def main(args):
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_arena_config(args.env)
    agents = load_agents(Path(args.league), dev)
    agents["scripted"] = (ScriptedBot(cfg), FULL, (1, 2))
    names = list(agents)
    points = {a: {} for a in names}
    traits = {a: [] for a in names}
    pairs = [(a, b) for a in names for b in names if a != b]
    results = dict(zip(pairs, play(cfg, [(agents[a], agents[b]) for a, b in pairs], args.games, dev)))
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            r1, r2 = results[a, b], results[b, a]
            points[a][b] = 0.5 + (r1["won"][0] - r1["won"][1] + r2["won"][1] - r2["won"][0]) / 4
            points[b][a] = 1 - points[a][b]
            for name, r, side in ((a, r1, 0), (b, r1, 1), (b, r2, 0), (a, r2, 1)):
                traits[name].append([r["keys_per_s"][side], r["forward"][side], r["hits_per_s"][side], r["banked"][side], r["corner"][side],
                                     1 - sum(r["won"]), r["seconds"], r["puck_speed"]])
    rank = sorted(names, key=lambda a: -sum(points[a].values()))
    print(f"score in % (a draw is half a win), {2 * args.games} games per pair, both sides played")
    print(f"{'':15s}{'mean':>6s} " + "".join(f"{b[:9]:>10s}" for b in rank))
    for a in rank:
        print(f"{a:15s}{100 * sum(points[a].values()) / (len(names) - 1):6.1f} "
              + "".join(f"{'-' if a == b else format(100 * points[a][b], '.1f'):>10s}" for b in rank))
    print(f"\n{'':15s}{'keys/s':>8s}{'forward':>9s}{'hits/s':>8s}{'banked':>8s}{'corner':>8s}{'draws':>8s}{'round s':>9s}{'puck speed':>12s}")
    for a in rank:
        m = torch.tensor(traits[a]).mean(0).tolist()
        print(f"{a:15s}{m[0]:8.1f}{m[1]:9.2f}{m[2]:8.2f}{m[3]:8.0%}{m[4]:8.0%}{m[5]:8.0%}{m[6]:9.1f}{m[7]:12.0f}")

    base = next(a for a in rank if a.startswith("generalist"))
    print(f"\nwhat each style does to {base} (against scripted, other styles at 0)")
    settings = [(i, v) for i in range(len(STYLES)) for v in (-1.0, 1.0)]
    styled = [[(v, v) if j == i else (0.0, 0.0) for j in range(len(STYLES))] for i, v in settings]
    for (i, v), r in zip(settings, play(cfg, [((agents[base][0], style, (2, 2)), agents["scripted"]) for style in styled],
                                        args.games, dev)):
        print(f"  {STYLES[i]:6s}{v:+.0f}  won {r['won'][0]:4.0%}  lost {r['won'][1]:4.0%}  keys/s {r['keys_per_s'][0]:4.1f}"
              f"  forward {r['forward'][0]:.2f}  banked {r['banked'][0]:4.0%}  puck speed {r['puck_speed']:4.0f}")

    print(f"\nagainst scripted in ArenaOracle (pymunk), {args.reference_games} games, and in BatchArena")
    cpu = load_agents(Path(args.league), torch.device("cpu"))
    for a in [a for a in rank if a != "scripted"][:3]:
        won, lost = reference_game(cfg, cpu[a], args.reference_games)
        r = play(cfg, [(agents[a], (ScriptedBot(cfg), FULL, (1, MAX_DELAY)))], args.games, dev)[0]
        print(f"  {a:15s} ArenaOracle won {won:.0%} lost {lost:.0%}   BatchArena won {r['won'][0]:.0%} lost {r['won'][1]:.0%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--league", type=str, default="runs/league")
    ap.add_argument("--env", type=str, default="configs/env/arena.yml")
    ap.add_argument("--games", type=int, default=2048)
    ap.add_argument("--reference-games", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args())
