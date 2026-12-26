"""Train one agent with PPO against itself, its past, the scripted bot and the rest of the league.

Every run writes snapshots to <league>/<name>/ and now and then plays against the other runs' snapshots, so
runs started in parallel improve against each other without talking directly.

    python -m tools.agent.train_league --name generalist_s0 --league runs/league
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn as nn

from wm.env.arena import load_arena_config
from wm.env.batch_match import GUARD_COST, SHOT_REWARD, STYLE_REWARD, STYLES, BatchMatch, ScriptedBot
from wm.policies.style_policy import StylePolicy
from wm.utils import merge_config

GROUPS = 8  # games are split in 8 equal groups: 2 against the current self, 1 scripted, 5 from the pool


def save(path: Path, state: dict):
    """Write then rename, so another run never loads a half-written snapshot."""
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.rename(path)


class Pool:
    """Past snapshots of all runs in the league, drawn more often the more they beat this run."""

    def __init__(self, league: Path):
        self.league, self.score = league, {}  # path -> running score of this run against it, 0..1

    def draw(self, k: int) -> list[Path]:
        paths = sorted(self.league.glob("*/snap_*.pt"))
        if not paths:
            return [None] * k
        weights = [(1.0 - self.score.get(p, 0.5)) ** 2 + 0.05 for p in paths]
        return random.choices(paths, weights, k=k)

    def update(self, path: Path, won: float, lost: float, games: float):
        if games:
            old = self.score.get(path, 0.5)
            self.score[path] = old + 0.3 * ((won + 0.5 * (games - won - lost)) / games - old)


def train(args):
    random.seed(args.seed); torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_arena_config(args.env)
    out = Path(args.league) / args.name
    out.mkdir(parents=True, exist_ok=True)
    style = [tuple(args.styles.get(s, (-1.0, 1.0))) for s in STYLES]
    (out / "config.json").write_text(json.dumps({**vars(args), "arena": Path(args.env).read_text(),
                                                 "rewards": {**STYLE_REWARD, "guard": GUARD_COST, "shot": SHOT_REWARD, **args.style_reward}}, indent=1))

    n, T, size = args.num_games, args.rollout, args.num_games // GROUPS
    rows = [slice(g * size, (g + 1) * size) for g in range(GROUPS)]
    n_self = 2 * size
    match = BatchMatch(cfg, n, dev, args.style_reward)
    match.limit(slice(None), 0, style, tuple(args.delay))
    match.limit(slice(0, n_self), 1, style, tuple(args.delay))
    match.reset(torch.ones(n, dtype=torch.bool, device=dev))
    net, bot, pool = StylePolicy(args.hidden).to(dev), ScriptedBot(cfg), Pool(Path(args.league))
    if args.init:  # continue from a finished league; its agents are also the first rivals in the pool
        net.load_state_dict(torch.load(Path(args.init) / args.name / "last.pt", map_location=dev))
        save(out / "snap_00000.pt", net.state_dict())
    rivals = [StylePolicy(args.hidden).to(dev) for _ in range(5)]
    opt = torch.optim.Adam(net.parameters(), lr=args.learning_rate, eps=1e-5)

    def mine(x):  # this run's players: side 0 everywhere, and side 1 in the games against itself
        return torch.cat([x[:, 0], x[:n_self, 1]])

    log, start = open(out / "log.jsonl", "a"), time.time()
    done = torch.zeros(n, dtype=torch.bool, device=dev)
    for it in range(1, args.iterations + 1):
        opt.param_groups[0]["lr"] = args.learning_rate * max(0.05, 1 - (it - 1) / args.iterations)
        drawn = pool.draw(5)
        for rival, path in zip(rivals, drawn):
            rival.load_state_dict(torch.load(path, map_location=dev) if path else net.state_dict())

        buf = {k: [] for k in ("obs", "act", "logp", "val", "rew", "done")}
        tally = torch.zeros(GROUPS, 3, device=dev)  # won, lost, games
        stats = torch.zeros(4, device=dev)  # key changes, forward position, banked goals, goals
        for _ in range(T):
            with torch.no_grad():
                obs = match.obs()
                own = mine(obs)
                dist, val = net.dist(own), net.critic(own)[:, 0]
                act = dist.sample()
                rival_act = torch.cat([act[n:], bot(obs[rows[2], 1])]
                                      + [r.act(obs[rows[3 + i], 1]) for i, r in enumerate(rivals)])
                rew, done, info = match.step(torch.stack([act[:n], rival_act], 1))
                match.reset(done)
            for k, v in dict(obs=own, act=act, logp=dist.log_prob(act), val=val, rew=mine(rew),
                             done=torch.cat([done, done[:n_self]])).items():
                buf[k].append(v)
            tally += torch.stack([info["won"][:, 0], info["won"][:, 1], done], -1).float().view(GROUPS, size, 3).sum(1)
            goals = info["won"][:, 0]
            stats += torch.stack([info["changed"][:, 0].float().mean() / T, info["x"][:, 0].mean() / T,
                                  (goals & info["banked"]).sum().float(), goals.sum().float()])
        for path, (won, lost, games) in zip(drawn, tally[3:].tolist()):
            if path:
                pool.update(path, won, lost, games)

        b = {k: torch.stack(v) for k, v in buf.items()}
        with torch.no_grad():
            nxt, gae, adv = net.critic(mine(match.obs()))[:, 0], 0.0, torch.zeros_like(b["rew"])
            for t in reversed(range(T)):
                live = 1.0 - b["done"][t].float()
                delta = b["rew"][t] + args.gamma * nxt * live - b["val"][t]
                adv[t] = gae = delta + args.gamma * args.gae_lambda * live * gae
                nxt = b["val"][t]
        ret = (adv + b["val"]).flatten()
        adv = adv.flatten()
        obs, act, logp = b["obs"].flatten(0, 1), b["act"].flatten(), b["logp"].flatten()
        ent_coef = args.ent_coef * (1 - 0.8 * it / args.iterations)
        for _ in range(args.epochs):
            for idx in torch.randperm(len(obs), device=dev).chunk(args.minibatches):
                dist = net.dist(obs[idx])
                ratio = (dist.log_prob(act[idx]) - logp[idx]).exp()
                a = adv[idx]
                a = (a - a.mean()) / (a.std() + 1e-8)
                policy = -torch.min(a * ratio, a * ratio.clamp(1 - args.clip, 1 + args.clip)).mean()
                value = 0.5 * (net.critic(obs[idx])[:, 0] - ret[idx]).pow(2).mean()
                loss = policy + 0.5 * value - ent_coef * dist.entropy().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()

        if it % args.snapshot_every == 0 or it == args.iterations:
            save(out / f"snap_{it:05d}.pt", net.state_dict())
            save(out / "last.pt", net.state_dict())
        if it % 10 == 0 or it == 1:
            t, s = tally.tolist(), stats.tolist()
            total = [sum(g[i] for g in t) for i in range(3)]
            rec = dict(it=it, minutes=round((time.time() - start) / 60, 2),
                       scripted_win=round(t[2][0] / max(t[2][2], 1), 3), scripted_loss=round(t[2][1] / max(t[2][2], 1), 3),
                       pool_win=round(sum(g[0] for g in t[3:]) / max(sum(g[2] for g in t[3:]), 1), 3),
                       draws=round(1 - (total[0] + total[1]) / max(total[2], 1), 3),
                       keys_per_s=round(s[0] * 10, 2), forward=round(s[1], 3), banked=round(s[2] / max(s[3], 1), 3),
                       entropy=round(dist.entropy().mean().item(), 3), value_loss=round(value.item(), 4),
                       explained=round((1 - (ret - b["val"].flatten()).var() / ret.var()).item(), 3))
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="configs/ppo/league.yml")
    ap.add_argument("--name", type=str, required=True, help="a member of the config's `runs`, or any new name")
    ap.add_argument("--league", type=str, help="folder shared by all runs that play each other")
    ap.add_argument("--env", type=str)
    ap.add_argument("--init", type=str, help="league folder to continue from: loads <init>/<name>/last.pt")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--iterations", type=int)
    ap.add_argument("--num-games", type=int)
    args = merge_config(ap.parse_args().config, ap.parse_args())
    runs = vars(args).pop("runs")
    for key, value in (runs.get(args.name) or {}).items():
        if key != "seed" or ap.parse_args().seed is None:
            setattr(args, key, value)
    train(args)
