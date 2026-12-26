"""Head-to-head matches in BatchArena with human limits, for training the agents.

Limits, so that the agents play with what a person at a keyboard has:
* keys: one of the 9 W/A/S/D directions, held for HOLD steps (at most 10 key changes per second);
* reaction: the puck and the opponent are seen `delay` decisions late (100 ms each).

Variety: every player gets a style vector per round. It scales small extra rewards and is part of the
observation, so one network learns the whole range and a style can be picked at play time.
Both players see the board from their own side: their goal at x = 0, attacking towards +x.
"""
from __future__ import annotations

import torch

from wm.env.arena import ArenaConfig
from wm.env.batch_arena import CONCEDED, GOAL, RUNNING, TIMEOUT, BatchArena

HOLD = 6            # physics steps per decision (10 decisions per second)
MAX_DELAY = 3       # decisions
KEYS = [(ax, ay) for ax in (0, 1, -1) for ay in (0, 1, -1)]  # own-frame directions, 0 = no key
STYLES = ("press", "calm")
# press: wait forward (+1) or back (-1).  calm: few key changes (+1) or many (-1).
# Styles for hard shots and for bank shots were tried too, and did not change how the agents play.
STYLE_REWARD = dict(press=0.015, calm=0.003)  # at style +1, in units of one goal
# Cost per decision of leaving the line between the puck and the own goal while the puck is in the other half.
# Without it the agents wait in a corner, where one held key keeps them still and no key change is paid.
GUARD_COST = 0.03
SHOT_REWARD = 0.04  # for a first touch that sends the puck forward at top speed
OBS_DIM = 4 + 4 + 2 + 4 + 6 + 1 + 1 + len(STYLES)


class BatchMatch:
    def __init__(self, cfg: ArenaConfig, n: int, device="cpu", style_reward: dict | None = None):
        self.cfg, self.n = cfg, n
        self.weight = {**STYLE_REWARD, "guard": GUARD_COST, **(style_reward or {})}
        self.arena = BatchArena(cfg, n, device)
        self.device = d = self.arena.device
        self.keys = torch.tensor(KEYS, dtype=torch.float32, device=d)
        self.flip = torch.tensor([[1.0, 1.0], [-1.0, 1.0]], device=d)  # own frame <-> board frame, per side
        self.style = torch.zeros(n, 2, len(STYLES), device=d)
        self.delay = torch.ones(n, 2, dtype=torch.long, device=d)
        self.style_lo, self.style_hi = -torch.ones_like(self.style), torch.ones_like(self.style)
        self.delay_lo, self.delay_hi = torch.ones_like(self.delay), torch.full_like(self.delay, MAX_DELAY)
        self.last = torch.zeros(n, 2, 3, dtype=torch.long, device=d)       # last three key choices
        self.seen = torch.zeros(n, 2, MAX_DELAY + 1, 8, device=d)          # puck and opponent, newest first
        self.toucher = torch.full((n,), -1, device=d)                      # side that last hit the puck
        self.banked = torch.zeros(n, dtype=torch.bool, device=d)           # side wall since that hit
        self.reset(torch.ones(n, dtype=torch.bool, device=d))

    def limit(self, rows: slice, side: int, style: list, delay: tuple[int, int]):
        """Ranges that styles and reaction delays are drawn from: style = [(lo, hi)] per STYLES entry."""
        s = torch.tensor(style, dtype=torch.float32, device=self.device)
        self.style_lo[rows, side], self.style_hi[rows, side] = s[:, 0], s[:, 1]
        self.delay_lo[rows, side], self.delay_hi[rows, side] = delay

    def _own(self):
        """(n, 2, 4) each: own mallet, opponent, puck as [x, y, vx, vy] in units of the board and top speeds."""
        a, c = self.arena, self.cfg
        half = torch.tensor([c.width / 2, c.height / 2], device=self.device)
        m = torch.cat([(a.mallet - half) / half * self.flip, a.mallet_v / c.mallet_max_speed * self.flip], -1)
        opp = torch.cat([(a.mallet.flip(1) - half) / half * self.flip,
                         a.mallet_v.flip(1) / c.mallet_max_speed * self.flip], -1)
        puck = torch.cat([((a.puck - half) / half)[:, None] * self.flip,
                          (a.puck_v / c.puck_max_speed)[:, None] * self.flip], -1)
        return m, opp, puck

    def _corner(self, slack: float = 10.0):
        """(n, 2): is the mallet resting in one of the four corners of its own half?"""
        c, m = self.cfg, self.arena.mallet
        r = c.mallet_radius + slack
        x = torch.minimum(m[..., 0], (m[..., 0] - c.width / 2).abs()).minimum(c.width - m[..., 0])
        return (x < r) & (torch.minimum(m[..., 1], c.height - m[..., 1]) < r)

    def reset(self, mask: torch.Tensor):
        self.arena.reset(mask)
        m2, m3 = mask[:, None], mask[:, None, None]
        u = torch.rand_like(self.style)
        self.style = torch.where(m3, self.style_lo + u * (self.style_hi - self.style_lo), self.style)
        span = (self.delay_hi - self.delay_lo + 1).float()
        self.delay = torch.where(m2, self.delay_lo + (torch.rand_like(span) * span).long(), self.delay)
        self.last = self.last.masked_fill(m3, 0)
        self.toucher = self.toucher.masked_fill(mask, -1)
        self.banked = self.banked & ~mask
        _, opp, puck = self._own()
        self.seen = torch.where(mask[:, None, None, None], torch.cat([puck, opp], -1)[:, :, None], self.seen)

    def obs(self) -> torch.Tensor:
        me, _, _ = self._own()
        seen = self.seen.gather(2, self.delay[..., None, None].expand(-1, -1, 1, 8))[:, :, 0]
        left = 1.0 - self.arena.steps.float() / self.cfg.max_steps
        return torch.cat([me, seen[..., :4], seen[..., :2] - me[..., :2], seen[..., 4:],
                          self.keys[self.last].flatten(-2), left[:, None, None].expand(-1, 2, 1),
                          (self.delay.float() / MAX_DELAY)[..., None], self.style], -1)

    def step(self, action: torch.Tensor):
        """action: (n, 2) indices into KEYS. Returns (reward (n, 2), done, info). Call reset(done) next."""
        a, c = self.arena, self.cfg
        press, calm = (self.weight[s] * self.style[..., i] for i, s in enumerate(STYLES))
        changed = action != self.last[..., 0]
        self.last = torch.cat([action[..., None], self.last[..., :2]], -1)
        thrust = self.keys[action] * self.flip
        reward = -(0.001 + self.weight["calm"] + calm) * changed
        hits = torch.zeros(self.n, 2, device=self.device)
        for _ in range(HOLD):
            a.step(thrust)
            # Only the first touch counts, so that dribbling against a wall earns nothing.
            hit = a.hit & (self.toucher[:, None] != torch.arange(2, device=self.device))
            forward = (a.puck_v[:, :1] * self.flip[:, 0]).clamp_min(0.0) / c.puck_max_speed
            reward = reward + SHOT_REWARD * forward * hit
            hits += hit
            self.banked = (self.banked | a.wall_hit) & ~a.hit.any(1)
            self.toucher = torch.where(a.hit[:, 0], 0, torch.where(a.hit[:, 1], 1, self.toucher))
        out = a.outcome
        done = out != RUNNING
        me, opp, puck = self._own()
        # Where to wait while the puck is in the other half; with the puck on its own side a player is free to
        # play it. The distance is to the front or back edge of the own half, so this is never positive: a bonus
        # for standing in the right place would pay for running out the clock.
        away = (puck[..., 0] > 0) & ~done[:, None]
        edge = c.mallet_radius / (c.width / 2)
        reward = reward + press * (me[..., 0] - torch.where(press > 0, -edge, edge - 1)) * away
        line = puck[..., 1] * (me[..., 0] + 1) / (puck[..., 0] + 1).clamp_min(1.0)
        off = (me[..., 1] - line).abs().clamp_max(1.0)
        reward = reward - self.weight["guard"] * off ** 2 * away
        won = torch.stack([out == GOAL, out == CONCEDED], 1)
        reward = reward + won.float() - won.flip(1).float() - (out == TIMEOUT)[:, None].float()
        self.seen = torch.cat([torch.cat([puck, opp], -1)[:, :, None], self.seen[:, :, :-1]], 2)
        return reward, done, dict(won=won, timeout=out == TIMEOUT, banked=self.banked, changed=changed,
                                  hits=hits, x=(me[..., 0] + 1) / 2,
                                  corner=self._corner(), puck_speed=a.puck_v.norm(dim=-1), steps=a.steps)


class ScriptedBot:
    """A simple scripted opponent, playing from BatchMatch observations."""

    def __init__(self, cfg: ArenaConfig, slop: float = 0.15):
        self.cfg, self.slop = cfg, slop

    def __call__(self, obs: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        half = torch.tensor([c.width / 2, c.height / 2], device=obs.device)
        b, bv = (obs[:, 0:2] + 1) * half, obs[:, 2:4] * c.mallet_max_speed
        p, pv = (obs[:, 4:6] + 1) * half, obs[:, 6:8] * c.puck_max_speed
        reach = c.puck_radius + c.mallet_radius
        noise = (torch.rand(len(obs), device=obs.device) - 0.5) * self.slop * c.height

        goal = torch.stack([c.width - p[:, 0], c.height / 2 + 2 * noise - p[:, 1]], -1)
        goal = goal / goal.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        behind = p - goal * reach
        ready = (behind - b).norm(dim=-1, keepdim=True) < 1.2 * c.mallet_radius
        attack = torch.where(ready, p + goal * 60, behind)

        line = c.width * 0.16
        t = ((line - p[:, 0]) / pv[:, 0].clamp_max(-1e-3)).clamp(0, 1.5)
        y = torch.remainder(p[:, 1] + pv[:, 1] * t, 2 * c.height)
        y = torch.where(y > c.height, 2 * c.height - y, y)
        y = torch.where(pv[:, 0] < -0.06 * c.puck_max_speed, y, p[:, 1]).clamp(c.height * 0.25, c.height * 0.75) + noise
        x = torch.where(p[:, 0] < b[:, 0], c.mallet_radius, line)
        go = (p[:, 0] < 0.55 * c.width) & (pv[:, 0] < 0.125 * c.puck_max_speed) & (p[:, 0] > b[:, 0] - 0.3 * reach)
        target = torch.where(go[:, None], attack, torch.stack([x, y], -1))

        d = target - (b + bv / (c.mallet_drag + 4))
        small = (d.abs() < 8) | (d.abs() < 0.38 * d.abs().flip(-1))
        key = torch.where(small, 0, torch.where(d > 0, 1, 2))
        return key[:, 0] * 3 + key[:, 1]
