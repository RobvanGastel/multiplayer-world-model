"""Many air-hockey games at once, as torch tensors: ArenaOracle's physics for fast PPO training.

Follows pymunk's step order (move, find contacts, apply forces, solve contacts) for the only contacts
that matter here: puck against mallets, walls and goal posts. Puck spin is left out (friction is 0.004).
ArenaOracle stays the reference that matches are recorded and evaluated in.
"""
from __future__ import annotations

import math

import torch

from wm.env.arena import DROP_SPEED_MAX_FRAC, DROP_SPEED_MIN_FRAC, ArenaConfig, wall_segments

PENETRATION_SLOP = 0.1
PENETRATION_BIAS = 0.9 ** 60  # share of an overlap left after one second (Chipmunk's defaults)
SOLVER_ITERATIONS = 4

RUNNING, GOAL, CONCEDED, TIMEOUT = 0, 1, 2, 3  # outcomes, from mallet 0's side


class BatchArena:
    def __init__(self, cfg: ArenaConfig, n: int, device="cpu"):
        assert cfg.n_mallets == 2 and not cfg.hidden_field and not cfg.mallet_spin and cfg.goal_full_cross
        self.cfg, self.n, self.device = cfg, n, torch.device(device)
        w, h = cfg.width, cfg.height
        walls = wall_segments(cfg)
        k = len(walls)
        seg = torch.tensor(walls, dtype=torch.float32, device=self.device)
        self.seg_a, self.seg_d = seg[:, 0], seg[:, 1] - seg[:, 0]
        self.seg_len2 = (self.seg_d ** 2).sum(-1)
        # contacts: 2 mallets, then the walls (top and bottom first)
        mp, mm = cfg.puck_mass, cfg.mallet_mass
        self.radii = torch.tensor([cfg.puck_radius + cfg.mallet_radius] * 2
                                  + [cfg.puck_radius + cfg.wall_thickness / 2] * k, device=self.device)
        self.bounce = torch.tensor([cfg.puck_elasticity * cfg.mallet_elasticity] * 2
                                   + [cfg.puck_elasticity * cfg.wall_elasticity] * k, device=self.device)
        self.m_eff = torch.tensor([mp * mm / (mp + mm)] * 2 + [mp] * k, device=self.device)
        r = cfg.mallet_radius
        self.lo = torch.tensor([[r, r], [w / 2 + r, r]], device=self.device)
        self.hi = torch.tensor([[w / 2 - r, h - r], [w - r, h - r]], device=self.device)
        self.start = torch.tensor([[w * 0.2, h * 0.5], [w * 0.82, h * 0.5]], device=self.device)

        self.mallet = torch.zeros(n, 2, 2, device=self.device)
        self.mallet_v = torch.zeros(n, 2, 2, device=self.device)
        self.puck = torch.zeros(n, 2, device=self.device)
        self.puck_v = torch.zeros(n, 2, device=self.device)
        self.mallet_a = torch.zeros(n, 2, 2, device=self.device)
        self.puck_a = torch.zeros(n, 2, device=self.device)
        self.steps = torch.zeros(n, dtype=torch.long, device=self.device)
        self.outcome = torch.zeros(n, dtype=torch.long, device=self.device)
        self.hit = torch.zeros(n, 2, dtype=torch.bool, device=self.device)  # mallet touched the puck, last step
        self.wall_hit = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.reset(torch.ones(n, dtype=torch.bool, device=self.device))

    def reset(self, mask: torch.Tensor):
        """Start a new round, with a random centre-line drop, in the games where `mask` is set."""
        cfg, m2, m3 = self.cfg, mask[:, None], mask[:, None, None]
        frac = DROP_SPEED_MIN_FRAC + (DROP_SPEED_MAX_FRAC - DROP_SPEED_MIN_FRAC) * torch.rand(self.n, device=self.device)
        drop_p = torch.tensor([cfg.width * 0.5, cfg.puck_radius * 1.3], device=self.device)
        drop_v = torch.stack([torch.zeros_like(frac), frac * cfg.puck_max_speed], -1)
        self.mallet = torch.where(m3, self.start, self.mallet)
        self.mallet_v = self.mallet_v.masked_fill(m3, 0.0)
        self.mallet_a = self.mallet_a.masked_fill(m3, 0.0)
        self.puck = torch.where(m2, drop_p, self.puck)
        self.puck_v = torch.where(m2, drop_v, self.puck_v)
        self.puck_a = self.puck_a.masked_fill(m2, 0.0)
        self.steps = self.steps.masked_fill(mask, 0)
        self.outcome = self.outcome.masked_fill(mask, RUNNING)

    def _contacts(self):
        """Unit normals pointing to the puck (n, contacts, 2) and overlaps (n, contacts), > 0 when touching."""
        rel = self.puck[:, None] - self.seg_a
        t = ((rel * self.seg_d).sum(-1) / self.seg_len2).clamp(0, 1)
        d = torch.cat([self.puck[:, None] - self.mallet, rel - t[..., None] * self.seg_d], 1)
        dist = d.norm(dim=-1).clamp_min(1e-6)
        return d / dist[..., None], self.radii - dist

    def _clamp_speed(self, v, top):
        return v * (top / v.norm(dim=-1, keepdim=True).clamp_min(1e-6)).clamp_max(1.0)

    def step(self, actions: torch.Tensor):
        """One 1/60 s step. actions: (n, 2, 2) thrust in [-1, 1]. Finished games stay frozen."""
        cfg, live = self.cfg, self.outcome == RUNNING
        before = self.mallet, self.mallet_v, self.puck, self.puck_v
        h = cfg.dt / cfg.substeps
        damping = (1.0 - cfg.linear_damping) ** h
        drag = math.exp(-cfg.mallet_drag * h)
        push_out = 1.0 - PENETRATION_BIAS ** h
        mp, mm = cfg.puck_mass, cfg.mallet_mass
        accel = actions.clamp(-1, 1) * cfg.thrust / mm
        self.hit, self.wall_hit = torch.zeros_like(self.hit), torch.zeros_like(self.wall_hit)

        for _ in range(cfg.substeps):
            self.mallet = self.mallet + self.mallet_v * h
            self.puck = self.puck + self.puck_v * h
            normal, overlap = self._contacts()
            # Each goal post joins an end wall (contacts 4-7) and a goal side wall (8-11). Contacts are solved
            # together, so both would bounce the puck twice: keep the deeper one.
            post = overlap[:, 4:8] >= overlap[:, 8:12]
            touching = (overlap > 0) & torch.cat([torch.ones_like(post), post, ~post], 1)

            def approach():  # puck velocity along each normal, relative to what it touches
                rel_v = torch.cat([self.puck_v[:, None] - self.mallet_v,
                                   self.puck_v[:, None].expand(-1, len(self.seg_a), -1)], 1)
                return (rel_v * normal).sum(-1)

            target = -self.bounce * approach().clamp_max(0.0)
            self.mallet_v = self.mallet_v * damping + accel * h
            self.puck_v = self.puck_v * damping
            total = torch.zeros_like(overlap)
            for _ in range(SOLVER_ITERATIONS):
                for part in (slice(0, 2), slice(2, None)):
                    j = (target - approach())[:, part] * self.m_eff[part]
                    new = torch.where(touching[:, part], (total[:, part] + j).clamp_min(0.0), 0.0)
                    delta = (new - total[:, part])[..., None] * normal[:, part]
                    total = torch.cat([new, total[:, 2:]] if part.start == 0 else [total[:, :2], new], 1)
                    self.puck_v = self.puck_v + delta.sum(1) / mp
                    if part.start == 0:
                        self.mallet_v = self.mallet_v - delta / mm
            shift = (push_out * (overlap - PENETRATION_SLOP).clamp_min(0.0))[..., None] * normal
            self.puck = self.puck + shift[:, :2].sum(1) * mm / (mp + mm) + shift[:, 2:].sum(1)
            self.mallet = self.mallet - shift[:, :2] * mp / (mp + mm)
            self.hit = self.hit | touching[:, :2]
            self.wall_hit = self.wall_hit | touching[:, 2:4].any(1)

            self.mallet_v = self._clamp_speed(self.mallet_v * drag, cfg.mallet_max_speed)
            self.puck_v = self._clamp_speed(self.puck_v, cfg.puck_max_speed)
            low, high = self.mallet < self.lo, self.mallet > self.hi
            self.mallet = torch.maximum(torch.minimum(self.mallet, self.hi), self.lo)
            self.mallet_v = torch.where(low, self.mallet_v.clamp_min(0.0), self.mallet_v)
            self.mallet_v = torch.where(high, self.mallet_v.clamp_max(0.0), self.mallet_v)

        m2, m3 = live[:, None], live[:, None, None]
        self.mallet, self.mallet_v = torch.where(m3, self.mallet, before[0]), torch.where(m3, self.mallet_v, before[1])
        self.puck, self.puck_v = torch.where(m2, self.puck, before[2]), torch.where(m2, self.puck_v, before[3])
        self.mallet_a = (self.mallet_v - before[1]) / cfg.dt
        self.puck_a = (self.puck_v - before[3]) / cfg.dt
        self.hit, self.wall_hit = self.hit & m2, self.wall_hit & live
        self.steps = self.steps + live

        right = self.puck[:, 0] - cfg.puck_radius >= cfg.width
        left = self.puck[:, 0] + cfg.puck_radius <= 0.0
        out = torch.where(right, GOAL, torch.where(left, CONCEDED, torch.where(
            self.steps >= cfg.max_steps, TIMEOUT, RUNNING)))
        self.outcome = torch.where(live, out, self.outcome)
        return self.outcome
