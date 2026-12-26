"""Actor-critic for the agents: BatchMatch observation (with style and reaction delay) -> W/A/S/D."""
from __future__ import annotations

import torch
import torch.nn as nn

from wm.env.batch_match import KEYS, OBS_DIM


def _mlp(out: int, hidden: int, last_gain: float) -> nn.Sequential:
    layers = [nn.Linear(OBS_DIM, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, out)]
    for layer, gain in zip(layers[::2], (2 ** 0.5, 2 ** 0.5, last_gain)):
        nn.init.orthogonal_(layer.weight, gain)
        nn.init.zeros_(layer.bias)
    return nn.Sequential(*layers)


class StylePolicy(nn.Module):
    def __init__(self, hidden: int = 256):
        super().__init__()
        self.actor = _mlp(len(KEYS), hidden, 0.01)
        self.critic = _mlp(1, hidden, 1.0)

    def dist(self, obs) -> torch.distributions.Categorical:
        return torch.distributions.Categorical(logits=self.actor(obs), validate_args=False)

    @torch.no_grad()
    def act(self, obs) -> torch.Tensor:
        return self.dist(obs).sample()
