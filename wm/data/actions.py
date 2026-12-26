"""The keys as the world model sees them."""
from __future__ import annotations

import numpy as np


def keys_to_wasd(keys: np.ndarray) -> np.ndarray:
    """(T, 2) own-frame keys (forward, right), each -1/0/1 -> (T, 4) W/A/S/D as the player sees the screen:
    W is forward, D is right."""
    forward, right = keys[:, 0], keys[:, 1]
    return np.stack([forward > 0, right < 0, forward < 0, right > 0], axis=-1).astype(np.int8)
