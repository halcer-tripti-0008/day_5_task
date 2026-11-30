import random

import numpy as np


def random_array(seed: int, *shape: int, scale: float = 1.0) -> np.ndarray:
    """Seeded uniform [0, scale) float64 array (stdlib RNG; see README Limitations)."""
    rng = random.Random(seed)
    size = int(np.prod(shape)) if shape else 1
    return (np.array([rng.random() for _ in range(size)]) * scale).reshape(shape)
