"""Small NumPy/JAX dataloader utilities."""
from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import jax.numpy as jnp
import numpy as np


def build_dataloader(
    dataset: Any,
    batch_size: int,
    *,
    shuffle: bool = True,
    seed: int = 42,
) -> Iterator[dict[str, jnp.ndarray]]:
    """Build an infinite dataloader yielding JAX arrays."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    rng = np.random.default_rng(seed)
    indices = np.arange(len(dataset))

    while True:
        if shuffle:
            rng.shuffle(indices)
        for start in range(0, len(indices) - batch_size + 1, batch_size):
            batch_idx = indices[start:start + batch_size]
            items = [dataset[int(i)] for i in batch_idx]
            keys = items[0].keys()
            yield {
                key: jnp.asarray(np.stack([item[key] for item in items]))
                for key in keys
            }
