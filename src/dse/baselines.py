"""Baselines.

``RandomSearch`` is the Phase 1 sampling regime: synthesise a uniformly random subset of the
space and keep the best designs found. Its curve is what Phase 2 methods must beat.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .oracle import Oracle


@dataclass
class RandomSearch:
    def run(self, oracle: Oracle, budget: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        oracle.evaluate(rng.choice(oracle.space.n, size=budget, replace=False))
