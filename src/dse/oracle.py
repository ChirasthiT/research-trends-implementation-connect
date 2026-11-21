"""Lookup oracle: "running HLS" on a configuration = reading its DB4HLS row.

Every strategy talks to the space only through this class, so evaluation counts are
comparable: each call to ``evaluate`` on a new index costs one synthesis, whether the
synthesis succeeded or failed.
"""

from __future__ import annotations

import numpy as np

from .data import Space


class Oracle:
    def __init__(self, space: Space):
        self.space = space
        self.X = space.X
        self.evaluated = np.zeros(space.n, dtype=bool)
        self.history: list[int] = []

    @property
    def n_evals(self) -> int:
        return len(self.history)

    def unevaluated(self) -> np.ndarray:
        return np.flatnonzero(~self.evaluated)

    def evaluate(self, idx) -> tuple[np.ndarray, np.ndarray]:
        """Return (Y, feasible) for the given indices and record them as synthesised."""
        idx = np.atleast_1d(np.asarray(idx, dtype=int))
        if self.evaluated[idx].any():
            raise ValueError("configuration evaluated twice; strategies must not re-synthesise")
        if len(np.unique(idx)) != len(idx):
            raise ValueError("duplicate indices in one batch")
        self.evaluated[idx] = True
        self.history.extend(idx.tolist())
        return self.space.Y[idx], self.space.feasible[idx]

    def observed(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(indices, Y, feasible) of everything synthesised so far, in order."""
        h = np.asarray(self.history, dtype=int)
        return h, self.space.Y[h], self.space.feasible[h]


def penalised_targets(Y: np.ndarray, feasible: np.ndarray, factor: float = 10.0) -> np.ndarray:
    """Training targets where failed syntheses get ``factor`` x the current worst value.

    This is Sun et al.'s rule (TODAES'22, Sec. 4.3): "simulation performance is set to be
    10x worse than the current worst-case, to punish the illegal designs and teach the
    models." Liu & Carloni do not discuss failed runs; we apply the same rule to them.
    """
    T = Y.copy()
    if feasible.any():
        worst = Y[feasible].max(axis=0)
    else:
        worst = np.ones(Y.shape[1])
    T[~feasible] = factor * worst
    return T
