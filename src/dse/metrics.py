"""Exact Pareto fronts and DSE quality metrics (2 minimised objectives).

ADRS follows Liu & Carloni (DAC'13, Sec. 3), the definition used in the HLS-DSE
literature: for each reference point pi, the worst relative excess of the closest
approximate point lambda, averaged over the reference front. 0 means the exact front
was found. Reported as a percentage.

Hypervolume is computed after normalising each objective to [0, 1] over the feasible
points of the whole space, with reference point (1.1, 1.1); it is reported as a
fraction of the true front's hypervolume.
"""

from __future__ import annotations

import numpy as np


def pareto_mask(Y: np.ndarray) -> np.ndarray:
    """Boolean mask of non-dominated rows of Y (minimisation). Duplicates are all kept."""
    Y = np.asarray(Y, dtype=float)
    n = len(Y)
    if n == 0:
        return np.zeros(0, dtype=bool)
    order = np.lexsort((Y[:, 1], Y[:, 0]))  # by f1, then f2
    mask = np.zeros(n, dtype=bool)
    best_f2 = np.inf
    prev = None
    for i in order:
        y = Y[i]
        if y[1] < best_f2:
            mask[i] = True
            best_f2 = y[1]
        elif prev is not None and np.array_equal(y, prev) and mask[last]:
            mask[i] = True  # exact duplicate of a front point
        prev, last = y, i
    return mask


def unique_front(Y: np.ndarray) -> np.ndarray:
    """Unique Pareto points of Y, sorted by the first objective."""
    F = np.unique(Y[pareto_mask(Y)], axis=0)
    return F[np.argsort(F[:, 0])]


def adrs(reference: np.ndarray, approx: np.ndarray) -> float:
    """Average distance from reference set, in percent (Liu & Carloni, DAC'13)."""
    if len(approx) == 0:
        return np.inf
    ref = reference[:, None, :]           # (R, 1, 2)
    app = approx[None, :, :]              # (1, A, 2)
    rel = (app - ref) / ref               # (R, A, 2)
    delta = np.maximum(0.0, rel.max(axis=2))
    return float(100.0 * delta.min(axis=1).mean())


def hypervolume_2d(F: np.ndarray, ref: np.ndarray) -> float:
    """Hypervolume dominated by points F (minimisation) and bounded by ref."""
    F = F[(F[:, 0] < ref[0]) & (F[:, 1] < ref[1])]
    if len(F) == 0:
        return 0.0
    F = unique_front(F)
    widths = np.diff(np.append(F[:, 0], ref[0]))
    heights = ref[1] - F[:, 1]
    return float((widths * heights).sum())


def hvi_samples(Ys: np.ndarray, front: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Hypervolume improvement of each candidate point over a 2-D front.

    Ys: (..., 2) candidate objective vectors (e.g. posterior samples).
    front: (k, 2) current non-dominated points sorted by f1 ascending.
    Returns HVI with shape Ys.shape[:-1]. Fully vectorised for EIPV estimation.
    """
    y1, y2 = Ys[..., 0][..., None], Ys[..., 1][..., None]
    # Staircase of the current front: on [lo_j, hi_j) the dominated level is s_j.
    if len(front):
        lo = np.concatenate([[-np.inf], front[:, 0]])
        hi = np.concatenate([front[:, 0], [ref[0]]])
        s = np.concatenate([[ref[1]], front[:, 1]])
    else:
        lo, hi, s = np.array([-np.inf]), np.array([ref[0]]), np.array([ref[1]])
    hi = np.minimum(hi, ref[0])
    width = np.clip(hi - np.maximum(lo, y1), 0.0, None)
    height = np.clip(np.minimum(s, ref[1]) - y2, 0.0, None)
    return (width * height).sum(axis=-1)


class SpaceEvaluator:
    """Pre-computes the true front of a space and scores evaluated subsets."""

    def __init__(self, Y: np.ndarray, feasible: np.ndarray):
        Yf = Y[feasible]
        self.lo = Yf.min(axis=0)
        self.hi = Yf.max(axis=0)
        self.true_front = unique_front(Yf)
        self.ref = np.array([1.1, 1.1])
        self.true_hv = hypervolume_2d(self.normalise(self.true_front), self.ref)
        self._true_front_set = {tuple(p) for p in self.true_front}

    def normalise(self, Y: np.ndarray) -> np.ndarray:
        return (Y - self.lo) / (self.hi - self.lo)

    def score(self, Y_eval: np.ndarray) -> dict:
        """Score the feasible objective vectors evaluated so far."""
        if len(Y_eval) == 0:
            return {"adrs": np.inf, "hv_ratio": 0.0, "front_recall": 0.0}
        F = unique_front(Y_eval)
        found = sum(tuple(p) in self._true_front_set for p in F)
        return {
            "adrs": adrs(self.true_front, F),
            "hv_ratio": hypervolume_2d(self.normalise(F), self.ref) / self.true_hv,
            "front_recall": found / len(self.true_front),
        }

    def curve(self, Y_hist: np.ndarray, feas_hist: np.ndarray, checkpoints) -> list[dict]:
        """Metrics after each checkpoint number of evaluations."""
        out = []
        for k in checkpoints:
            k = min(k, len(Y_hist))
            sel = feas_hist[:k]
            out.append({"evals": k, **self.score(Y_hist[:k][sel])})
        return out
