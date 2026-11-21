"""Transductive Experimental Design (Yu, Bi & Tresp, ICML'06) as used by Liu & Carloni (DAC'13).

* ``sequential_ted``  - Algorithm 2: greedy kernelised TED over a whole candidate set.
* ``randomized_ted``  - Algorithm 3: the scalable variant for very large spaces; each
  step runs the sequential criterion on a random subset of size ``n_rted`` plus the
  points already chosen. Liu & Carloni found ``n_rted = 99`` best.

Kernel: Gaussian f(u, v) = exp(-||u - v||^2 / (2 sigma^2)), mu = 0.1 (as in the paper).
Liu & Carloni use sigma = 0.1 on a 3-knob space; with our 8-15 encoded features in [0, 1]
that makes the kernel almost the identity and TED degenerates to random choice, so by
default sigma is set by the median-distance heuristic. Pass ``sigma=0.1`` to reproduce
the paper's literal setting.
"""

from __future__ import annotations

import numpy as np


def gaussian_kernel(A: np.ndarray, B: np.ndarray, sigma: float) -> np.ndarray:
    d2 = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * A @ B.T
    return np.exp(-np.clip(d2, 0.0, None) / (2.0 * sigma**2))


def median_sigma(X: np.ndarray, rng: np.random.Generator, n: int = 2000) -> float:
    S = X[rng.choice(len(X), size=min(n, len(X)), replace=False)]
    d2 = (S * S).sum(1)[:, None] + (S * S).sum(1)[None, :] - 2.0 * S @ S.T
    d = np.sqrt(np.clip(d2[np.triu_indices(len(S), 1)], 0.0, None))
    d = d[d > 0]
    return float(np.median(d)) if len(d) else 1.0


def _deflate(F: np.ndarray, i: int, mu: float) -> None:
    """Line 7 of Algorithm 2: remove the information carried by column i."""
    col = F[:, i].copy()
    F -= np.outer(col, F[i, :]) / (F[i, i] + mu)


def _best(F: np.ndarray, mu: float, allowed: np.ndarray) -> int:
    """Line 4 of Algorithm 2: argmax ||F_k||^2 / (f(k, k) + mu)."""
    score = (F * F).sum(axis=0) / (np.diag(F) + mu)
    score[~allowed] = -np.inf
    return int(np.argmax(score))


def sequential_ted(X: np.ndarray, m: int, sigma: float, mu: float = 0.1) -> np.ndarray:
    F = gaussian_kernel(X, X, sigma)
    allowed = np.ones(len(X), dtype=bool)
    chosen = []
    for _ in range(m):
        i = _best(F, mu, allowed)
        chosen.append(i)
        allowed[i] = False
        _deflate(F, i, mu)
    return np.asarray(chosen, dtype=int)


def randomized_ted(
    X: np.ndarray,
    m: int,
    rng: np.random.Generator,
    sigma: float | None = None,
    mu: float = 0.1,
    n_rted: int = 99,
    candidates: np.ndarray | None = None,
) -> np.ndarray:
    """Algorithm 3. Returns ``m`` indices into X (restricted to ``candidates`` if given)."""
    pool = np.arange(len(X)) if candidates is None else np.asarray(candidates)
    if sigma is None:
        sigma = median_sigma(X[pool], rng)
    chosen: list[int] = []
    for _ in range(m):
        remaining = np.setdiff1d(pool, chosen, assume_unique=False)
        subset = rng.choice(remaining, size=min(n_rted, len(remaining)), replace=False)
        M = np.concatenate([np.asarray(chosen, dtype=int), subset])
        F = gaussian_kernel(X[M], X[M], sigma)
        for j in range(len(chosen)):          # line 5: re-apply previous selections
            _deflate(F, j, mu)
        allowed = np.zeros(len(M), dtype=bool)
        allowed[len(chosen):] = True
        chosen.append(int(M[_best(F, mu, allowed)]))
    return np.asarray(chosen, dtype=int)
