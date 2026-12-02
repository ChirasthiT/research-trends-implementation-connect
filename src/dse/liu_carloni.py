"""Liu & Carloni, "On Learning-Based Methods for Design-Space Exploration with High-Level
Synthesis", DAC 2013.

Iterative-refinement framework (their Algorithm 1):

  training stage   synthesise an initial set K~ (random, or TED), fit one surrogate per objective
  refinement stage until the budget is spent:
                     predict every unsynthesised knob setting, extract the predicted Pareto set,
                     pick one point from it, synthesise it, refit

Variants (their Table 2):

  ``state-of-the-art``  GPR, random init, exhaustive search, pick the predicted-Pareto point with
                        the largest predictive variance (Zuluaga et al., LCTES'12)
  ``basic``             RF, random init, exhaustive search, random pick from the predicted Pareto set
  ``basic-ST``          RF, sequential-TED init, exhaustive search
  ``extreme``           RF, random init, randomised selection (N_next = 59, smallest predicted
                        area + latency)
  ``extreme-RT``        RF, randomised-TED init (N_rted = 99), randomised selection

Failed syntheses: the paper's DFT space had none. By default the surrogates are trained on
successful runs only (failed runs still cost budget). ``infeasible="penalty"`` instead applies
Sun et al.'s 10x-worst-case rule; on stencil2d that rule hides the low-latency region, which
borders the failing configurations.

TED: ``basic-ST`` uses exact sequential TED (Algorithm 2) when the space has at most
``seq_ted_max`` points. The Phase 1 spaces have 12k-22k points (a 22k x 22k kernel matrix), so
there ``basic-ST`` falls back to randomised TED, which is what the paper proposes for large spaces
(Sec. 5.4). ``extreme-RT`` always uses randomised TED.

Predicted Pareto set (``front``): Algorithm 1 line 12 predicts every knob setting in K, including
the ones already synthesised, and extracts the predicted Pareto set from that. ``front="all"``
does exactly this and synthesises an unsynthesised member of it; when every member is already
synthesised (the paper's convergence point) it moves to the next predicted Pareto layer so the
budget can still be spent. ``front="unevaluated"`` (the original implementation used for the main
grid) extracts the front from the unsynthesised settings only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from .metrics import pareto_mask
from .oracle import Oracle, penalised_targets
from .ted import median_sigma, randomized_ted, sequential_ted

VARIANTS = {
    "state-of-the-art": dict(model="gpr", init="random", selection="exhaustive"),
    "basic": dict(model="rf", init="random", selection="exhaustive"),
    "basic-ST": dict(model="rf", init="ted", selection="exhaustive"),
    "extreme": dict(model="rf", init="random", selection="randomized"),
    "extreme-RT": dict(model="rf", init="ted", selection="randomized"),
}


def _make_model(kind: str, n_features: int, seed: int, n_jobs: int = 1):
    if kind == "rf":
        # R randomForest regression defaults (the paper used R): ntree=500, mtry=p/3, nodesize=5.
        return RandomForestRegressor(
            n_estimators=500, max_features=1 / 3, min_samples_leaf=5, n_jobs=n_jobs, random_state=seed
        )
    kernel = ConstantKernel(1.0) * Matern(length_scale=np.ones(n_features), nu=2.5) + WhiteKernel(1e-3)
    return GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=seed)


@dataclass
class LiuCarloniDSE:
    variant: str = "basic"
    n_init: int = 20
    batch: int = 1          # synthesised points per refinement step (paper: 1)
    n_next: int = 59        # randomised selection subset size
    n_rted: int = 99        # randomised TED subset size
    ted_sigma: float | None = None
    infeasible: str = "drop"  # "drop": train on successful runs only; "penalty": Sun et al.'s 10x rule
    n_jobs: int = 1
    front: str = "unevaluated"  # "all": predicted Pareto set over the whole space (Algorithm 1)
    seq_ted_max: int = 5000     # use exact sequential TED for basic-ST up to this space size

    @property
    def cfg(self) -> dict:
        return VARIANTS[self.variant]

    def _fit(self, X, T, seed):
        models = []
        for j in range(T.shape[1]):
            m = _make_model(self.cfg["model"], X.shape[1], seed + j, self.n_jobs)
            m.fit(X, T[:, j])
            models.append(m)
        return models

    def _predict(self, models, X):
        if self.cfg["model"] == "gpr":
            out = [m.predict(X, return_std=True) for m in models]
            return np.column_stack([o[0] for o in out]), np.column_stack([o[1] for o in out])
        return np.column_stack([m.predict(X) for m in models]), None

    def run(self, oracle: Oracle, budget: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        X = oracle.X
        n0 = min(self.n_init, budget)

        # ---- training stage ----
        if self.cfg["init"] == "ted" and self.cfg["selection"] == "exhaustive" and len(X) <= self.seq_ted_max:
            sigma = self.ted_sigma if self.ted_sigma is not None else median_sigma(X, rng)
            init = sequential_ted(X, n0, sigma)
        elif self.cfg["init"] == "ted":
            init = randomized_ted(X, n0, rng, sigma=self.ted_sigma, n_rted=self.n_rted)
        else:
            init = rng.choice(len(X), size=n0, replace=False)
        oracle.evaluate(init)

        # ---- refinement stage ----
        while oracle.n_evals < budget:
            hist, Y, feas = oracle.observed()
            if self.infeasible == "penalty":
                Xt, T = X[hist], penalised_targets(Y, feas)
            else:
                Xt, T = X[hist[feas]], Y[feas]
            if len(T) < 2:  # nothing feasible yet: keep sampling at random
                cand = oracle.unevaluated()
                oracle.evaluate(rng.choice(cand, size=min(self.batch, budget - oracle.n_evals), replace=False))
                continue
            models = self._fit(Xt, T, seed + oracle.n_evals)
            cand = oracle.unevaluated()
            q = min(self.batch, budget - oracle.n_evals, len(cand))

            if self.cfg["selection"] == "randomized":
                # Theorem 1: the best of 59 random candidates beats 95% of the space w.p. >= 95%.
                picks = []
                pool = cand.copy()
                scale = T.max(axis=0) - T.min(axis=0) + 1e-12   # make area + latency commensurate
                for _ in range(q):
                    sub = rng.choice(pool, size=min(self.n_next, len(pool)), replace=False)
                    mu, _ = self._predict(models, X[sub])
                    best = sub[np.argmin((mu / scale).sum(axis=1))]
                    picks.append(best)
                    pool = pool[pool != best]
                oracle.evaluate(np.asarray(picks))
                continue

            if self.front == "all":
                front, unc = self._front_all(models, X, cand, T)
            else:
                mu, sd = self._predict(models, X[cand])
                fm = pareto_mask(mu)
                front = cand[fm]
                unc = None if sd is None else (sd / (T.std(axis=0) + 1e-12)).max(axis=1)[fm]
            if self.cfg["model"] == "gpr":
                # largest predictive uncertainty across (normalised) objectives
                order = front[np.argsort(-unc)]
            else:
                order = rng.permutation(front)
            picks = order[:q]
            if len(picks) < q:  # predicted front smaller than the batch: fill at random
                rest = np.setdiff1d(cand, picks)
                picks = np.concatenate([picks, rng.choice(rest, size=q - len(picks), replace=False)])
            oracle.evaluate(picks)

    def _front_all(self, models, X, cand, T):
        """Predicted Pareto set over all of K; return its unsynthesised members (peeling layers if needed)."""
        mu, sd = self._predict(models, X)
        unevaluated = np.zeros(len(X), dtype=bool)
        unevaluated[cand] = True
        alive = np.arange(len(X))
        while len(alive):
            fm = pareto_mask(mu[alive])
            layer = alive[fm]
            new = layer[unevaluated[layer]]
            if len(new):
                unc = None if sd is None else (sd[new] / (T.std(axis=0) + 1e-12)).max(axis=1)
                return new, unc
            alive = alive[~fm]
        return cand[:0], None
