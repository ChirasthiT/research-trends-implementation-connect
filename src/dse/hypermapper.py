"""Nardi, Koeplinger & Olukotun, "Practical Design Space Exploration", MASCOTS 2019 (HyperMapper 2.0).

Algorithm 1 of the paper:

  warm-up          synthesise N uniformly random distinct configurations
  active learning  for maxAL iterations:
                     fit one RF regressor per objective and an RF feasibility classifier,
                     drop the configurations the classifier predicts infeasible,
                     compute the predicted Pareto front of the remaining *unsynthesised*
                     configurations ("Pareto wall", Sec. III-E),
                     synthesise up to M of them (uniformly at random if more than M; if fewer,
                     top up with uniformly random unsynthesised configurations, Sec. III-D)

Variants:

  ``hm2``  HyperMapper 2.0 (with the feasibility classifier)
  ``hm1``  the same loop without the classifier: the paper's HyperMapper 1.0 comparison (Sec. IV-C)

Protocol (paper Sec. IV-D): 1000 warm-up samples + 5 active-learning iterations of ~100 samples
(about 1500 in total, 2% of the smallest benchmark, BlackScholes). We keep the paper's split -
2/3 of the budget on warm-up, 1/3 over 5 iterations - and apply it to the 2% budget used for
the Phase 1 spaces.

Models: feasibility classifier = the configuration the paper reports as best after active
learning (Sec. IV-C): n_estimators=10, max_depth=None, max_features=0.75,
class_weight={feasible: 0.75, infeasible: 0.25}. Regressors = HyperMapper's default RF
(10 trees, max_features=0.5, no bootstrap, min_samples_split=5). The regressors are trained on
successful syntheses only, since DB4HLS has no objective values for failed runs.
No prior knowledge (Beta priors) is used: the paper's default without expert input is uniform.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from .metrics import pareto_mask
from .oracle import Oracle


@dataclass
class HyperMapper:
    feasibility: bool = True
    warmup_frac: float = 2 / 3
    iterations: int = 5
    n_trees: int = 10

    @classmethod
    def from_variant(cls, variant: str) -> "HyperMapper":
        if variant == "hm2":
            return cls(feasibility=True)
        if variant == "hm1":
            return cls(feasibility=False)
        raise ValueError(f"unknown HyperMapper variant {variant}")

    def _regressor(self, seed):
        return RandomForestRegressor(n_estimators=self.n_trees, max_features=0.5, bootstrap=False,
                                     min_samples_split=5, random_state=seed)

    def _classifier(self, seed):
        return RandomForestClassifier(n_estimators=self.n_trees, max_depth=None, max_features=0.75,
                                      class_weight={True: 0.75, False: 0.25}, random_state=seed)

    def run(self, oracle: Oracle, budget: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        X = oracle.X
        n_warm = int(round(self.warmup_frac * budget))
        oracle.evaluate(rng.choice(len(X), size=n_warm, replace=False))   # lines 1-3

        remaining_iters = self.iterations
        while oracle.n_evals < budget and remaining_iters > 0:
            M = int(np.ceil((budget - oracle.n_evals) / remaining_iters))   # samples this iteration
            remaining_iters -= 1
            hist, Y, feas = oracle.observed()
            cand = oracle.unevaluated()
            keep = np.ones(len(cand), dtype=bool)
            if self.feasibility and feas.any() and (~feas).any():             # line 6/18: classifier filter
                clf = self._classifier(seed + oracle.n_evals).fit(X[hist], feas)
                keep = clf.predict(X[cand]).astype(bool)
            front = cand[:0]
            if feas.sum() >= 2 and keep.any():                                 # lines 4-5 / 16-17
                pool = cand[keep]
                mu = np.column_stack([
                    self._regressor(seed + oracle.n_evals + j).fit(X[hist[feas]], Y[feas, j]).predict(X[pool])
                    for j in range(Y.shape[1])
                ])
                front = pool[pareto_mask(mu)]                                  # line 7/19: Pareto wall
            if len(front) > M:
                picks = rng.choice(front, size=M, replace=False)
            else:                                                              # epsilon-greedy top-up
                rest = np.setdiff1d(cand, front)
                picks = np.concatenate([front, rng.choice(rest, size=M - len(front), replace=False)])
            oracle.evaluate(picks)
