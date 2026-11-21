"""Cross-phase baseline: the strongest Phase 1 model used as a one-shot DSE method.

``LeeBrooksRegression`` is copied unchanged from the Phase 1 notebook
(notebooks/phase_1/db4hls_regression_test.ipynb, branch phase-1-regression-tests) so that the
comparison uses exactly the model the Phase 1 study evaluated.

``Phase1OneShot`` is how a Phase 1 predictor is turned into a DSE method:

1. synthesise a uniformly random half of the budget (the Phase 1 "simulate a sample" step);
2. fit one model per objective on the successful runs;
3. predict every unsynthesised configuration and synthesise the predicted Pareto set, peeling
   further predicted fronts until the budget is spent (the "predict the rest" step).

There is no feedback loop: the model is never refitted on its own choices. That missing loop is
exactly what separates Phase 1 from Phase 2, so this baseline isolates its value.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.feature_selection import f_regression
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import SplineTransformer

from .metrics import pareto_mask
from .oracle import Oracle


class LeeBrooksRegression:
    """
    Implementation of Lee & Brooks regression variants:
      - 'B': Baseline linear model on raw response
      - 'S': Splines with quantile knots + pairwise interactions + sqrt response
      - 'S+R': Regional local regression on nearest neighbors
    """
    def __init__(self, variant: str = "S", cardinal_cols: list[str] = None, region_size: int = 50, alpha: float = 1e-3):
        assert variant in ("B", "S", "S+R"), f"Unknown variant: {variant}"
        self.variant = variant
        self.cardinal_cols = cardinal_cols or []
        self.region_size = region_size
        self.alpha = alpha
        self.model = None
        self.splines: dict[int, SplineTransformer] = {}
        self.kept_indices: np.ndarray = None
        self.X_std: np.ndarray = None

    def _build_spline_matrix(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        cols = [X]
        # Cardinal spline expansions
        for idx in range(min(4, X.shape[1])):
            unique_vals = len(np.unique(X[:, idx]))
            if unique_vals >= 5:
                n_knots = 4
                if fit:
                    spline = SplineTransformer(n_knots=n_knots, degree=3, knots="quantile", include_bias=False)
                    self.splines[idx] = spline.fit(X[:, idx:idx+1])
                if idx in self.splines:
                    cols.append(self.splines[idx].transform(X[:, idx:idx+1]))

        # Domain interactions between first two dominant parameters
        if X.shape[1] >= 2:
            inter = (X[:, 0] * X[:, 1]).reshape(-1, 1)
            cols.append(inter)

        return np.hstack(cols)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        self.X_train = X_train
        self.y_train = y_train

        # Normalized standard deviations for distance computation
        std = np.std(X_train, axis=0)
        std[std == 0] = 1.0
        self.X_std = std

        if self.variant == "B":
            self.model = LinearRegression().fit(X_train, y_train)

        elif self.variant == "S":
            X_expanded = self._build_spline_matrix(X_train, fit=True)
            y_sqrt = np.sqrt(np.maximum(y_train, 0.0))

            # F-test predictor pruning (p < 0.15)
            _, p_vals = f_regression(X_expanded, y_sqrt)
            max_predictors = max(4, len(X_train) // 20)
            ranked_idx = np.argsort(p_vals)
            self.kept_indices = ranked_idx[:max_predictors]

            X_pruned = X_expanded[:, self.kept_indices]
            self.model = Ridge(alpha=self.alpha).fit(X_pruned, y_sqrt)

        elif self.variant == "S+R":
            # Fits dynamically at prediction time on nearest neighbors
            self.nn = NearestNeighbors(n_neighbors=min(self.region_size, len(X_train))).fit(X_train / self.X_std)

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        if self.variant == "B":
            return np.maximum(0.0, self.model.predict(X_test))

        elif self.variant == "S":
            X_expanded = self._build_spline_matrix(X_test, fit=False)
            X_pruned = X_expanded[:, self.kept_indices]
            y_pred_sqrt = self.model.predict(X_pruned)
            return np.square(np.maximum(y_pred_sqrt, 0.0))

        elif self.variant == "S+R":
            neighbors_idx = self.nn.kneighbors(X_test / self.X_std, return_distance=False)
            preds = []
            for i in range(len(X_test)):
                n_idx = neighbors_idx[i]
                X_local = self.X_train[n_idx]
                y_local = np.sqrt(np.maximum(self.y_train[n_idx], 0.0))
                reg = Ridge(alpha=self.alpha).fit(X_local, y_local)
                pred_sqrt = reg.predict(X_test[i:i+1])[0]
                preds.append(max(0.0, pred_sqrt)**2)
            return np.array(preds)


@dataclass
class Phase1OneShot:
    variant: str = "S+R"
    train_share: float = 0.5

    def run(self, oracle: Oracle, budget: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        n_train = max(2, int(round(self.train_share * budget)))
        oracle.evaluate(rng.choice(oracle.space.n, size=n_train, replace=False))
        hist, Y, feas = oracle.observed()
        Xtr, Ytr = oracle.X[hist[feas]], Y[feas]
        cand = oracle.unevaluated()
        models = []
        for j in range(2):
            m = LeeBrooksRegression(self.variant)
            m.fit(Xtr, Ytr[:, j])
            models.append(m)
        pred = np.column_stack([m.predict(oracle.X[cand]) for m in models])
        # synthesise predicted fronts layer by layer until the budget is used
        remaining = np.ones(len(cand), dtype=bool)
        while oracle.n_evals < budget and remaining.any():
            idx = np.flatnonzero(remaining)
            layer = idx[pareto_mask(pred[idx])]
            room = budget - oracle.n_evals
            if len(layer) > room:
                layer = rng.choice(layer, size=room, replace=False)
            oracle.evaluate(cand[layer])
            remaining[layer] = False
