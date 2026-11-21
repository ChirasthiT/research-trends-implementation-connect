"""Sun et al., "Correlated Multi-objective Multi-fidelity Optimization for HLS Directives
Design", ACM TODAES 27(4), 2022 (CGP: DATE'21; DCGP: the deep-kernel extension).

What is replicated (Secs. 4.2-4.4, 5, 6):

* surrogate: correlated multi-objective GP (ICM, Bonilla et al. [4]):
  Cov(f_i(x), f_j(x')) = B_ij * k_C(x, x'), k_C = ARD Matern-5/2 (Eq. 14)
* deep kernel (DCGP): k_C(phi_W(x), phi_W(x')) with phi_W = MLP d->1000->500->50->6, ReLU after
  the first three layers (Sec. 6.2), trained jointly with the GP by maximising the marginal
  likelihood (Eq. 19) with Adam
* acquisition: expected improvement of Pareto hypervolume, EIPV (Eqs. 10-12)
* failed syntheses: target set to 10x the current worst case (Sec. 4.3)
* objective scaling: divide by 2x the maximum seen in the initial samples (Sec. 6.2)
* 8 random initial configurations (Sec. 6.3)

What is not replicated, and why:

* multi-fidelity (Eq. 9, PEIPV in Eq. 15): DB4HLS holds Vivado HLS reports only, no
  post-synthesis / post-implementation results, so there is a single fidelity.
* the third objective (power): DB4HLS has no power numbers; we optimise latency and LUTs.
* tree-based pruning (Alg. 1): DB4HLS spaces were already pruned by their authors.
* early stopping (Alg. 2, S_E = 5): disabled by default so every method gets the same budget;
  enable with ``early_stop=5``.

Implementation notes: EIPV is estimated by Monte Carlo from each candidate's exact 2x2
posterior (so the learned objective correlation B shapes the acquisition), and maximised by
enumerating the remaining DB4HLS configurations (the space is finite). The reference point
is 1.1 x the nadir of the observed feasible designs.

Variant names (``SunDCGP.from_variant``), tokens joined by '-':
  ``dcgp``  correlated + deep kernel (the paper's DCGP)
  ``cgp``   correlated, plain kernel (the paper's CGP, DATE'21)
  ``dgp-indep`` / ``gp-indep``   independent objectives (B diagonal); ``gp-indep`` is plain
            multi-objective GP-BO with EHVI, i.e. the Reagen-et-al.-style baseline
  suffix ``-ted``   TED initial set instead of random (BOOM-Explorer / Liu & Carloni idea)
  suffix ``-drop``  train on successful runs only instead of the 10x penalty
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import gpytorch
import numpy as np
import torch

from .metrics import unique_front
from .oracle import Oracle, penalised_targets
from .ted import randomized_ted

DTYPE = torch.float64


class FeatureExtractor(torch.nn.Sequential):
    def __init__(self, d_in: int):
        super().__init__(
            torch.nn.Linear(d_in, 1000), torch.nn.ReLU(),
            torch.nn.Linear(1000, 500), torch.nn.ReLU(),
            torch.nn.Linear(500, 50), torch.nn.ReLU(),
            torch.nn.Linear(50, 6),
        )


class ICMModel(gpytorch.models.ExactGP):
    def __init__(self, X, Y, likelihood, d_in: int, deep: bool, rank: int):
        super().__init__(X, Y, likelihood)
        self.phi = FeatureExtractor(d_in) if deep else None
        d = 6 if deep else d_in
        self.mean_module = gpytorch.means.MultitaskMean(gpytorch.means.ConstantMean(), num_tasks=2)
        self.covar_module = gpytorch.kernels.MultitaskKernel(
            gpytorch.kernels.MaternKernel(nu=2.5, ard_num_dims=d), num_tasks=2, rank=rank
        )

    def features(self, X):
        return self.phi(X) if self.phi is not None else X

    def forward(self, X):
        Z = self.features(X)
        return gpytorch.distributions.MultitaskMultivariateNormal(self.mean_module(Z), self.covar_module(Z))


@dataclass
class SunDCGP:
    deep: bool = True
    correlated: bool = True
    init: str = "random"
    infeasible: str = "penalty"
    n_init: int = 8
    epochs_first: int = 600
    epochs_refit: int = 100
    lr_net: float = 1e-3
    lr_gp: float = 1e-2
    mc_samples: int = 128
    early_stop: int | None = None
    device: str | None = None

    @classmethod
    def from_variant(cls, variant: str) -> "SunDCGP":
        toks = variant.split("-")
        base = toks[0]
        if base not in {"dcgp", "cgp", "dgp", "gp"}:
            raise ValueError(f"unknown Sun variant {variant}")
        return cls(
            deep=base in {"dcgp", "dgp"},
            correlated=base in {"dcgp", "cgp"} and "indep" not in toks,
            init="ted" if "ted" in toks else "random",
            infeasible="drop" if "drop" in toks else "penalty",
        )

    # ------------------------------------------------------------------ model
    def _fit(self, X, T, state):
        dev = self.device
        Xt = torch.as_tensor(X, dtype=DTYPE, device=dev)
        mu, sd = T.mean(0), T.std(0) + 1e-9
        Yt = torch.as_tensor((T - mu) / sd, dtype=DTYPE, device=dev)
        lik = gpytorch.likelihoods.MultitaskGaussianLikelihood(num_tasks=2).to(dev, DTYPE)
        model = ICMModel(Xt, Yt, lik, X.shape[1], self.deep, rank=1 if self.correlated else 0).to(dev, DTYPE)
        epochs = self.epochs_first
        if state is not None:  # warm start from the previous BO step
            model.load_state_dict(state[0])
            lik.load_state_dict(state[1])
            epochs = self.epochs_refit
        model.train(); lik.train()
        groups = [{"params": [p for n, p in model.named_parameters() if not n.startswith("phi.")]
                   + list(lik.parameters()), "lr": self.lr_gp}]
        if self.deep:
            groups.append({"params": model.phi.parameters(), "lr": self.lr_net})
        opt = torch.optim.Adam(groups)
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(lik, model)
        for _ in range(epochs):
            opt.zero_grad()
            loss = -mll(model(Xt), Yt)
            loss.backward()
            opt.step()
        model.eval(); lik.eval()
        return model, lik, (mu, sd), (model.state_dict(), lik.state_dict())

    @torch.no_grad()
    def _posterior(self, model, lik, Xtr, Xc, chunk=4096):
        """Per-candidate 2-vector mean and exact 2x2 covariance (standardised units)."""
        dev = self.device
        Ztr = model.features(torch.as_tensor(Xtr, dtype=DTYPE, device=dev))
        n = len(Ztr)
        kern = model.covar_module.data_covar_module
        B = model.covar_module.task_covar_module.covar_matrix.to_dense()            # (2, 2)
        Ktr = kern(Ztr).to_dense()                                                  # (n, n)
        noise = lik.task_noises + (lik.noise if lik.has_global_noise else 0.0)       # (2,)
        # task-major ordering: index t*n + i
        K = torch.kron(B, Ktr) + torch.kron(torch.diag(noise), torch.eye(n, device=dev, dtype=DTYPE))
        L = torch.linalg.cholesky(K + 1e-6 * torch.eye(2 * n, device=dev, dtype=DTYPE))
        c = torch.stack([m.constant.squeeze() for m in model.mean_module.base_means])  # (2,)
        y = model.train_targets.T.reshape(-1) - c.repeat_interleave(n)              # (2n,)
        alpha = torch.cholesky_solve(y[:, None], L)[:, 0]
        means, covs = [], []
        for s in range(0, len(Xc), chunk):
            Zc = model.features(torch.as_tensor(Xc[s:s + chunk], dtype=DTYPE, device=dev))
            ks = kern(Ztr, Zc).to_dense()                                           # (n, m)
            # cross-cov between training vector (2n) and candidate output j: rows t*n+i -> B[t, j] ks[i]
            Kx = torch.stack([torch.kron(B[:, j:j + 1], ks) for j in range(2)], dim=-1)  # (2n, m, 2)
            mean = c + torch.einsum("pmj,p->mj", Kx, alpha)
            V = torch.cholesky_solve(Kx.reshape(2 * n, -1), L).reshape(2 * n, -1, 2)
            kss = kern(Zc, diag=True)                                               # (m,)
            cov = kss[:, None, None] * B - torch.einsum("pmj,pmk->mjk", Kx, V)
            means.append(mean); covs.append(cov)
        return torch.cat(means), torch.cat(covs)

    # ------------------------------------------------------------ acquisition
    @torch.no_grad()
    def _eipv(self, mean, cov, front, ref, gen):
        """Monte-Carlo expected hypervolume improvement for every candidate (2 objectives)."""
        dev = mean.device
        # closed-form 2x2 Cholesky, cov = A A^T (batched eigh/cholesky needs GBs of cuSOLVER workspace)
        a = cov[:, 0, 0].clamp_min(1e-12).sqrt()
        b = 0.5 * (cov[:, 0, 1] + cov[:, 1, 0]) / a
        d = (cov[:, 1, 1] - b * b).clamp_min(1e-12).sqrt()
        A = torch.zeros_like(cov)
        A[:, 0, 0], A[:, 1, 0], A[:, 1, 1] = a, b, d
        eps = torch.randn(self.mc_samples, 2, generator=gen, device=dev, dtype=DTYPE)
        F = torch.as_tensor(front, dtype=DTYPE, device=dev)
        lo = torch.cat([torch.tensor([-math.inf], device=dev, dtype=DTYPE), F[:, 0]])
        hi = torch.clamp(torch.cat([F[:, 0], torch.tensor([ref[0]], device=dev, dtype=DTYPE)]), max=ref[0])
        lvl = torch.clamp(torch.cat([torch.tensor([ref[1]], device=dev, dtype=DTYPE), F[:, 1]]), max=ref[1])
        out = torch.empty(len(mean), device=dev, dtype=DTYPE)
        for s in range(0, len(mean), 2048):
            Ys = mean[s:s + 2048, None, :] + torch.einsum("mjk,sk->msj", A[s:s + 2048], eps)  # (m, S, 2)
            w = (hi - torch.maximum(lo, Ys[..., 0:1])).clamp_min(0)
            h = (lvl - Ys[..., 1:2]).clamp_min(0)
            out[s:s + 2048] = (w * h).sum(-1).mean(-1)
        return out

    # -------------------------------------------------------------------- run
    def run(self, oracle: Oracle, budget: int, seed: int) -> None:
        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        gen = torch.Generator(device=self.device).manual_seed(seed)
        X = oracle.X

        n0 = min(self.n_init, budget)
        init = (randomized_ted(X, n0, rng) if self.init == "ted"
                else rng.choice(len(X), size=n0, replace=False))
        Y0, f0 = oracle.evaluate(init)
        # Sun et al.: scale by 2x the max of the initial samples (fallback: any finite value)
        scale = 2.0 * (np.nanmax(Y0, axis=0) if f0.any() else np.nanmax(oracle.space.Y, axis=0))

        state, best_hv, stale = None, -np.inf, 0
        while oracle.n_evals < budget:
            hist, Y, feas = oracle.observed()
            if feas.sum() < 2:
                oracle.evaluate(rng.choice(oracle.unevaluated(), size=1, replace=False))
                continue
            Ys = Y / scale
            if self.infeasible == "penalty":
                Xtr, T = X[hist], penalised_targets(Ys, feas)
            else:
                Xtr, T = X[hist[feas]], Ys[feas]
            try:
                model, lik, (mu, sd), state = self._fit(Xtr, T, state)
                cand = oracle.unevaluated()
                mean, cov = self._posterior(model, lik, Xtr, X[cand])
                sd_t = torch.as_tensor(sd, dtype=DTYPE, device=self.device)
                mean = mean * sd_t + torch.as_tensor(mu, dtype=DTYPE, device=self.device)
                cov = cov * (sd_t[:, None] * sd_t[None, :])
                front = unique_front(Ys[feas])
                ref = 1.1 * Ys[feas].max(axis=0)
                acq = self._eipv(mean, cov, front, ref, gen)
                pick = cand[int(torch.argmax(acq))]
            except (torch.linalg.LinAlgError, RuntimeError, ValueError):
                state = None  # numerical failure: restart the model next step, sample at random now
                pick = rng.choice(oracle.unevaluated())
            oracle.evaluate([pick])

            if self.early_stop:
                _, Yn, fn = oracle.observed()
                F = unique_front(Yn[fn] / scale)
                r = 1.1 * Yn[fn].max(axis=0) / scale
                hv = float(((np.diff(np.append(F[:, 0], r[0]))) * (r[1] - F[:, 1])).sum())
                stale = 0 if hv > best_hv + 1e-12 else stale + 1
                best_hv = max(best_hv, hv)
                if stale >= self.early_stop:
                    break
