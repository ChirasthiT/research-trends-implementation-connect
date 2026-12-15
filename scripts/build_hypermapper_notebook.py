"""Build notebooks/phase_2/db4hls_hypermapper.ipynb (run from the repo root, then execute the notebook)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Phase 2: Active learning and Bayesian optimisation for HLS design space exploration
## Replicating HyperMapper 2.0 (Nardi et al., MASCOTS 2019) on DB4HLS

**Paper.** L. Nardi, D. Koeplinger and K. Olukotun, "Practical Design Space Exploration", MASCOTS 2019.

**Idea of the paper.** Synthesising an HLS design takes minutes to hours, so we cannot try every configuration.
HyperMapper 2.0 is a model-based (Bayesian-optimisation-style) active-learning framework: a surrogate model of the
design space decides which configuration to synthesise next. It first tries a set of random configurations, then
repeatedly
1. trains a random-forest model per objective (here: latency and LUTs) on everything tried so far,
2. trains a random-forest *classifier* that predicts whether a configuration will synthesise at all,
3. throws away the configurations the classifier predicts to fail,
4. predicts the Pareto front of the remaining untried configurations and synthesises those.

**Phase 1 asked:** how accurately does a model predict the space from a random sample?
**Phase 2 asks:** if the method chooses *where* to sample, how few HLS runs does it need to find the best designs?

We use the **same three DB4HLS design spaces as Phase 1** and Phase 1's sample sizes (**1%, 2% and 4%** of each space),
and compare HyperMapper 2.0 with random search (Phase 1's sampling) and with Phase 1's best model (Lee & Brooks S+R).
Because DB4HLS stores the result of every configuration, the true Pareto front is known exactly, so every
quality number below is exact.

**The paper's claims we test.**
- **C1.** HyperMapper 2.0 finds Pareto fronts as good as or better than random sampling with far fewer samples
  ("8x in most of the benchmarks", 1.5x and 2.5x on the others).
- **C2.** The feasibility classifier improves the result; without it (HyperMapper 1.0) the search "focuses on
  seemingly promising but unrealistic points".
""")

md(r"""
## 0. Setup and data audit

Data: `data/db4hls.db`, built as in Phase 1 (`scripts/import_sql_to_sqlite.py` on the public dump
https://www.db4hls.inf.usi.ch/db4hls.sql). Configurations are encoded as in Phase 1 (min-max scaled factors, one-hot
partition types, booleans). Unlike Phase 1, **failed syntheses are kept** and marked infeasible: a search method can
propose them, and each one still costs an HLS run.
""")

code(r"""
import sys, warnings
from pathlib import Path
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src" / "dse").exists())
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

from dse.data import load_space, PHASE1_SPACES
from dse.metrics import SpaceEvaluator
from dse.oracle import Oracle
from dse import analysis as A

plt.rcParams.update({"figure.dpi": 110, "font.size": 10})
pd.set_option("display.max_colwidth", 40)

audit = []
for cs, name in PHASE1_SPACES.items():
    sp = load_space(cs)
    ev = SpaceEvaluator(sp.Y, sp.feasible)
    audit.append({"space": name, "configurations": sp.n, "knobs (encoded)": sp.X.shape[1],
                  "failed syntheses (%)": round(100 * (~sp.feasible).mean(), 1),
                  "true Pareto points": len(ev.true_front),
                  "1% / 2% / 4% budget": " / ".join(str(A.hm_budget(name, b)) for b in A.HM_BUDGETS)})
display(pd.DataFrame(audit).set_index("space"))
""")

md(r"""
`stencil2d` is where the feasibility classifier can matter: **47% of its configurations fail synthesis**.
`backprop_weights3` has 3% failures and `aes_notable` none, so there HyperMapper 2.0 and 1.0 behave the same.
""")

md(r"""
## 1. Metrics

**ADRS** (average distance from reference set), with the true front $\Pi$ and the front found so far $\Lambda$:

$$\mathrm{ADRS}(\Pi,\Lambda)=\frac{1}{|\Pi|}\sum_{\pi\in\Pi}\min_{\lambda\in\Lambda}\max\Big\{0,\ \frac{a_\lambda-a_\pi}{a_\pi},\ \frac{t_\lambda-t_\pi}{t_\pi}\Big\}$$

in %, where $a$ = LUTs and $t$ = average latency. **0% means the exact Pareto front was found; lower is better.**
Roughly: "on average, the best designs found are this many percent worse than the truly best designs".
We also report the hypervolume of the found front as a fraction of the true front's, and *front recall*,
the share of true Pareto designs found.
""")

md(r"""
## 2. HyperMapper 2.0: core code

The search loop follows the paper's Algorithm 1 line by line (line numbers in the comments):

| Paper | Here |
|---|---|
| warm-up: N random configurations (Sec. III-B) | first 2/3 of the budget, uniformly at random |
| RF regressor per objective (lines 4-5, 16-17) | `RandomForestRegressor`, HyperMapper's defaults (10 trees, max_features 0.5, no bootstrap, min_samples_split 5) |
| RF feasibility classifier (lines 6, 18) | `RandomForestClassifier` with the paper's best configuration (Sec. IV-C): 10 trees, max_depth None, max_features 0.75, class_weight {feasible 0.75, infeasible 0.25} |
| Predict Pareto with infeasible points filtered (lines 7, 19) | Pareto front of the predicted objectives of untried configurations the classifier predicts feasible |
| "Pareto wall": tried points excluded (Sec. III-E) | only untried configurations are candidates |
| at most M samples per iteration, random top-up if fewer (Sec. III-D) | same, M = remaining budget / remaining iterations |
| 1000 warm-up + 5 iterations of ~100 (Sec. IV-D) | same 2/3 : 1/3 split and 5 iterations, scaled to the 1/2/4% budget |

`HyperMapper(feasibility=False)` is HyperMapper 1.0: the identical loop with the classifier switched off.
Regressors are trained on successful syntheses only, because DB4HLS has no objective values for failed ones.
""")

code(r"""
import numpy as np
from dataclasses import dataclass
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from dse.metrics import pareto_mask   # non-dominated rows of a (n x 2) objective matrix
from dse.oracle import Oracle         # "runs HLS": looks a configuration up in DB4HLS and counts it


@dataclass
class HyperMapper:
    # HyperMapper 2.0 search (Algorithm 1). feasibility=False gives HyperMapper 1.0.
    feasibility: bool = True
    warmup_frac: float = 2 / 3
    iterations: int = 5
    n_trees: int = 10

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
""")

md(r"""
**One search, step by step.** Run HyperMapper 2.0 once on `stencil2d` with the 2% budget (251 HLS runs) and look at
what it found. The check at the end confirms that this notebook's code gives exactly the run stored in
`results/phase_2/traces/` (same seed, same choices).
""")

code(r"""
sp = load_space(331)                      # stencil2d
oracle = Oracle(sp)
budget = A.hm_budget(sp.name, "2%")
HyperMapper().run(oracle, budget, seed=0)

h = np.asarray(oracle.history)
ev = SpaceEvaluator(sp.Y, sp.feasible)
n_warm = round(2 / 3 * budget)
print(f"HLS runs: {len(h)}  (warm-up {n_warm}, active learning {len(h) - n_warm})")
print(f"failed syntheses: warm-up {(~sp.feasible[h[:n_warm]]).sum()}, active learning {(~sp.feasible[h[n_warm:]]).sum()}")
for k in (n_warm, budget):
    r = ev.score(sp.Y[h[:k]])
    print(f"after {k:3d} runs: ADRS {r['adrs']:.1f}%, true Pareto designs found {r['front_recall']:.0%}")
stored = A.TRACES / sp.name / "hm__hm2" / "seed00.npz"
if stored.exists():
    print("identical to the stored run:", np.array_equal(h, np.load(stored)["history"]))
""")

md(r"""
**Baselines.**
- **Random search**: Phase 1's sampling regime; synthesise a random subset of the budget.
- **Phase 1 one-shot (S+R)**: Phase 1's best model (Lee & Brooks S+R, code copied unchanged from the Phase 1 notebook)
  fitted on a random half of the budget, then the designs it predicts to be Pareto-optimal are synthesised with the
  other half. This is how a Phase 1 model would be used to find good designs, with no feedback loop.
- **Random search with 8x the budget**: used only to measure how many random samples are needed to match HyperMapper.
""")

md(r"""
## 3. Running the experiments

Every (space, method, budget, seed) run stores the ordered list of configurations it synthesised in
`results/phase_2/traces/`, and runs that already exist are skipped. The grid is 3 spaces x 3 budgets (1%, 2%, 4%)
x 10 seeds for HyperMapper 2.0, HyperMapper 1.0, random search and the Phase 1 model, plus random search with 8x the
budget. HyperMapper runs here with the class above (about a second per run); the baselines run in parallel from
`src/dse/runner.py`. A fresh run of everything takes about 5 to 15 minutes depending on the number of cores.
""")

code(r"""
import os
A.hm_run_all(HyperMapper, workers=max(1, (os.cpu_count() or 2) - 1))
df = A.hm_curves()          # metric curves of every run; pass refresh=True after new runs (takes ~7 minutes)
print(f"{df.groupby(['space', 'method', 'seed']).ngroups} runs loaded")
""")

md(r"""
## 4. Results: head-to-head comparison

Median ADRS (%) over 10 seeds at each budget, in the same layout as Phase 1's head-to-head table.
Lower is better.
""")

code(r"""
display(A.hm_head_to_head(df))
""")

md(r"""
Full distribution over seeds (as in Phase 1's error summary tables):
""")

code(r"""
display(A.hm_summary(df))
""")

md(r"""
**ADRS as the search proceeds** (2% budget runs; line = median over seeds, band = interquartile range, log scale).
HyperMapper's curve follows random search during the warm-up (the first 2/3 of the budget) and drops once active
learning starts. On `aes_notable` the two HyperMapper lines lie on top of each other: no configuration fails
there, so the classifier is never used and both versions make identical choices. The "1%" line marks 1% of the space
within these 2% runs.
""")

code(r"""
A.plot_curves(df, ["random", "phase1:S+R", "hm:hm1", "hm:hm2"])
plt.suptitle("HyperMapper vs. random search and the Phase 1 model, 2% budget (ADRS vs. HLS runs)", y=1.03); plt.show()
""")

code(r"""
fig, axes = plt.subplots(1, 3, figsize=(19, 5))
for ax, space in zip(axes, PHASE1_SPACES.values()):
    A.plot_fronts(space, ["random", "phase1:S+R", "hm:hm2"], seed=0, ax=ax)
plt.tight_layout(); plt.show()
""")

md(r"""
## 5. Testing the paper's claims

One-sided Mann–Whitney U tests over the 10 seeds; "p (A better)" < 0.05 means A reaches a significantly lower ADRS
than B.
""")

code(r"""
display(A.hm_tests(df))
""")

md(r"""
### C1: how many random samples match HyperMapper?

For each budget, the number of random-search evaluations whose median ADRS first reaches HyperMapper 2.0's median ADRS.
The paper reports 8x on most benchmarks (1.5x and 2.5x on the others). "> N" means random search did not get there
even with 8 times the budget.
""")

code(r"""
display(A.hm_sample_efficiency(df, ("1%", "2%", "4%")))
""")

md(r"""
### C2: does the feasibility classifier avoid failed syntheses?

Share of synthesised configurations that failed. The warm-up is random, so about 2/3 of the budget fails at the space's
own rate; the active-learning column shows what the model-guided picks did.
""")

code(r"""
display(A.hm_failed_runs(("1%", "2%", "4%")))
""")

md(r"""
## 6. Findings

Numbers are medians over 10 seeds; p-values are from Section 5.

1. **C1 reproduces: HyperMapper 2.0 needs far fewer HLS runs than random search.** It beats random search on all three
   spaces at all three budgets (p ≤ 0.013 at 1%, p < 0.001 at 2% and 4%). At 2%, random search needs 7.5x
   (`aes_notable`), 2.7x (`backprop_weights3`) and 6.0x (`stencil2d`) more evaluations to reach the same median ADRS,
   inside the paper's 1.5x to 8x range. At 4% the gap widens: on `aes_notable` and `stencil2d` random search does not
   catch up even with 8x the budget. At 1%, where the warm-up leaves only a few active-learning picks, the gain is
   smaller (1.6x to 4x).
2. **HyperMapper also beats Phase 1's best model.** It is better than the Phase 1 one-shot S+R model on every space
   and budget, significantly in 7 of 9 cases (e.g. `stencil2d` at 2%: 20.7% vs 45.8%, p = 0.001; `backprop_weights3`
   at 2%: 8.2% vs 12.4%, p = 0.006). The difference is the feedback loop: the model is retrained on the designs it
   chose, which concentrates samples near the front.
3. **C2 does not reproduce: the feasibility classifier makes no measurable difference.** HyperMapper 2.0 and 1.0 give
   the same ADRS on `aes_notable` (no failures, so the classifier is never used and the runs are identical) and
   on `backprop_weights3`, and no significant difference on `stencil2d` (p = 0.47 / 0.59 / 0.15 at 1/2/4%). At 4% on
   `stencil2d` the median favours HyperMapper 2.0 (8.3% vs 14.0%), a trend in the paper's direction, but not significant.
   The reason is that the mechanism behind the claim is mostly absent in DB4HLS. In the paper's Spatial compiler a
   configuration that does not fit the FPGA still gets latency and area estimates, often attractive ones, so an
   unconstrained search chases them. In DB4HLS a failed synthesis has no objective values, so the regressors only learn
   from successful designs and rarely propose failing ones: without the classifier only 3.6% to 14% of the active-learning
   picks on `stencil2d` fail, against 47% of the space.

**Summary.** The paper's main conclusion, that HyperMapper 2.0 finds good Pareto fronts with several times fewer
samples than random sampling, holds on all three Phase 1 spaces with numbers close to the paper's. Its second claim,
about the feasibility classifier, does not show up on DB4HLS because failed syntheses there carry no misleading
objective values.
""")

md(r"""
## 7. Deviations from the paper and limitations

- **Evaluator.** DB4HLS lookups (Vivado HLS reports) replace the Spatial compiler's estimates. Results are exact, but
  only configurations in the database can be evaluated.
- **Budget.** The paper uses about 1500 samples (1000 warm-up + 5 x ~100) on spaces of 10^4 to 10^11 configurations;
  we keep its 2/3 warm-up split and 5 iterations, scaled to Phase 1's 1%, 2% and 4% budgets (123 to 878 samples).
- **No prior knowledge.** The paper can bias the warm-up with expert Beta priors; without expert input its default is
  uniform, which we use.
- **Failed runs.** Regressors are trained on successful syntheses only, because DB4HLS has no objective values for
  failed ones (in the paper, Spatial still returns estimates for designs that do not fit).
- **Baseline.** The paper's baseline is Spatial's expert-pruned random search; ours is plain random search, which is
  Phase 1's sampling regime.
- **Classifier settings.** We use the configuration the paper reports as best after active learning instead of
  re-tuning it per space.
- **Scope.** Three design spaces and 10 seeds per setting; `aes_notable` is easy (random search already reaches < 1% ADRS).
""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebooks/phase_2/db4hls_hypermapper.ipynb")
print("written")
