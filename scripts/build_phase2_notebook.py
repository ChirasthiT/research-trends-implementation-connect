"""Build notebooks/phase_2/db4hls_active_learning_bo.ipynb (run from the repo root)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Phase 2 — Sample-efficient surrogate-assisted DSE on DB4HLS

Replication of three Phase 2 papers on the **same DB4HLS design spaces used in Phase 1**,
plus a head-to-head with the Phase 1 models:

1. **Liu & Carloni, "On Learning-Based Methods for Design-Space Exploration with High-Level Synthesis", DAC 2013.**
   Iterative refinement with a random-forest surrogate, transductive experimental design (TED) for the
   initial sample, and randomised selection for very large spaces. Marks the start of the Phase 2 era.
2. **Sun et al., "Correlated Multi-objective Multi-fidelity Optimization for HLS Directives Design", ACM TODAES 2022.**
   Bayesian optimisation with a *correlated* multi-objective Gaussian process, a deep-kernel extension (DCGP)
   and the expected improvement of Pareto hypervolume (EIPV) as acquisition. The state of the art at the end of the era.
3. **Nardi, Koeplinger & Olukotun, "Practical Design Space Exploration", MASCOTS 2019 (HyperMapper 2.0).**
   Random warm-up followed by a few rounds of active learning on the predicted Pareto front of random-forest
   surrogates, with a random-forest classifier that filters out configurations predicted to fail (Section 8d).

**Phase 1 asked:** how accurately does a model predict the space from a random sample?
**Phase 2 asks:** if the method chooses *where* to sample, how few HLS runs does it need to find the Pareto front?

Because DB4HLS stores the result of **every** configuration in each space, "running HLS" is a table lookup,
so the **true Pareto front is known exactly** and every quality metric below is exact. Most of the original
papers could only approximate it.

The other Phase 2 papers in our reading list appear as ablations rather than full replications:
plain multi-objective GP-BO (Reagen et al., ISLPED'17) and TED/clustered initial sampling (BOOM-Explorer, ICCAD'21).
""")

md(r"""
## 0. Environment setup and data audit

Data: `data/db4hls.db`, built exactly as in Phase 1 (`scripts/import_sql_to_sqlite.py` on the public dump
https://www.db4hls.inf.usi.ch/db4hls.sql). All search code lives in `src/dse/` so the notebook only loads results.

Two differences from Phase 1's data loading, both needed for search:
- failed syntheses (`hls_exit_value != 0`) are **kept** and flagged infeasible: a search method can propose
  them, and each one still costs an HLS run;
- the same encoding is used (min-max scaled factors, one-hot partition types, booleans), minus constant columns.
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
from IPython.display import display

from dse.data import load_space, PHASE1_SPACES
from dse.metrics import SpaceEvaluator
from dse import analysis as A

plt.rcParams.update({"figure.dpi": 110, "font.size": 10})
pd.set_option("display.max_colwidth", 40)

audit = []
for cs, name in PHASE1_SPACES.items():
    sp = load_space(cs)
    ev = SpaceEvaluator(sp.Y, sp.feasible)
    audit.append({**sp.summary(), "true Pareto points": len(ev.true_front),
                  "latency range": f"{np.nanmin(sp.Y[:,0]):.0f} – {np.nanmax(sp.Y[:,0]):.0f}",
                  "LUT range": f"{np.nanmin(sp.Y[:,1]):.0f} – {np.nanmax(sp.Y[:,1]):.0f}"})
display(pd.DataFrame(audit).set_index("space"))
""")

md(r"""
`stencil2d` is the interesting space for constraint handling: **47% of its configurations fail synthesis**,
and (as shown later) its fastest designs sit right next to the failing region. `aes_notable` has no failures
and narrow objective ranges, so it is easy: even random search gets close to its front.
""")

md(r"""
## 1. Search harness and metrics

| Module | Role |
|---|---|
| `dse.oracle.Oracle` | the only way a method sees the space; every new configuration costs one HLS run (failed or not) |
| `dse.metrics` | exact Pareto front, ADRS, hypervolume |
| `dse.runner` | runs the (space × method × seed) grid and stores each run's ordered list of synthesised configurations |

**ADRS** (average distance from reference set; Liu & Carloni Sec. 3), with the true front $\Pi$ and the
front found so far $\Lambda$:

$$\mathrm{ADRS}(\Pi,\Lambda)=\frac{1}{|\Pi|}\sum_{\pi\in\Pi}\min_{\lambda\in\Lambda}\max\Big\{0,\ \frac{a_\lambda-a_\pi}{a_\pi},\ \frac{t_\lambda-t_\pi}{t_\pi}\Big\}$$

(in %, 0 = exact front found), where $a$ = LUTs and $t$ = average latency. We also report the hypervolume of the
found front as a fraction of the true front's (objectives min-max normalised over the space, reference point 1.1)
and *front recall*, the share of true Pareto designs actually found.

**Protocol.** Budgets of 50, 100 and 200 HLS runs plus 1% and 2% of each space (the Phase 1 sample sizes).
10 seeds per method (5 for the secondary ablations). Each run's full trace is stored, so every budget
is read from the same runs.
""")

md(r"""
## 2. Method A — Liu & Carloni (DAC 2013)

Their Algorithm 1, in `src/dse/liu_carloni.py`:

1. **Training stage.** Synthesise an initial set (random, or chosen by TED) and fit one surrogate per objective.
2. **Refinement stage.** Until the budget is spent: predict every unsynthesised configuration, extract the
   *predicted* Pareto set, synthesise one point from it, refit.

| Variant (their Table 2) | Surrogate | Initial set | Next-point selection |
|---|---|---|---|
| `state-of-the-art` (Zuluaga et al.) | GPR | random | predicted-Pareto point with the largest predictive variance |
| `basic` | RF | random | random point of the predicted Pareto set |
| `basic-ST` | RF | TED | random point of the predicted Pareto set |
| `extreme` | RF | random | best predicted (area + latency) among 59 random candidates |
| `extreme-RT` | RF | randomised TED (N = 99) | as `extreme` |

Settings: initial set of 20 (their best training-set size), RF with R `randomForest` defaults
(500 trees, mtry = p/3, node size 5), Gaussian-kernel TED with μ = 0.1.

**Adaptations, stated up front**
- *TED at scale:* sequential TED needs an n × n kernel matrix (22k × 22k here), so `basic-ST` uses the paper's own
  randomised TED (Alg. 3) for its initial set.
- *TED kernel width:* the paper's σ = 0.1 was set for a 3-knob space; on our 8–15 features it makes the kernel
  almost the identity (TED becomes random), so σ uses the median-distance heuristic.
- *Failed syntheses:* the paper's DFT space had none. By default the surrogates train on successful runs only
  (failed runs still cost budget); `basic-penalty` applies Sun et al.'s 10×-penalty rule instead, as an ablation.
""")

md(r"""
## 3. Method B — Sun et al. (TODAES 2022)

In `src/dse/sun_dcgp.py`, built on GPyTorch:

- **Correlated multi-objective GP** (intrinsic coregionalisation, Bonilla et al.):
  $\mathrm{Cov}(f_i(x), f_j(x')) = B_{ij}\,k_C(x,x')$ with an ARD Matérn-5/2 $k_C$ (their Eq. 14).
  The task matrix $B$ is learned, so the model learns how latency and LUTs co-vary.
- **Deep kernel (DCGP):** $k_C(\phi_W(x),\phi_W(x'))$ with the paper's MLP $d\to1000\to500\to50\to6$ (ReLU),
  trained jointly with the GP by maximising the marginal likelihood with Adam (their Eq. 19).
- **Acquisition:** EIPV (their Eqs. 10–12), estimated by Monte Carlo from each candidate's exact 2×2 posterior
  and maximised over all remaining DB4HLS configurations (the space is finite).
- Failed syntheses get 10× the current worst value (their Sec. 4.3); objectives are scaled by 2× the maximum of the
  8 random initial samples (their Secs. 6.2–6.3).

The posterior code was checked against GPyTorch's own prediction (agreement ≈ 1e-7) and the hypervolume
improvement against brute force.

**Not replicated:** multi-fidelity / PEIPV (DB4HLS holds HLS reports only, no post-synthesis or implementation
results), the power objective (not in DB4HLS), and early stopping (disabled so every method gets the same budget).

| Variant | Objectives | Kernel | Notes |
|---|---|---|---|
| `dcgp` | correlated | deep | the paper's DCGP |
| `cgp` | correlated | Matérn | the paper's CGP (DATE'21) |
| `dgp-indep` | independent ($B$ diagonal) | deep | ablation: is the correlation what helps? |
| `gp-indep` | independent | Matérn | plain multi-objective GP-BO with EHVI, i.e. the Reagen et al. (ISLPED'17) style of BO |
| `dcgp-ted` | correlated | deep | TED initial set (the BOOM-Explorer / Liu & Carloni idea) |
| `dcgp-drop` | correlated | deep | failed runs dropped instead of penalised |
""")

md(r"""
## 4. Running the experiments

Searches are expensive (the whole grid took several hours on 32 CPU cores and four T4 GPUs), so they are run
from the command line and this notebook only reads the stored traces. To reproduce, from `src/`:

```bash
python -m dse.runner --methods random phase1:S+R lc:basic lc:basic-ST lc:extreme lc:extreme-RT \
    lc:state-of-the-art lc:basic-penalty --seeds 10 --workers 26
CUDA_VISIBLE_DEVICES=0 python -m dse.runner --methods sun:dcgp sun:cgp sun:gp-indep --seeds 10 --workers 3
CUDA_VISIBLE_DEVICES=1 python -m dse.runner --methods sun:dgp-indep sun:dcgp-ted --seeds 5 --workers 3
CUDA_VISIBLE_DEVICES=2 python -m dse.runner --spaces 331 365 --methods sun:dcgp-drop --seeds 5 --workers 3
python -m dse.runner --methods hm:hm2 hm:hm1 --seeds 10 --workers 24                 # HyperMapper (about 1 minute)
python -m dse.runner --methods random@x8 --seeds 10 --budget-frac 0.16 --workers 24  # random search, 8x budget
python -m dse.runner --summarise
```

Budget per run: max(200, 2% of the space), i.e. 246 runs (aes), 439 (backprop), 251 (stencil2d).
""")

code(r"""
df = A.load_curves(refresh=True)
print(f"{df.groupby(['space','method','seed']).ngroups} runs loaded")
display(df.groupby(["space", "method"]).seed.nunique().unstack("space").fillna(0).astype(int))
""")

md(r"""
## 5. Results — Liu & Carloni replication

Lines show the median over seeds; the bands span the interquartile range. Lower ADRS is better (log scale).
""")

code(r"""
LC = ["random", "phase1:S+R", "lc:state-of-the-art", "lc:basic", "lc:basic-ST", "lc:extreme", "lc:extreme-RT"]
A.plot_curves(df, LC); plt.suptitle("Liu & Carloni variants vs. Phase 1 baselines (ADRS vs. HLS runs)", y=1.03); plt.show()
display(A.checkpoint_table(df, "adrs", LC))
""")

md(r"""
## 6. Results — Sun et al. replication
""")

code(r"""
SUN = ["random", "phase1:S+R", "sun:gp-indep", "sun:cgp", "sun:dgp-indep", "sun:dcgp"]
A.plot_curves(df, SUN); plt.suptitle("Sun et al. variants vs. Phase 1 baselines (ADRS vs. HLS runs)", y=1.03); plt.show()
display(A.checkpoint_table(df, "adrs", SUN))
""")

md(r"""
## 7. Cross-phase comparison

The headline comparison: Phase 1's sampling regime (random search), the best Phase 1 model used one-shot
(fit Lee & Brooks S+R on a random half of the budget, then synthesise its predicted Pareto designs, with
no feedback loop), and the best variant of each Phase 2 paper.
""")

code(r"""
X = ["random", "phase1:S+R", "lc:basic-ST", "lc:basic", "sun:cgp", "sun:dcgp", "hm:hm2"]
A.plot_curves(df, X); plt.suptitle("Phase 1 vs. Phase 2 (ADRS vs. HLS runs)", y=1.03); plt.show()
for metric, label in [("adrs", "ADRS (%)"), ("hv_ratio", "hypervolume / true hypervolume"), ("front_recall", "front recall")]:
    print(f"\n=== {label}: median [IQR] ===")
    display(A.checkpoint_table(df, metric, X))
""")

code(r"""
fig, axes = plt.subplots(1, 3, figsize=(19, 5))
for ax, space in zip(axes, PHASE1_SPACES.values()):
    A.plot_fronts(space, ["random", "phase1:S+R", "lc:basic-ST", "sun:dcgp"], seed=0, ax=ax)
plt.tight_layout(); plt.show()
""")

md(r"""
## 8. Testing the hypotheses from the original papers

One-sided Mann–Whitney U tests across seeds on ADRS. "p (A better)" < 0.05 means A reaches a significantly
lower ADRS than B at that budget.
""")

code(r"""
def tests(pairs, spaces=None, ks=("100", "2%")):
    rows = []
    for space in spaces or PHASE1_SPACES.values():
        b = A.budgets(space)
        for a, bb, claim in pairs:
            for k in ks:
                rows.append({"claim": claim, **A.compare(df, space, b[k], a, bb)})
    t = pd.DataFrame(rows)
    t["A"] = t["A"].map(lambda m: A.LABELS.get(m, m)); t["B"] = t["B"].map(lambda m: A.LABELS.get(m, m))
    return t.round(4)

print("Liu & Carloni")
display(tests([
    ("lc:basic", "lc:state-of-the-art", "H1  RF beats GPR"),
    ("lc:basic-ST", "lc:basic", "H2  TED initial set beats random (at larger budgets)"),
    ("lc:basic", "lc:basic-ST", "H2' random initial set wins at small budgets"),
    ("lc:extreme-RT", "lc:extreme", "H3  randomised TED helps the extreme variant"),
], ks=("50", "100", "2%")))
""")

code(r"""
print("Sun et al. (+ Reagen / BOOM-Explorer ablations)")
display(tests([
    ("sun:cgp", "sun:gp-indep", "H4  correlated objectives beat independent (plain kernel)"),
    ("sun:dcgp", "sun:dgp-indep", "H4' correlated objectives beat independent (deep kernel)"),
    ("sun:dcgp", "sun:cgp", "H5  deep kernel beats plain kernel"),
    ("sun:gp-indep", "random", "H6  plain GP-BO beats random search (Reagen et al.)"),
    ("sun:dcgp-ted", "sun:dcgp", "H7  TED initial set helps DCGP (BOOM-Explorer idea)"),
]))
""")

code(r"""
print("Phase 2 vs. Phase 1, and constraint handling")
display(tests([
    ("lc:basic", "random", "H8  adaptive sampling beats Phase 1 random sampling"),
    ("lc:basic", "phase1:S+R", "H9  the feedback loop beats one-shot Phase 1 prediction"),
    ("sun:dcgp", "phase1:S+R", "H9' (Sun DCGP)"),
]))
display(tests([
    ("lc:basic", "lc:basic-penalty", "H10 dropping failed runs beats the 10x penalty (L&C)"),
    ("sun:dcgp-drop", "sun:dcgp", "H10' dropping failed runs beats the 10x penalty (DCGP)"),
], spaces=["stencil2d", "backprop_weights3"]))
""")

md(r"""
## 8b. Liu & Carloni under their own protocol (small DB4HLS spaces)

The paper's case study is one design with 242 configurations and HLS budgets up to 120 (about 50% of the
space). Here the same protocol runs on the four DB4HLS spaces closest to that size: exact sequential TED for
basic-ST (Algorithm 2, feasible at this size), initial sets m ∈ {10, 20, 30} (the paper sweeps 10 to 60; its best
m was 10 to 40), budgets 20 to 120, and the best m chosen per budget as in their Tables 4 and 5. 10 trials per
setting (the paper averages 100), so the values are mean ADRS over 10 trials.
""")

code(r"""
pp = A.paper_protocol_runs()
print("Table 3 analogue: mean HLS runs to recover the exact Pareto set (share of trials that did, within 120)")
display(A.paper_table3(pp))
print("Table 4 analogue: best of state-of-the-art / basic / basic-ST per budget (mean ADRS %)")
display(A.paper_best_per_budget(["state-of-the-art", "basic", "basic-ST"], pp).T)
print("Table 5 analogue: extreme vs extreme-RT")
display(A.paper_best_per_budget(["extreme", "extreme-RT"], pp).T)
print("Mean ADRS (%) per variant, best m per budget")
display(A.paper_mean_adrs(pp)[[20, 30, 40, 50, 60, 80, 100, 120]])
""")

md(r"""
**Selection-rule check on `backprop_weights3`.** Algorithm 1 builds the predicted Pareto set over all of K,
while the main grid builds it over unsynthesised settings only. Re-running `lc:basic` with the paper's rule
(`lc:basic-allfront`, 5 seeds) gives the same per-seed results (median ADRS at 439 evaluations: 37.5 vs 55.7 on the
same seeds, driven by one seed; random search: 17.3). The stall is therefore not an implementation artefact. The
stalled runs never find designs below 20 to 36 cycles while the true front reaches 4 cycles: a random forest
cannot predict a latency below the best one in its training set, and the RF variants pick from the predicted front
with no exploration term, so the low-latency end of the front is never proposed.
""")

code(r"""
from dse.data import load_space
from dse.metrics import SpaceEvaluator
sp = load_space(365); ev = SpaceEvaluator(sp.Y, sp.feasible)
rows = []
for m in ["lc:basic", "lc:basic-allfront", "random"]:
    for s in range(5):
        f = A.TRACES / sp.name / m.replace(":", "__") / f"seed{s:02d}.npz"
        if f.exists():
            h = np.load(f)["history"]
            rows.append({"method": m, "seed": s, **{f"ADRS@{k}": ev.score(sp.Y[h[:k]])["adrs"] for k in (100, 200, 439)}})
display(pd.DataFrame(rows).pivot(index="seed", columns="method").round(1))
""")

md(r"""
## 8c. Sun et al. under their own protocol (48 evaluations)

Sun et al. initialise with 8 random configurations, run at most 40 BO steps, report mean ADRS over 10 runs and
normalise it to a one-shot ANN regression model (their Table 1). The first 48 entries of every Sun trace are exactly
that protocol (no early stopping). The one-shot baseline is the Phase 1 S+R model given the same 48 runs: 24 random
training samples, then 24 syntheses of its predicted Pareto layers. "Independent GP" stands in for their FPL18
baseline (independent per-objective GPs; FPL18 is also multi-fidelity, which DB4HLS cannot support).

Paper, averaged over 6 benchmarks: normalised ADRS FPL18 0.51, CGP 0.39, DCGP 0.34; normalised std of ADRS 0.47,
0.16, 0.16; DCGP better than CGP on all six (12.8% on average); convergence after about 30 steps.
""")

code(r"""
print("Table 1 analogue: ADRS after 48 evaluations; normalised to the one-shot baseline (= 1.00)")
display(A.sun_table1())
display(A.sun_tests())
print("Mean ADRS after 10/20/30/40 BO steps")
display(A.sun_convergence())
""")

md(r"""
## 8d. HyperMapper 2.0 (Nardi et al., MASCOTS 2019)

**Method (their Algorithm 1).** Synthesise N random configurations (warm-up). Then, for a few active-learning
iterations: fit one random-forest regressor per objective and a random-forest classifier for "does this configuration
synthesise?", discard the configurations the classifier predicts to fail, compute the predicted Pareto front of the
remaining *unsynthesised* configurations (the "Pareto wall"), and synthesise up to M of them, topping up with random
configurations when the front is smaller than M.

**Protocol.** The paper uses 1000 warm-up samples and 5 iterations of about 100 (about 1500 in total, which is 2% of its
smallest benchmark). We keep that split (2/3 warm-up, 1/3 over 5 iterations) on the 2% budget used throughout
this notebook, with 10 seeds. `hm:hm1` is the same loop without the classifier, which is the paper's HyperMapper 1.0
comparison. `random@x8` is random search given 8 times the budget, to measure how many more samples it needs.

**The paper's claims.**
1. HyperMapper 2.0 finds Pareto fronts as good as or better than the random-sampling baseline with far fewer
   samples (8x on most benchmarks, 1.5x and 2.5x on the others).
2. The feasibility classifier improves the result: without it the search "focuses on seemingly promising but
   unrealistic points" that fail.
""")

code(r"""
print("Median ADRS (%) at the 2% budget; p-values are one-sided Mann-Whitney tests over 10 seeds")
display(A.hm_table(df).T)
print("Claim 1: random-search evaluations needed to reach HyperMapper 2.0's median ADRS")
display(A.hm_sample_efficiency(df))
print("Claim 2: share of synthesised configurations that failed")
display(A.hm_failed_runs())
A.plot_curves(df, ["random", "phase1:S+R", "lc:basic-ST", "hm:hm1", "hm:hm2"])
plt.suptitle("HyperMapper vs. random search, Phase 1 and Liu & Carloni (ADRS vs. HLS runs)", y=1.03); plt.show()
""")

md(r"""
**Result.** Claim 1 reproduces on all three spaces: HyperMapper 2.0 beats random search on every space (p < 0.001), and
random search needs 7.5x (`aes_notable`), 2.7x (`backprop_weights3`) and 6.0x (`stencil2d`) more evaluations to reach the
same median ADRS, inside the paper's 1.5x to 8x range. Claim 2 does not: with and without the classifier the results are
the same (p = 0.52 / 0.46 / 0.59). The mechanism behind the claim is missing in DB4HLS. In the paper's Spatial compiler, a
configuration that does not fit the FPGA still gets performance and area estimates, and these can look attractive, so an
unconstrained search chases them. In DB4HLS a failed synthesis has no objective values, so the regressors never see failed
points as attractive. Even without the classifier only 3.6% of the active-learning picks on `stencil2d` fail (2.5% with it),
against 47% of the space.
""")

md(r"""
## 9. Cost
Median wall-clock minutes per run (shared machine, so indicative only). With DB4HLS lookups the "HLS" cost is zero;
in a real flow each evaluation is a Vivado HLS run (minutes to an hour), which dwarfs every method's own overhead.
""")

code(r"""
display(A.runtime_table(df))
""")

md(r"""
## 10. Findings

Medians over seeds (10 per method; 5 for `dgp-indep`, `dcgp-ted`, `dcgp-drop`); "2%" = 246 / 439 / 251 evaluations on
aes / backprop / stencil. p-values are the one-sided Mann–Whitney tests of Section 8.

| median ADRS (%) at 2% | aes_notable | backprop_weights3 | stencil2d |
|---|---|---|---|
| Random search (Phase 1 sampling) | 0.52 | 17.2 | 81.3 |
| Phase 1 one-shot (S+R) | 0.18 | **12.4** | 45.8 |
| L&C basic (RF) | 0.53 | 40.2 | 21.8 |
| L&C basic-ST (RF + TED) | 1.48 | 41.2 | **14.1** |
| L&C state-of-the-art (GPR) | **0.02** | 41.9 | 103.4 |
| Sun CGP | 0.06 | 12.9 | 80.5 |
| Sun DCGP | 0.03 | 15.0 | 107.9 |
| GP, independent (Reagen-style) | 0.04 | 14.1 | 82.2 |
| HyperMapper 2.0 | 0.10 | **8.2** | 20.7 |

1. **No method wins on every space; the ranking flips with the space.** On `aes_notable` (no failed runs, smooth
   front) every GP-based method is far ahead: L&C GPR 0.02 vs RF 0.53 (p < 0.001), Sun DCGP 0.03 vs random 0.52
   (p = 0.002). On `stencil2d` (47% failed runs) the RF variants of Liu & Carloni win (basic-ST 14.1, basic 21.8 vs
   random 81.3, p ≤ 0.001) and every GP method is at or worse than random (GPR 103, DCGP 108). Liu & Carloni's
   "RF beats GPR" (H1) holds on `stencil2d` (p = 0.001), is reversed on `aes_notable`, and is a tie on `backprop`.
2. **Constraint handling matters more than the model.** Sun et al.'s 10× penalty for failed runs, applied to L&C basic,
   raises its `stencil2d` ADRS from 21.8 to 327 (p < 0.001), 4× worse than random: the penalised points sit in the
   low-latency corner where the true front lies, and the surrogate learns to avoid it. Inside DCGP, dropping failed runs
   instead of penalising them improves the median from 108 to 59 on `stencil2d`, though with 5 vs 10 seeds this is
   not significant (p = 0.13). This is the most likely reason the Sun models underperform on `stencil2d`.
3. **Phase 2 does not uniformly beat Phase 1.** Iterative refinement beats Phase 1 random sampling on `stencil2d`
   (L&C basic vs random p = 0.001) and edges the Phase 1 one-shot model there (21.8 vs 45.8, p = 0.052). On `backprop`
   every L&C variant stalls near 40% ADRS, worse than both random search (17.2, p = 0.001) and the Phase 1 one-shot
   model (12.4, p = 0.002). The Sun GP methods reach 13–15% on `backprop`, on par with Phase 1 one-shot (DCGP vs S+R
   p = 0.88), not better.
4. **Bayesian optimisation helps most at small budgets, and the gap closes by 2%.** On `backprop` at 100 evaluations
   DCGP reaches 26.3 vs 57.8 for L&C basic (p = 0.001) and 36.2 for random (p = 0.11, a trend). By 2% random, Phase 1
   and the Sun variants all sit between 12 and 17.
5. **The Sun et al. modelling claims are not reproduced on these spaces.** Correlated vs independent objectives (H4):
   no difference on any space (CGP vs independent GP p = 0.58 / 0.31 / 0.74). Deep kernel vs plain kernel (H5): a trend
   at 100 evaluations on `backprop` (26.3 vs 36.0, p = 0.06), none at 2%. Plain GP-BO in the style of Reagen et al.
   beats random only on `aes_notable` (p < 0.001; `backprop` p = 0.09; `stencil2d` none).
6. **TED initial sampling is a weak effect.** On `stencil2d` basic-ST has the best median at 2% (14.1 vs 21.8 for basic)
   but the difference is not significant (p = 0.46), and on `backprop` there is none (p = 0.66). At small budgets the
   random-initialised extreme-RT beats basic-ST at 100 evaluations (p = 0.02). TED as DCGP's initial set (the
   BOOM-Explorer idea, H7) shows no significant gain (p = 0.48 on `stencil2d`).
7. **Hypervolume ratio saturates** (≥ 0.98 for almost every method on `aes_notable` and `backprop`), so ADRS and
   front recall are the discriminating metrics here.
8. **Cost.** Random search and the Phase 1 model take seconds to a minute per run; L&C RF takes 8–28 minutes and GPR
   up to 39 minutes on CPU; the Sun GP variants take 10–60 minutes per run on a T4 GPU (float64). With real HLS runs
   (minutes to an hour each) this overhead is small next to the evaluations it saves, but on a lookup database it is
   the dominant cost.

9. **Under the paper's own protocol (Section 8b) most Liu & Carloni conclusions do reproduce.** On the small
   spaces, RF beats GPR on 3 of 4 (e.g. `aes_expandEncKey` at 60 runs: basic-ST 0.23 vs GPR 22.4 mean ADRS,
   p = 0.001; GPR recovers the exact front in only 50 to 70% of trials vs 100% for every RF variant), but not on
   `take_difference_backprop`, where GPR is best. Exact sequential TED makes basic-ST the best of the basic family at
   almost every budget on three of four spaces and the fastest to the exact front on `aes_expandEncKey` (47 vs 83
   runs), so TED's benefit appears once the paper's sequential TED and budget fraction are used. Unlike the paper,
   basic-ST also wins at small budgets. extreme-RT beats extreme at most budgets on three of four spaces, as in the
   paper's Table 5. Differences are significant only on `aes_expandEncKey`; with 10 trials the other spaces show
   trends. The conclusions therefore hold in the paper's regime (small space, large budget fraction) and weaken
   at 2% budgets on the 12k to 22k point spaces, where the RF's inability to extrapolate (Section 8b) dominates.

10. **Under its own protocol (Section 8c) Sun et al. reproduces less well than Liu & Carloni.** After 48
   evaluations CGP beats the one-shot baseline only on `aes_notable` (normalised mean ADRS 0.33 vs the paper's 0.39,
   p = 0.005; std 0.13 vs the paper's 0.16). DCGP shows a trend there (0.71, p = 0.08) and on `backprop` by median
   (54 vs 84, p = 0.09), but its mean is worse on `backprop` (1.61) because of outlier seeds. Neither beats the
   baseline on `stencil2d`. DCGP never beats CGP significantly (paper: on all six benchmarks), and modelling the
   objectives as correlated never beats independent GPs; with the deep kernel the independent model is better on
   all three spaces (`backprop` 0.46 vs 1.61). Convergence by about 30 steps holds on `aes_notable` only. Likely
   reasons: the multi-fidelity part of the method cannot run on DB4HLS (HLS reports only), the 1000-500-50 deep
   kernel is heavily over-parameterised for 8 to 48 points (hence the unstable seeds), and the 10x penalty for failed
   runs hurts on `stencil2d` (dropping failed runs gives the best Sun result there, 0.87). The EIPV-vs-MES
   acquisition ablation was not run.
11. **HyperMapper 2.0 (Section 8d) reproduces best.** Its main claim, far fewer samples than random search, holds on
   all three spaces (p < 0.001): random search needs 2.7x to 7.5x more evaluations, inside the paper's 1.5x to 8x range.
   It is also the best method on `backprop_weights3` (8.2 vs 12.4 for the Phase 1 model and 17.2 for random search) and
   beats the Phase 1 model on all three spaces. Its random warm-up avoids the stall that hurts the Liu & Carloni RF
   variants on `backprop`. Its second claim (the feasibility classifier helps) does not reproduce, because failed DB4HLS
   runs carry no objective values, so the problem the classifier solves does not arise.
12. **Which paper is more reproducible.** HyperMapper 2.0's main conclusion holds on all three Phase 1 spaces with
   numbers close to the paper's. Liu & Carloni's protocol can be recreated in full on DB4HLS, and three of its four
   conclusions hold under it (significantly on one space, as trends on the others), but they weaken on the large spaces.
   Sun et al.'s protocol can only be recreated in part, and its two new contributions (correlated objectives, deep kernel)
   do not reproduce on any of the three spaces. Only its generic claim, that GP-based BO beats one-shot regression,
   holds, on one space. One caveat: HyperMapper's main claim is a comparison with random search, which is an easier bar
   than Liu & Carloni's method-against-method comparisons.

**Take-away for the survey.** The Phase 2 methods do deliver sample efficiency, but conditionally: GP-based BO is
best on a well-behaved space, the RF-based iterative refinement of Liu & Carloni is most robust when many configurations
fail, and how failed runs enter the surrogate decides more of the outcome than the choice between RF, GP, correlated GP
or deep-kernel GP. Neither paper's headline modelling claim holds uniformly across the three DB4HLS spaces.

## 11. Deviations from the original papers and limitations

- **Evaluator.** DB4HLS lookups replace live Vivado HLS runs. Results are exact, but we cannot generate designs
  outside the database.
- **Liu & Carloni.** On the 12k to 22k point spaces randomised TED replaces sequential TED for basic-ST's initial set
  (memory); the small-space paper protocol (Section 8b) uses exact sequential TED. The TED kernel width uses the
  median heuristic rather than σ = 0.1; failed runs are excluded from training (not discussed in the paper). The
  main grid builds the predicted Pareto set over unsynthesised settings; the paper's rule (over all of K) was
  checked on `backprop_weights3` and gives the same results. The paper protocol uses m ∈ {10, 20, 30} and 10
  trials instead of m ∈ {10, ..., 60} and 100 trials.
- **Sun et al.** Single fidelity (DB4HLS has HLS reports only), two objectives (no power), no early stopping, budgets far
  above the paper's 8 + 40 steps so all methods share one protocol, and EIPV maximised by enumerating the finite space.
- **Sun et al. protocol (Section 8c).** The one-shot baseline is the Phase 1 S+R model, not their ANN/boosting
  models; FPL18 is represented by an independent single-fidelity GP; no tree-based pruning of the space.
- **HyperMapper 2.0.** Budget scaled to 2% of each space with the paper's 2/3 warm-up split and 5 iterations; no
  prior knowledge (uniform warm-up, the paper's default without expert input); regressors trained on successful runs
  only; random forest settings from the paper's best classifier configuration and HyperMapper's default regressor; the
  baseline is plain random search, not Spatial's expert-pruned random search.
- **Phase 1 baseline.** Uses the Phase 1 notebook's `LeeBrooksRegression` unchanged, with a 50/50 split of the budget
  between random training samples and synthesising its predicted fronts.
- **Scope.** Three spaces; `aes_notable` is easy (random search reaches < 1% ADRS), so conclusions rest mainly on
  `stencil2d` and `backprop_weights3`.
""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebooks/phase_2/db4hls_active_learning_bo.ipynb")
print("written")
