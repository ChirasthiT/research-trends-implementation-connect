"""Tables, statistical tests and figures for the HyperMapper 2.0 notebook."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from .data import PHASE1_SPACES, load_space
from .metrics import SpaceEvaluator, unique_front
from .runner import RESULTS, TRACES, summarise

LABELS = {
    "random": "Random search (Phase 1 sampling)",
    "phase1:S+R": "Phase 1 one-shot (Lee & Brooks S+R)",
    "hm:hm2": "HyperMapper 2.0 (with feasibility classifier)",
    "hm:hm1": "HyperMapper 1.0 (no feasibility classifier)",
    "random@x8": "Random search, 8x budget",
}

# Validated categorical palette (light), assigned in fixed order within each figure.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
BASELINE_STYLE = {
    "random": dict(color="#8a8984", linestyle="--"),
    "phase1:S+R": dict(color="#52514e", linestyle=":"),
}


@lru_cache(maxsize=None)
def _space_size(space: str) -> int:
    return load_space({v: k for k, v in PHASE1_SPACES.items()}[space]).n


def budgets(space: str) -> dict[str, int]:
    """Budget markers drawn on the curve plots."""
    n = _space_size(space)
    return {"1%": int(round(0.01 * n)), "2%": int(round(0.02 * n))}


def plot_curves(df, methods, metric="adrs", axes=None, logy=True, ylabel="ADRS (%)"):
    """Median curve with interquartile band, one panel per space."""
    import matplotlib.pyplot as plt

    spaces = [s for s in PHASE1_SPACES.values() if s in set(df.space)]
    if axes is None:
        _, axes = plt.subplots(1, len(spaces), figsize=(5.2 * len(spaces), 4.2), squeeze=False)
        axes = axes[0]
    colour_iter = iter(SERIES)
    styles = {m: BASELINE_STYLE.get(m) or dict(color=next(colour_iter), linestyle="-") for m in methods}
    for ax, space in zip(axes, spaces):
        d = df[(df.space == space) & df.method.isin(methods)]
        for m in methods:
            g = d[d.method == m].groupby("evals")[metric]
            if g.ngroups == 0:
                continue
            q = g.quantile([0.25, 0.5, 0.75]).unstack()
            st = styles[m]
            ax.plot(q.index, q[0.5], lw=2, label=LABELS.get(m, m), **st)
            ax.fill_between(q.index, q[0.25], q[0.75], color=st["color"], alpha=0.12, lw=0)
        for name, k in budgets(space).items():
            if name.endswith("%"):
                ax.axvline(k, color="#c3c2b7", lw=1)
                ax.text(k, 1.0, f" {name}", transform=ax.get_xaxis_transform(), va="top", fontsize=9, color="#52514e")
        if logy:
            ax.set_yscale("log")
        ax.set_title(space)
        ax.set_xlabel("HLS runs (evaluations)")
        ax.grid(alpha=0.3, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel(ylabel)
    axes[-1].legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
    return axes


def plot_fronts(space: str, methods, seed: int = 0, ax=None):
    """True Pareto front, all feasible designs, and the front each method found (one seed)."""
    import matplotlib.pyplot as plt

    cs = {v: k for k, v in PHASE1_SPACES.items()}[space]
    sp = load_space(cs)
    ev = SpaceEvaluator(sp.Y, sp.feasible)
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 4.8))
    Yf = sp.Y[sp.feasible]
    ax.scatter(Yf[:, 0], Yf[:, 1], s=4, color="#d9d8d3", label="all feasible designs", rasterized=True)
    T = ev.true_front
    ax.step(T[:, 0], T[:, 1], where="post", color="#0b0b0b", lw=1.5, label="true Pareto front")
    colour_iter = iter(SERIES)
    for m in methods:
        f = TRACES / space / m.replace(":", "__") / f"seed{seed:02d}.npz"
        if not f.exists():
            continue
        h = np.load(f)["history"]
        F = unique_front(sp.Y[h][sp.feasible[h]])
        st = BASELINE_STYLE.get(m) or dict(color=next(colour_iter))
        ax.plot(F[:, 0], F[:, 1], marker="o", ms=5, lw=1, color=st["color"],
                linestyle=st.get("linestyle", "-"), label=LABELS.get(m, m))
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("average latency (cycles)"); ax.set_ylabel("LUTs")
    ax.set_title(f"{space}: fronts found (seed {seed}, full budget)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    return ax


# ---------------------------------------------------------------------------------------------
# HyperMapper 2.0 (Nardi et al., MASCOTS'19) on the Phase 1 spaces at 1%, 2% and 4% budgets
# ---------------------------------------------------------------------------------------------

HM_BUDGETS = {"1%": 0.01, "2%": 0.02, "4%": 0.04}
HM_SUFFIX = {"1%": "@1pct", "2%": "", "4%": "@4pct"}
HM_ROLES = {"HyperMapper 2.0": "hm:hm2", "HyperMapper 1.0": "hm:hm1",
            "Random search": "random", "Phase 1 one-shot (S+R)": "phase1:S+R"}
HM_RANDOM_LONG = {"1%": "random@x8", "2%": "random@x8", "4%": "random@x8-4pct"}
for _b, _sfx in HM_SUFFIX.items():
    for _label, _m in HM_ROLES.items():
        LABELS.setdefault(_m + _sfx, f"{_label}, {_b} budget" if _sfx else _label)


def hm_budget(space: str, b: str) -> int:
    return int(round(HM_BUDGETS[b] * _space_size(space)))


def _final(df, space, method, k):
    d = df[(df.space == space) & (df.method == method) & (df.evals == k)]
    return d.adrs.to_numpy()


def hm_summary(df, metric: str = "adrs") -> pd.DataFrame:
    """Phase 1-style summary: distribution over seeds of the final ADRS, per space, budget and method."""
    rows = []
    for space in PHASE1_SPACES.values():
        for b in HM_BUDGETS:
            k = hm_budget(space, b)
            for label, m in HM_ROLES.items():
                d = df[(df.space == space) & (df.method == m + HM_SUFFIX[b]) & (df.evals == k)][metric].to_numpy()
                if len(d) == 0:
                    continue
                rows.append({"space": space, "budget": b, "evaluations": k, "method": label,
                             "median": np.median(d), "mean": d.mean(), "std": d.std(ddof=0),
                             "q1": np.percentile(d, 25), "q3": np.percentile(d, 75), "max": d.max(), "seeds": len(d)})
    return pd.DataFrame(rows).set_index(["space", "budget", "method"]).round(2)


def hm_head_to_head(df) -> pd.DataFrame:
    """Median final ADRS, methods side by side (like Phase 1's head-to-head table)."""
    t = hm_summary(df)["median"].unstack("method")
    return t[list(HM_ROLES)]


def hm_tests(df) -> pd.DataFrame:
    """One-sided Mann-Whitney tests over seeds for the paper's claims, at every budget."""
    pairs = [("HyperMapper 2.0", "Random search", "C1  HM2 beats random search"),
             ("HyperMapper 2.0", "HyperMapper 1.0", "C2  feasibility classifier helps (HM2 beats HM1)"),
             ("HyperMapper 2.0", "Phase 1 one-shot (S+R)", "HM2 beats the Phase 1 model")]
    rows = []
    for space in PHASE1_SPACES.values():
        for b in HM_BUDGETS:
            k = hm_budget(space, b)
            for a, c, claim in pairs:
                va = _final(df, space, HM_ROLES[a] + HM_SUFFIX[b], k)
                vc = _final(df, space, HM_ROLES[c] + HM_SUFFIX[b], k)
                rows.append({"claim": claim, "space": space, "budget": b, "median A": np.median(va),
                             "median B": np.median(vc), "p (A better)": mannwhitneyu(va, vc, alternative="less").pvalue})
    return pd.DataFrame(rows).set_index(["claim", "space", "budget"]).sort_index().round(3)


def hm_sample_efficiency(df, budgets_=("2%",)) -> pd.DataFrame:
    """How many random-search evaluations reach HyperMapper 2.0's median ADRS
    (the paper reports 1.5x to 8x fewer samples than random search)."""
    rows = []
    for space in PHASE1_SPACES.values():
        for b in budgets_:
            k = hm_budget(space, b)
            target = np.median(_final(df, space, "hm:hm2" + HM_SUFFIX[b], k))
            med = df[(df.space == space) & (df.method == HM_RANDOM_LONG[b])].groupby("evals").adrs.median()
            hit = med[med <= target]
            n = int(hit.index.min()) if len(hit) else np.nan
            rows.append({"space": space, "budget": b, "HM2 evaluations": k, "HM2 median ADRS": target,
                         "random evaluations to match": n if len(hit) else f"> {int(med.index.max())}",
                         "ratio": n / k if len(hit) else np.nan})
    out = pd.DataFrame(rows).set_index(["space", "budget"] if len(budgets_) > 1 else "space")
    return out.drop(columns="budget", errors="ignore").round(2)


def hm_failed_runs(budgets_=("2%",), warmup_frac: float = 2 / 3) -> pd.DataFrame:
    """Share of synthesised configurations that failed, overall and in the active-learning phase."""
    rows = []
    for cs, space in PHASE1_SPACES.items():
        sp = load_space(cs)
        for b in budgets_:
            k = hm_budget(space, b)
            w = int(round(warmup_frac * k))
            for label in ["HyperMapper 2.0", "HyperMapper 1.0", "Random search"]:
                m = HM_ROLES[label] + HM_SUFFIX[b]
                tot, al = [], []
                for tf in sorted((TRACES / space / m.replace(":", "__")).glob("seed*.npz")):
                    h = np.load(tf)["history"][:k]
                    tot.append(100 * (~sp.feasible[h]).mean())
                    al.append(100 * (~sp.feasible[h[w:]]).mean())
                rows.append({"space": space, "budget": b, "method": LABELS.get(m, m) if len(budgets_) == 1 else label,
                             "failed, whole run (%)": np.mean(tot),
                             "failed, active-learning phase (%)": np.mean(al) if label != "Random search" else np.nan})
    idx = ["space", "budget", "method"] if len(budgets_) > 1 else ["space", "method"]
    return pd.DataFrame(rows).set_index(idx).drop(columns="budget", errors="ignore").round(1)


def hm_all_methods() -> list[str]:
    """Every run the HyperMapper notebook uses."""
    ms = [m + HM_SUFFIX[b] for b in HM_BUDGETS for m in HM_ROLES.values()]
    return ms + sorted(set(HM_RANDOM_LONG.values()))


def hm_run_all(hm_class, workers: int = 8, seeds: int = 10) -> None:
    """Run (or resume) every experiment of the HyperMapper notebook; finished runs are skipped.

    ``hm_class`` is the HyperMapper class defined in the notebook. HyperMapper runs take about a second
    each and run in this process; the baselines run in parallel on ``workers`` processes."""
    from .runner import run_grid, run_strategy
    spaces = list(PHASE1_SPACES)
    for b, frac in HM_BUDGETS.items():
        run_grid(spaces, ["random" + HM_SUFFIX[b], "phase1:S+R" + HM_SUFFIX[b]], seeds, frac, 0, workers)
    run_grid(spaces, ["random@x8"], seeds, 0.16, 0, workers)
    run_grid(spaces, ["random@x8-4pct"], seeds, 0.32, 0, workers)
    new = 0
    for cs, space in PHASE1_SPACES.items():
        for b in HM_BUDGETS:
            for feasibility, name in [(True, "hm:hm2"), (False, "hm:hm1")]:
                for seed in range(seeds):
                    new += run_strategy(hm_class(feasibility=feasibility), cs, name + HM_SUFFIX[b], seed,
                                        hm_budget(space, b))
    print(f"HyperMapper: {new} new runs, {len(PHASE1_SPACES) * len(HM_BUDGETS) * 2 * seeds - new} already done")


def hm_curves(refresh: bool = False) -> pd.DataFrame:
    path = RESULTS / "hypermapper_curves.csv"
    if refresh or not path.exists():
        return summarise(methods=set(hm_all_methods()), out="hypermapper_curves.csv")
    return pd.read_csv(path)
