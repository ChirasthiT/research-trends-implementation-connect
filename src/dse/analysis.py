"""Tables, statistical tests and figures for the Phase 2 notebook."""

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
    "lc:state-of-the-art": "L&C state-of-the-art (GPR)",
    "lc:basic": "L&C basic (RF)",
    "lc:basic-ST": "L&C basic-ST (RF + TED)",
    "lc:extreme": "L&C extreme (RF, rand. select)",
    "lc:extreme-RT": "L&C extreme-RT (RF + rand. TED)",
    "lc:basic-penalty": "L&C basic, 10x penalty",
    "sun:gp-indep": "GP, independent (Reagen-style)",
    "sun:cgp": "Sun CGP (correlated)",
    "sun:dgp-indep": "Deep-kernel GP, independent",
    "sun:dcgp": "Sun DCGP (correlated + deep)",
    "sun:dcgp-ted": "DCGP + TED init",
    "sun:dcgp-drop": "DCGP, failed runs dropped",
}

# Validated categorical palette (light), assigned in fixed order within each figure.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
BASELINE_STYLE = {
    "random": dict(color="#8a8984", linestyle="--"),
    "phase1:S+R": dict(color="#52514e", linestyle=":"),
}


def load_curves(refresh: bool = False) -> pd.DataFrame:
    path = RESULTS / "curves.csv"
    if refresh or not path.exists():
        return summarise()
    return pd.read_csv(path)


@lru_cache(maxsize=None)
def _space_size(space: str) -> int:
    return load_space({v: k for k, v in PHASE1_SPACES.items()}[space]).n


def budgets(space: str) -> dict[str, int]:
    n = _space_size(space)
    return {"50": 50, "100": 100, "200": 200, "1%": int(round(0.01 * n)), "2%": int(round(0.02 * n))}


def at_budget(df: pd.DataFrame, space: str, k: int) -> pd.DataFrame:
    """Metric of every (method, seed) after exactly k evaluations (or its last point if shorter)."""
    d = df[(df.space == space) & (df.evals <= k)]
    return d.sort_values("evals").groupby(["method", "seed"]).tail(1)


def checkpoint_table(df: pd.DataFrame, metric: str = "adrs", methods=None) -> pd.DataFrame:
    """Median [IQR] of a metric per space x method x budget."""
    rows = []
    for space in df.space.unique():
        for bname, k in budgets(space).items():
            d = at_budget(df, space, k)
            for m, g in d.groupby("method"):
                if methods and m not in methods:
                    continue
                v = g[metric].to_numpy()
                rows.append({"space": space, "budget": bname, "method": LABELS.get(m, m),
                             "median": np.median(v), "q1": np.percentile(v, 25), "q3": np.percentile(v, 75),
                             "seeds": len(v)})
    t = pd.DataFrame(rows)
    t["cell"] = t.apply(lambda r: f"{r['median']:.2f} [{r['q1']:.2f}, {r['q3']:.2f}]", axis=1)
    order = ["50", "100", "200", "1%", "2%"]
    out = t.pivot_table(index=["space", "method"], columns="budget", values="cell", aggfunc="first")
    return out[[c for c in order if c in out.columns]]


def compare(df, space, k, a, b, metric="adrs", lower_is_better=True) -> dict:
    """One-sided Mann-Whitney U: is method a better than method b at budget k?"""
    d = at_budget(df, space, k)
    va = d[d.method == a][metric].to_numpy()
    vb = d[d.method == b][metric].to_numpy()
    if len(va) < 3 or len(vb) < 3:
        return {"space": space, "budget": k, "A": a, "B": b, "median A": np.nan, "median B": np.nan, "p (A better)": np.nan}
    alt = "less" if lower_is_better else "greater"
    p = mannwhitneyu(va, vb, alternative=alt).pvalue
    return {"space": space, "budget": k, "A": a, "B": b, "median A": np.median(va), "median B": np.median(vb),
            "p (A better)": p, "n": f"{len(va)}/{len(vb)}"}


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


def runtime_table(df: pd.DataFrame) -> pd.DataFrame:
    d = df.groupby(["space", "method", "seed"]).seconds.first().reset_index()
    t = d.groupby(["space", "method"]).seconds.median().unstack("space") / 60.0
    t.index = [LABELS.get(m, m) for m in t.index]
    return t.round(1)
