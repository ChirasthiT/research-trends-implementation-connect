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
    """Metric of every (method, seed) after exactly k evaluations. Runs with a smaller budget than k
    (e.g. the 48-run Sun-protocol baseline) are left out."""
    d = df[df.space == space]
    long_enough = d.groupby(["method", "seed"]).evals.transform("max") >= k
    d = d[long_enough & (d.evals <= k)]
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


# ---------------------------------------------------------------------------------------------
# Liu & Carloni paper protocol on small DB4HLS spaces (their Tables 3-5)

PAPER_SPACES = {442: "aes_expandEncKey", 444: "stencil2d (small)", 384: "init_radix_sort",
                447: "take_difference_backprop"}
PAPER_VARIANTS = ["state-of-the-art", "basic", "basic-ST", "extreme", "extreme-RT"]
PAPER_BUDGETS = list(range(20, 130, 10))


@lru_cache(maxsize=None)
def paper_protocol_runs() -> pd.DataFrame:
    """ADRS of every paper-protocol run at budgets 20..120 (only budgets > m, as in the paper)."""
    rows = []
    for cs, label in PAPER_SPACES.items():
        sp = load_space(cs)
        ev = SpaceEvaluator(sp.Y, sp.feasible)
        root = TRACES / sp.name
        for v in PAPER_VARIANTS:
            for mdir in sorted(root.glob(f"lc__{v}@m*")):
                m = int(mdir.name.split("@m")[1])
                for tf in sorted(mdir.glob("seed*.npz")):
                    h = np.load(tf)["history"]
                    bs = [b for b in PAPER_BUDGETS if b > m and b <= len(h)]
                    for r in ev.curve(sp.Y[h], sp.feasible[h], bs):
                        rows.append({"space": label, "n": sp.n, "variant": v, "m": m,
                                     "trial": int(tf.stem[4:]), "budget": r["evals"], "adrs": r["adrs"]})
                    # HLS runs needed to recover the exact Pareto set (Table 3), capped at 120
                    full = ev.curve(sp.Y[h], sp.feasible[h], list(range(m + 1, len(h) + 1)))
                    hit = next((r["evals"] for r in full if r["adrs"] <= 1e-9), np.nan)
                    rows.append({"space": label, "n": sp.n, "variant": v, "m": m, "trial": int(tf.stem[4:]),
                                 "budget": -1, "adrs": hit})
    return pd.DataFrame(rows)


def paper_table3(df=None) -> pd.DataFrame:
    """Mean HLS runs to find the exact Pareto set (share of trials that found it within 120)."""
    df = paper_protocol_runs() if df is None else df
    d = df[df.budget == -1]
    g = d.groupby(["space", "variant", "m"]).adrs
    t = pd.DataFrame({"mean runs": g.mean().round(0), "found": g.apply(lambda s: s.notna().mean())})
    t["cell"] = [f"{r['mean runs']:.0f} ({r['found']:.0%})" if r["found"] > 0 else "> 120"
                 for _, r in t.iterrows()]
    return t["cell"].unstack("m")


def paper_best_per_budget(variants, df=None) -> pd.DataFrame:
    """Their Tables 4/5: for every budget, the method (and m) with the lowest mean ADRS."""
    df = paper_protocol_runs() if df is None else df
    d = df[(df.budget > 0) & df.variant.isin(variants)]
    mean = d.groupby(["space", "budget", "variant", "m"]).adrs.mean().reset_index()
    best = mean.loc[mean.groupby(["space", "budget"]).adrs.idxmin()]
    best["cell"] = [f"{r.variant} m={r.m}: {r.adrs:.2f}" for r in best.itertuples()]
    return best.pivot(index="space", columns="budget", values="cell")


def paper_mean_adrs(df=None, m=None) -> pd.DataFrame:
    """Mean ADRS per space x variant x budget (best m per cell if m is None, as in the paper)."""
    df = paper_protocol_runs() if df is None else df
    d = df[df.budget > 0]
    mean = d.groupby(["space", "variant", "m", "budget"]).adrs.mean().reset_index()
    if m is not None:
        out = mean[mean.m == m]
    else:
        out = mean.groupby(["space", "variant", "budget"]).adrs.min().reset_index()
    return out.pivot_table(index=["space", "variant"], columns="budget", values="adrs").round(2)


# ---------------------------------------------------------------------------------------------
# Sun et al. paper protocol: 8 random initial samples + 40 BO steps = 48 evaluations, mean ADRS over
# runs normalised to a one-shot regression baseline (their ANN; here the Phase 1 S+R model with a
# 48-run budget: 24 random training samples + 24 predicted-Pareto syntheses).

SUN_BASELINE = "phase1:S+R@b48"
SUN_METHODS = [SUN_BASELINE, "random", "sun:gp-indep", "sun:cgp", "sun:dgp-indep", "sun:dcgp",
               "sun:dcgp-ted", "sun:dcgp-drop"]
LABELS.update({SUN_BASELINE: "Phase 1 one-shot, 48-run budget", "lc:basic-allfront": "L&C basic, paper's front rule"})


@lru_cache(maxsize=None)
def sun_protocol_runs(k: int = 48) -> pd.DataFrame:
    rows = []
    for cs, name in PHASE1_SPACES.items():
        sp = load_space(cs)
        ev = SpaceEvaluator(sp.Y, sp.feasible)
        for m in SUN_METHODS:
            for tf in sorted((TRACES / name / m.replace(":", "__")).glob("seed*.npz")):
                h = np.load(tf)["history"]
                for kk in (18, 28, 38, k):  # 10, 20, 30, 40 BO steps
                    rows.append({"space": name, "method": m, "seed": int(tf.stem[4:]), "evals": kk,
                                 "adrs": ev.score(sp.Y[h[:kk]])["adrs"]})
    return pd.DataFrame(rows)


def sun_table1(df=None, k: int = 48) -> pd.DataFrame:
    """Analogue of their Table 1: mean ADRS and its std, both normalised to the one-shot baseline."""
    df = sun_protocol_runs(k) if df is None else df
    d = df[df.evals == k]
    g = d.groupby(["space", "method"]).adrs
    t = pd.DataFrame({"seeds": g.size(), "mean ADRS": g.mean(), "median ADRS": g.median(), "std": g.std(ddof=0)})
    base = t.xs(SUN_BASELINE, level="method")
    t["normalised ADRS"] = t["mean ADRS"] / base["mean ADRS"].reindex(t.index.get_level_values(0)).to_numpy()
    t["normalised std"] = t["std"] / base["std"].reindex(t.index.get_level_values(0)).to_numpy()
    t = t.reset_index()
    t["method"] = pd.Categorical(t["method"], SUN_METHODS, ordered=True)
    t = t.sort_values(["space", "method"])
    t["method"] = t["method"].map(lambda m: LABELS.get(m, m))
    return t.set_index(["space", "method"]).drop(columns="std").round(2)


def sun_tests(df=None, k: int = 48) -> pd.DataFrame:
    df = sun_protocol_runs(k) if df is None else df
    d = df[df.evals == k]
    pairs = [("sun:cgp", SUN_BASELINE, "CGP beats one-shot regression"),
             ("sun:dcgp", SUN_BASELINE, "DCGP beats one-shot regression"),
             ("sun:dcgp", "sun:cgp", "DCGP beats CGP"),
             ("sun:cgp", "sun:gp-indep", "correlated beats independent (plain kernel)"),
             ("sun:dcgp", "sun:dgp-indep", "correlated beats independent (deep kernel)"),
             ("sun:gp-indep", SUN_BASELINE, "independent GP (FPL18 stand-in) beats one-shot")]
    rows = []
    for space in PHASE1_SPACES.values():
        for a, b, claim in pairs:
            va = d[(d.space == space) & (d.method == a)].adrs.to_numpy()
            vb = d[(d.space == space) & (d.method == b)].adrs.to_numpy()
            p = mannwhitneyu(va, vb, alternative="less").pvalue if len(va) >= 3 and len(vb) >= 3 else np.nan
            rows.append({"space": space, "claim": claim, "mean A": va.mean(), "mean B": vb.mean(),
                         "median A": np.median(va), "median B": np.median(vb), "p (A better)": p,
                         "n": f"{len(va)}/{len(vb)}"})
    return pd.DataFrame(rows).round(3)


def sun_convergence(df=None) -> pd.DataFrame:
    """Mean ADRS after 10/20/30/40 BO steps (the paper reports convergence after about 30)."""
    df = sun_protocol_runs() if df is None else df
    d = df[df.method.isin(["sun:cgp", "sun:dcgp"])]
    t = d.groupby(["space", "method", "evals"]).adrs.mean().unstack("evals").round(2)
    t.columns = [f"{c - 8} steps" for c in t.columns]
    return t


# ---------------------------------------------------------------------------------------------
# HyperMapper 2.0 (Nardi et al., MASCOTS'19) on the Phase 1 spaces at 1%, 2% and 4% budgets
# ---------------------------------------------------------------------------------------------

HM_BUDGETS = {"1%": 0.01, "2%": 0.02, "4%": 0.04}
HM_SUFFIX = {"1%": "@1pct", "2%": "", "4%": "@4pct"}
HM_ROLES = {"HyperMapper 2.0": "hm:hm2", "HyperMapper 1.0": "hm:hm1",
            "Random search": "random", "Phase 1 one-shot (S+R)": "phase1:S+R"}
HM_RANDOM_LONG = {"1%": "random@x8", "2%": "random@x8", "4%": "random@x8-4pct"}
HM_METHODS = ["hm:hm2", "hm:hm1", "random", "phase1:S+R", "lc:basic-ST"]  # 2% comparison in the main notebook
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


def hm_table(df) -> pd.DataFrame:
    """Median ADRS at the 2% budget and the paper's two claims as one-sided Mann-Whitney tests."""
    rows = []
    for space in PHASE1_SPACES.values():
        k = budgets(space)["2%"]
        v = {m: _final(df, space, m, k) for m in HM_METHODS}
        rows.append({"space": space, "budget": k,
                     **{LABELS[m]: np.median(v[m]) for m in HM_METHODS},
                     "p: HM2 beats random": mannwhitneyu(v["hm:hm2"], v["random"], alternative="less").pvalue,
                     "p: HM2 beats HM1": mannwhitneyu(v["hm:hm2"], v["hm:hm1"], alternative="less").pvalue})
    return pd.DataFrame(rows).set_index("space").round(3)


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


def hm_run_all(workers: int = 24) -> None:
    """Run (or resume) every HyperMapper-notebook experiment; finished runs are skipped. About 5 minutes on 24 cores."""
    from .runner import run_grid
    spaces = list(PHASE1_SPACES)
    for b, frac in HM_BUDGETS.items():
        run_grid(spaces, [m + HM_SUFFIX[b] for m in HM_ROLES.values()], 10, frac, 0, workers)
    run_grid(spaces, ["random@x8"], 10, 0.16, 0, workers)
    run_grid(spaces, ["random@x8-4pct"], 10, 0.32, 0, workers)


def hm_curves(refresh: bool = False) -> pd.DataFrame:
    path = RESULTS / "hypermapper_curves.csv"
    if refresh or not path.exists():
        return summarise(methods=set(hm_all_methods()), out="hypermapper_curves.csv")
    return pd.read_csv(path)
