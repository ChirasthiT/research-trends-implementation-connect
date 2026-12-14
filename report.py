"""
[NEW INFRASTRUCTURE] Tables, convergence graphs and comparisons built ONLY from the raw
per-run records (runs.csv) that run.py writes. Nothing here runs an optimizer or an LLM.

Library functions are used by run.py for its own summary. The command line builds the three
experiments of the reproduction from one or more result folders:

  A  original vs DB4HLS-adapted PEODSE prompt        python report.py --experiment A --dirs ...
  B  few-shot / CoT / OPRO / PEODSE (Figure 7)       python report.py --experiment B --dirs ...
  C  LLM4DSE vs GA / SA / ACO / loop / random        python report.py --experiment C --dirs ...

Only runs that FINISHED are in runs.csv (an interrupted run is written to partial_runs.csv and
never counted). Rows from different folders are combined only when their experiment identity
(dataset, budget, provider, model, memory, temperature policy ...) is compatible; otherwise the
report stops and says what differs.

Averages: runs are averaged inside each kernel first, then the kernel means are averaged, so a
kernel with more repetitions does not weigh more.
Relative improvement (%) = 100 * (Baseline ADRS - LLM ADRS) / Baseline ADRS  (negative = LLM worse).
No significance test is performed: a lower mean alone is not evidence of a real difference.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

import db4hls

LABELS = {
    "llm_best": "PEODSE (LLM4DSE best prompt)", "llm_opro": "OPRO", "llm_cot": "CoT",
    "llm_fewshot": "Few-shot", "loop_random": "Same loop, random answers (no LLM)",
    "ga": "Genetic algorithm (adapted EAExplorer)", "sa": "Simulated annealing (adapted SAExplorer)",
    "aco": "Ant colony (adapted ACOExplorer)", "random": "Random sampling",
}
COLORS = {"llm_best": "#2a78d6", "llm_opro": "#1baf7a", "llm_cot": "#eda100", "llm_fewshot": "#e87ba4",
          "loop_random": "#7d5fd3", "ga": "#eb6834", "sa": "#0e8a8a", "aco": "#a0522d", "random": "#8a8a85"}
X_LABEL = "Unique designs evaluated (DB4HLS lookups)"
ADRS_LABEL = "ADRS to true Pareto front (log, lower = better)"


# ---------------------------------------------------------------------------------------------
# Loading and compatibility
# ---------------------------------------------------------------------------------------------
def load_runs(dirs):
    """Read runs.csv of several folders. Rows without an experiment identity (config_id) come
    from the first version of the project and are NOT used: their settings cannot be verified."""
    frames = []
    for d in dirs:
        path = os.path.join(d, "runs.csv")
        if os.path.exists(path):
            frame = pd.read_csv(path)
            frame["source"] = d
            frames.append(frame)
    if not frames:
        return pd.DataFrame()
    runs = pd.concat(frames, ignore_index=True)
    if "config_id" not in runs:
        return runs.iloc[0:0]
    runs = runs[runs["config_id"].notna()]
    return runs.drop_duplicates("config_id", keep="first").reset_index(drop=True)   # same experiment found twice


def check_compatible(runs, fields):
    """Stop (ValueError) if the selected rows disagree on a setting that changes what a result means."""
    for field in fields:
        if field in runs:
            values = sorted({str(v) for v in runs[field].dropna()})
            if len(values) > 1:
                raise ValueError(f"Incompatible experiments: '{field}' differs between runs: {values}")


def curve_of(row, budget):
    """ADRS curve of one run, as floats (NaN while no feasible design was found yet).
    A run that ended before the budget (e.g. ACO converged) keeps its last value: the algorithm's
    final answer does not change when it stops asking for designs. Such runs are counted separately."""
    values = [np.nan if v is None else v for v in json.loads(row["curve"])]
    return (values + [values[-1]] * budget)[:budget]


def mean_curve(group, budget):
    curves = np.array([curve_of(r, budget) for _, r in group.iterrows()], dtype=float)
    with np.errstate(all="ignore"):
        return np.nanmean(curves, axis=0)


# ---------------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------------
def kernel_table(runs, budget, series_col="series"):
    """One row per (kernel, series) with the statistics requested for the reproduction."""
    rows = []
    for (kernel, series), g in runs.groupby(["kernel", series_col], sort=False):
        curves = np.array([curve_of(r, budget) for _, r in g.iterrows()], dtype=float)
        finals = curves[:, -1]
        with np.errstate(all="ignore"):
            row = {"kernel": kernel, "series": series, "runs_completed": len(g),
                   "ADRS@25 %": 100 * np.nanmean(curves[:, min(24, budget - 1)]),
                   "ADRS@50 %": 100 * np.nanmean(curves[:, min(49, budget - 1)]),
                   f"ADRS@{budget} mean %": 100 * np.nanmean(finals),
                   "median %": 100 * np.nanmedian(finals), "std %": 100 * np.nanstd(finals),
                   "stopped_early_runs": int((g["evaluations"] < budget).sum()),
                   "mean_seconds": g["seconds"].mean()}
        if "llm_calls" in g and g["llm_calls"].notna().any():
            proposed = g["proposed"].sum()
            row.update({"LLM calls/run": g["llm_calls"].mean(),
                        "API requests (uncached, total)": g["api_requests"].sum() if "api_requests" in g else np.nan,
                        "invalid proposals %": 100 * (g["not_allowed"].sum() + g["unreadable"].sum()) / proposed if proposed else np.nan,
                        "duplicate proposals %": 100 * g["duplicates"].sum() / proposed if proposed else np.nan,
                        "fallback designs": int(g["fallback"].sum())})
        rows.append(row)
    return pd.DataFrame(rows)


def relative_improvement(baseline_adrs, llm_adrs):
    """100 * (Baseline - LLM) / Baseline; NaN (shown as n/a) if the baseline is 0 or unknown."""
    if baseline_adrs is None or not np.isfinite(baseline_adrs) or baseline_adrs == 0:
        return np.nan
    return 100.0 * (baseline_adrs - llm_adrs) / baseline_adrs


def overall_table(ktable, budget, llm_series=None):
    """Average over kernels of the per-kernel mean ADRS (same kernels for every series), plus
    how many kernels each series wins and, if `llm_series` is given, the relative improvement of
    that series over every other one (negative = worse)."""
    col = f"ADRS@{budget} mean %"
    wide = ktable.pivot(index="kernel", columns="series", values=col)
    wide = wide.dropna(axis=0, how="any")               # only kernels where every series has runs
    if wide.empty:
        return wide, pd.DataFrame()
    wins = {s: 0 for s in wide.columns}
    for kernel in wide.index:
        best = wide.loc[kernel].min()
        for s in wide.columns:
            if wide.loc[kernel, s] == best:
                wins[s] += 1                              # a tie counts as a win for each tied series
    overall = pd.DataFrame({"series": wide.columns, "overall mean ADRS %": wide.mean().values,
                            "kernels": len(wide), "kernels won (ties count)": [wins[s] for s in wide.columns]})
    if llm_series in wide.columns:
        ref = wide[llm_series].mean()
        overall["LLM rel. improvement over this series %"] = [
            np.nan if s == llm_series else relative_improvement(wide[s].mean(), ref) for s in wide.columns]
    return wide, overall


def write_tables(out, ktable, wide, overall, title, budget, notes=()):
    ktable.round(3).to_csv(os.path.join(out, "summary_per_kernel.csv"), index=False)
    overall.round(3).to_csv(os.path.join(out, "summary_overall.csv"), index=False)
    fmt = lambda df: df.round(2).to_markdown(index=False) if hasattr(df, "to_markdown") else df.round(2).to_string(index=False)
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(f"# {title}\n\nBudget: {budget} unique designs (DB4HLS lookups). ADRS in %, lower = better. "
                "Mean/median/std are over the completed runs only. No significance test was performed.\n\n")
        f.write("## Per kernel\n\n" + fmt(ktable) + "\n\n")
        if len(overall):
            f.write("## Overall (mean of per-kernel means, same kernels for every series)\n\n" + fmt(overall) + "\n")
        for n in notes:
            f.write(f"\n> {n}\n")


# ---------------------------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------------------------
def _style(ax):
    ax.grid(axis="y", color="#e5e5e2", lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_convergence(runs, kernel, budget, out_png, title, series_col="series", color_col="method"):
    """Mean ADRS vs unique designs evaluated, one line per series, for one kernel."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = runs[runs.kernel == kernel]
    fig, ax = plt.subplots(figsize=(8, 4.4), dpi=150)
    table = {"evaluations": np.arange(1, budget + 1)}
    for series, g in d.groupby(series_col, sort=False):
        mu = mean_curve(g, budget)
        table[series] = mu
        method = g[color_col].iloc[0]
        early = int((g["evaluations"] < budget).sum())
        early_note = f", {early} stopped early, curve held flat" if early else ""
        ax.plot(table["evaluations"], np.maximum(100 * mu, 0.1), lw=2, color=COLORS.get(method, "#444"),
                ls="-" if str(method).startswith("llm_") else "--",
                label=f"{series}: {100 * mu[-1]:.1f}% (n={len(g)}{early_note})")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}%"))
    ax.set_xlabel(X_LABEL)
    ax.set_ylabel(ADRS_LABEL)
    ax.set_title(title, loc="left", fontsize=11)
    _style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(table).to_csv(out_png.replace(".png", "_mean_curves.csv"), index=False)
    return d


def plot_fronts(runs, ds, budget, out_png, title, series_col="series", color_col="method"):
    """Pareto front found by the lowest-seed run of every series, against the true front."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = runs[runs.kernel == ds.kernel]
    fig, ax = plt.subplots(figsize=(8, 4.4), dpi=150)
    valid = ds.table.valid
    ax.scatter(valid["lut"], valid["latency"], s=7, color="#d4d4d0", lw=0, label="All valid DB4HLS designs")
    tf = ds.true_front.sort_values("lut")
    ax.step(tf["lut"], tf["latency"], where="post", color="#3a3a38", lw=1.4, label="True Pareto front")
    markers = ["o", "s", "^", "D", "v", "P", "X"]
    for i, (series, g) in enumerate(d.groupby(series_col, sort=False)):
        r = g.sort_values("seed").iloc[0]
        rows = [x for x in json.loads(r["order"]) if ds.table.at[x, "valid"]]
        if not rows:
            continue
        f = db4hls.pareto_front(ds.table.loc[rows])
        ax.scatter(f["lut"], f["latency"], s=30, color=COLORS.get(r[color_col], "#444"), marker=markers[i % 7],
                   edgecolor="white", lw=0.8, zorder=3, label=f"{series} (seed {int(r['seed'])})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Area (LUTs, log)")
    ax.set_ylabel("Latency (cycles, log)")
    ax.set_title(title, loc="left", fontsize=11)
    _style(ax)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# Experiments A / B / C
# ---------------------------------------------------------------------------------------------
def select_experiment(runs, experiment, provider, model, prompt_version):
    """Pick the rows of one experiment and give each a readable `series` name."""
    is_llm = runs["method"].str.startswith("llm_")
    llm_ok = is_llm & (runs["provider"] == provider) & (runs["model"] == model)
    if experiment == "A":
        sel = runs[llm_ok & (runs["method"] == "llm_best") & runs["prompt_version"].isin(["original", "db4hls"])].copy()
        sel["series"] = "PEODSE, " + sel["prompt_version"] + " prompt"
    elif experiment == "B":
        sel = runs[llm_ok & (runs["prompt_version"] == prompt_version)
                   & runs["method"].isin(["llm_fewshot", "llm_cot", "llm_opro", "llm_best"])].copy()
        sel["series"] = sel["method"].map(LABELS)
    else:  # C
        peodse = runs[llm_ok & (runs["method"] == "llm_best") & (runs["prompt_version"] == prompt_version)]
        loop_ok = (runs["method"] == "loop_random") & (runs["prompt_version"] == prompt_version)
        others = runs[runs["method"].isin(["ga", "sa", "aco", "random"]) | loop_ok]
        sel = pd.concat([peodse, others]).copy()
        sel["series"] = sel["method"].map(LABELS)
        sel.loc[sel.method == "llm_best", "series"] = "LLM4DSE (PEODSE)"
    return sel


def run_experiment(args):
    runs = load_runs(args.dirs)
    if runs.empty:
        raise SystemExit("No runs with an experiment identity (config_id) found in the given folders.")
    sel = select_experiment(runs, args.experiment, args.provider, args.model, args.prompt_version)
    kernels = [k.strip() for k in args.kernels.split(",")] if args.kernels else list(dict.fromkeys(sel.kernel))
    sel = sel[sel.kernel.isin(kernels) & (sel.budget == args.budget)]
    if sel.empty:
        raise SystemExit("No matching completed runs for this selection.")
    # settings that must be identical for results to be comparable
    check_compatible(sel, ["dataset", "budget"])
    check_compatible(sel[sel.method.str.startswith("llm_")], ["memory", "temperature_policy", "provider", "model"])
    if args.experiment in ("B", "C"):
        check_compatible(sel[sel.method.str.startswith("llm_")], ["prompt_version"])
    out = args.out
    os.makedirs(out, exist_ok=True)
    kt = kernel_table(sel, args.budget)
    llm_series = {"A": "PEODSE, db4hls prompt", "B": LABELS["llm_best"], "C": "LLM4DSE (PEODSE)"}[args.experiment]
    wide, overall = overall_table(kt, args.budget, llm_series)
    notes = []
    mock = (sel["provider"] == "mock").any()
    if mock:
        notes.append("MOCK RESULTS: the mock 'LLM' returns random edits. These numbers say nothing about LLM performance.")
    # per-kernel relative improvements (negative = LLM worse)
    col = f"ADRS@{args.budget} mean %"
    rel = []
    for kernel, g in kt.groupby("kernel"):
        base = g.set_index("series")[col]
        if llm_series in base.index:
            for s, v in base.items():
                if s != llm_series:
                    rel.append({"kernel": kernel, "versus": s, "baseline ADRS %": v, "LLM ADRS %": base[llm_series],
                                "relative improvement %": relative_improvement(v, base[llm_series])})
    rel = pd.DataFrame(rel)
    rel.round(2).to_csv(os.path.join(out, "relative_improvement_per_kernel.csv"), index=False)
    write_tables(out, kt, wide, overall, f"Experiment {args.experiment}", args.budget, notes)
    if len(rel):
        with open(os.path.join(out, "summary.md"), "a", encoding="utf-8") as f:
            f.write("\n## Relative improvement of the LLM series per kernel (negative = worse than that series)\n\n")
            f.write(rel.round(2).to_markdown(index=False) if hasattr(rel, "to_markdown") else rel.round(2).to_string(index=False))
            f.write("\n")
    for kernel in kernels:
        if (sel.kernel == kernel).any():
            plot_convergence(sel, kernel, args.budget, os.path.join(out, f"{kernel}_convergence.png"),
                             f"Experiment {args.experiment}, {kernel}" + (" (MOCK)" if mock else ""))
            try:
                from db4hls_adapter import DesignSpace
                plot_fronts(sel, DesignSpace(kernel), args.budget, os.path.join(out, f"{kernel}_fronts.png"),
                            f"{kernel}: fronts after {args.budget} designs")
            except Exception as e:          # plots must never block the tables
                print("front plot skipped:", e)
    print(open(os.path.join(out, "summary.md"), encoding="utf-8").read())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", choices=["A", "B", "C"], required=True)
    ap.add_argument("--dirs", nargs="+", required=True, help="result folders (each with runs.csv)")
    ap.add_argument("--provider", default="groq")
    ap.add_argument("--model", default="openai/gpt-oss-120b")
    ap.add_argument("--prompt-version", default="db4hls", help="prompt version used for B and C")
    ap.add_argument("--kernels", default=None)
    ap.add_argument("--budget", type=int, default=100)
    ap.add_argument("--out", required=True)
    run_experiment(ap.parse_args())


if __name__ == "__main__":
    main()
