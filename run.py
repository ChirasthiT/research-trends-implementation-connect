"""
NEW CODE: runs the Phase 4 experiment on DB4HLS and writes tables, plots and LLM transcripts.

    python run.py --provider mock                    # test everything (no LLM, ~10 s)
    python run.py --provider groq                    # free tier (set GROQ_API_KEY)
    python run.py --provider ollama                  # local, free

Methods (--methods, comma-separated):
    llm_best          MPM-LLM4DSE search with the paper's best prompt (PEODSE)   [main result]
    llm_opro / llm_cot / llm_fewshot   the paper's other prompt modes        [prompt comparison]
    loop_random       the SAME loop, but random answers instead of the LLM  [control: isolates the LLM]
    ga                the paper's own genetic algorithm (EAExplorer)          [non-LLM baseline]
    random            random sampling                                         [reference]

Every method gets the same kernel and budget (default 100 evaluations = 100 HLS runs) and
is scored with ADRS against the exact Pareto front. Progress is saved after every run in
<out>/runs.csv; re-running the same command skips finished runs (handy with free-tier limits).
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

import db4hls
from db4hls_adapter import DesignSpace
from ga_baseline import ga, random_search
from llm4dse import run_llm4dse
from llm_client import LLM

HERE = os.path.dirname(os.path.abspath(__file__))
METHODS = {  # name: (label, uses the real LLM?)
    "llm_best":    ("MPM-LLM4DSE, best prompt (PEODSE)", True),
    "llm_opro":    ("MPM-LLM4DSE, OPRO prompt", True),
    "llm_cot":     ("MPM-LLM4DSE, CoT prompt", True),
    "llm_fewshot": ("MPM-LLM4DSE, few-shot prompt", True),
    "loop_random": ("Same loop, random answers (no LLM)", False),
    "ga":          ("Genetic algorithm (paper's EAExplorer)", False),
    "random":      ("Random sampling", False),
}
COLORS = {"llm_best": "#2a78d6", "llm_opro": "#1baf7a", "llm_cot": "#eda100", "llm_fewshot": "#e87ba4",
          "loop_random": "#7d5fd3", "ga": "#eb6834", "random": "#8a8a85"}


def run_one(method, ds, llm, mock, budget, seed):
    if method.startswith("llm_"):
        mode = {"llm_best": "best", "llm_opro": "OPRO", "llm_cot": "CoT", "llm_fewshot": "few-shot"}[method]
        return run_llm4dse(ds, llm, budget, mode, seed)
    if method == "loop_random":
        return run_llm4dse(ds, mock, budget, "best", seed)
    if method == "ga":
        return ga(ds, budget, seed)
    return random_search(ds, budget, seed)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kernels", default="md_kernel_knn_md,bbgemm_blocked_gemm,stencil3d_stencil3d_stencil")
    ap.add_argument("--methods", default="llm_best,loop_random,ga,random")
    ap.add_argument("--budget", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=3, help="runs per LLM method")
    ap.add_argument("--baseline-seeds", type=int, default=10, help="runs per non-LLM method")
    ap.add_argument("--provider", default="mock")
    ap.add_argument("--model", default=None)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    llm = LLM(args.provider, args.model, args.api_key, args.base_url)
    mock = LLM("mock")
    out = args.out or os.path.join(HERE, "results", args.provider)
    os.makedirs(out, exist_ok=True)
    runs_path = os.path.join(out, "runs.csv")
    runs = pd.read_csv(runs_path) if os.path.exists(runs_path) else pd.DataFrame()
    methods = [m.strip() for m in args.methods.split(",")]
    print(f"LLM: {llm.name} | budget {args.budget} evaluations | results in {out}\n")

    for kernel in [k.strip() for k in args.kernels.split(",")]:
        ds = DesignSpace(kernel)
        print(f"== {kernel}: {len(ds.table)} designs, {len(ds.names)} pragmas, "
              f"true Pareto front {len(ds.true_front)} designs")
        for method in methods:
            uses_llm = METHODS[method][1]
            for seed in range(args.seeds if uses_llm else args.baseline_seeds):
                if len(runs) and ((runs.kernel == kernel) & (runs.method == method) & (runs.seed == seed)).any():
                    continue
                n_log = len(llm.log)
                t0 = time.time()
                order, stats = run_one(method, ds, llm, mock, args.budget, seed)
                curve = db4hls.adrs_curve(ds.table, order, ds.true_front)
                calls = llm.log[n_log:] if uses_llm else []
                row = {"kernel": kernel, "method": method, "seed": seed,
                       "model": llm.model if uses_llm else "-", "seconds": round(time.time() - t0, 1),
                       "evaluations": len(order), "adrs_final": curve[-1], **stats,
                       "order": json.dumps([int(i) for i in order]),
                       "curve": json.dumps([None if not np.isfinite(c) else round(c, 6) for c in curve])}
                runs = pd.concat([runs, pd.DataFrame([row])], ignore_index=True)
                runs.to_csv(runs_path, index=False)
                if calls:
                    tdir = os.path.join(out, "transcripts", kernel)
                    os.makedirs(tdir, exist_ok=True)
                    with open(os.path.join(tdir, f"{method}_seed{seed}.json"), "w") as f:
                        json.dump(calls, f, indent=1)
                print(f"  {method:12s} seed {seed}: ADRS {100 * curve[-1]:7.1f}%"
                      + (f"  ({stats.get('llm_calls', 0)} LLM calls)" if uses_llm else ""))
        plot_kernel(out, runs, ds, methods, args.budget)
    summary(out, runs, methods, args.budget)
    examples(out)
    print(f"\nDone. Open {out}/summary.md and the plots.")


# ---------------------------------------------------------------------------
def mean_curve(group, budget):
    curves = []
    for c in group["curve"]:
        c = [np.nan if v is None else v for v in json.loads(c)]
        curves.append((c + [c[-1]] * budget)[:budget])
    with np.errstate(all="ignore"):
        return np.nanmean(np.array(curves, dtype=float), axis=0)


def _style(ax):
    ax.grid(axis="y", color="#e5e5e2", lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_kernel(out, runs, ds, methods, budget):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = runs[runs.kernel == ds.kernel]
    table = {"evaluations": np.arange(1, budget + 1)}
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    for m in [m for m in METHODS if (d.method == m).any()]:   # every method saved for this kernel
        g = d[d.method == m]
        if not len(g):
            continue
        mu = mean_curve(g, budget)
        table[m] = mu
        ax.plot(table["evaluations"], np.maximum(100 * mu, 0.1), lw=2, color=COLORS[m],
                ls="-" if METHODS[m][1] else "--",
                label=f"{METHODS[m][0]}: {100 * mu[-1]:.1f}% (n={len(g)})")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}%"))
    ax.set_xlabel("Designs evaluated (HLS runs)")
    ax.set_ylabel("ADRS to true Pareto front (log, lower = better)")
    ax.set_title(f"{ds.kernel}: mean over runs (solid = LLM, dashed = no LLM)", loc="left", fontsize=11)
    _style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"{ds.kernel}_adrs.png"), bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(table).to_csv(os.path.join(out, f"{ds.kernel}_curves_mean.csv"), index=False)

    # designs found vs the true Pareto front (run with seed 0)
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    v = ds.table.valid
    ax.scatter(v["lut"], v["latency"], s=7, color="#d4d4d0", lw=0, label="All valid DB4HLS designs")
    tf = ds.true_front.sort_values("lut")
    ax.step(tf["lut"], tf["latency"], where="post", color="#3a3a38", lw=1.4, label="True Pareto front")
    for m, marker in [("ga", "s"), ("llm_best", "o")]:
        r = d[(d.method == m) & (d.seed == 0)]
        if not len(r):
            continue
        rows = [i for i in json.loads(r.iloc[0]["order"]) if ds.table.at[i, "valid"]]
        f = db4hls.pareto_front(ds.table.loc[rows])
        ax.scatter(f["lut"], f["latency"], s=34, color=COLORS[m], marker=marker, edgecolor="white",
                   lw=1, zorder=3, label=f"Front found: {METHODS[m][0]}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Area (LUTs, log)")
    ax.set_ylabel("Latency (cycles, log)")
    ax.set_title(f"{ds.kernel}: Pareto fronts after {budget} evaluations (run 1)", loc="left", fontsize=11)
    _style(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"{ds.kernel}_front.png"))
    plt.close(fig)


def summary(out, runs, methods, budget):
    rows = []
    for (kernel, m), g in runs.groupby(["kernel", "method"]):
        mu = mean_curve(g, budget)
        finals = 100 * g["adrs_final"].replace([np.inf], np.nan)
        row = {"kernel": kernel, "method": METHODS[m][0], "runs": len(g),
               "ADRS@25 %": round(100 * mu[min(24, budget - 1)], 1),
               "ADRS@50 %": round(100 * mu[min(49, budget - 1)], 1),
               f"ADRS@{budget} mean %": round(finals.mean(), 1),
               "median %": round(finals.median(), 1), "std %": round(finals.std(ddof=0), 1)}
        if m.startswith("llm_"):
            prop = g["proposed"].sum()
            row.update({"LLM calls/run": round(g["llm_calls"].mean(), 1),
                        "invalid answers %": round(100 * (g["not_allowed"].sum() + g["unreadable"].sum()) / prop, 1) if prop else None,
                        "duplicates %": round(100 * g["duplicates"].sum() / prop, 1) if prop else None,
                        "fallback designs": int(g["fallback"].sum())})
        rows.append(row)
    s = pd.DataFrame(rows)
    s.to_csv(os.path.join(out, "summary.csv"), index=False)
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write(f"# Phase 4 results on DB4HLS ({budget} evaluations; ADRS: lower = better)\n\n")
        f.write(s.to_markdown(index=False) if hasattr(s, "to_markdown") else s.to_string(index=False))
        f.write("\n")
    print("\n" + s.to_string(index=False))


def examples(out):
    """A real system/user/reply example per kernel, for slides."""
    tdir = os.path.join(out, "transcripts")
    if not os.path.isdir(tdir):
        return
    lines = ["# Example LLM calls (llm_best, seed 0, second call)\n"]
    for kernel in sorted(os.listdir(tdir)):
        path = os.path.join(tdir, kernel, "llm_best_seed0.json")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            calls = json.load(f)
        c = calls[min(1, len(calls) - 1)]
        lines += [f"## {kernel} ({c['model']}, temperature {c['temperature']})\n",
                  "**User message** (system message = the paper's PEODSE prompt, see mpm_prompts.py):\n",
                  "```", c["user"].strip(), "```\n", "**LLM reply:**\n", "```", c["reply"].strip()[:3000], "```\n"]
    with open(os.path.join(out, "llm_examples.md"), "w") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
