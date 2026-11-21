"""
Plot the evolution Phase 1 -> Phase 4 on ONE chart (same DB4HLS kernel, same budget).

Each phase saves a CSV with a column 'evaluations' (1, 2, 3, ...) and one column of
ADRS values (0.12 = 12%). db4hls.adrs_curve() gives exactly this list. Phase 4's
run_phase4.py already writes <kernel>_curves_mean.csv with one column per method.

Example:
    python plot_trend.py --title "md_kernel_knn_md, 100 evaluations" \
        --curve "Phase 1: regression model=phase1_md.csv:adrs" \
        --curve "Phase 2: Bayesian optimization=phase2_md.csv:adrs" \
        --curve "Phase 3: GNN surrogate=phase3_md.csv:adrs" \
        --curve "Phase 4: LLM optimizer=results_phase4/groq/md_kernel_knn_md_curves_mean.csv:llm_evo" \
        --out trend_md.png

Format of each --curve:  "LABEL=PATH:COLUMN"  (COLUMN defaults to 'adrs').
"""

import argparse

import numpy as np
import pandas as pd

COLORS = ["#8a8a85", "#eda100", "#1baf7a", "#2a78d6", "#eb6834", "#e87ba4"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--curve", action="append", required=True)
    ap.add_argument("--title", default="Evolution of AI-driven design space exploration")
    ap.add_argument("--out", default="trend.png")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    for i, spec in enumerate(args.curve):
        label, rest = spec.split("=", 1)
        path, sep, col = rest.rpartition(":")
        if not sep or col.lower().endswith(".csv") or not path:  # no column given
            path, col = rest, "adrs"
        df = pd.read_csv(path)
        y = 100 * df[col].astype(float).to_numpy()
        ax.plot(df["evaluations"], np.maximum(y, 0.1), lw=2.2, color=COLORS[i % len(COLORS)],
                label=f"{label}: {y[-1]:.1f}%")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}%"))
    ax.set_xlabel("Designs evaluated (HLS runs)")
    ax.set_ylabel("ADRS to true Pareto front (log, lower = better)")
    ax.set_title(args.title, loc="left", fontsize=11)
    ax.grid(axis="y", color="#e5e5e2", lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    fig.tight_layout()
    fig.savefig(args.out, bbox_inches="tight")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
