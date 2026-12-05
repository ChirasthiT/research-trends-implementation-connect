"""Experiment runner: (space x method x seed) grid, one trace file per run.

A trace is the ordered list of synthesised configuration indices, so every metric at every
budget can be recomputed later without re-running searches.

Usage:
    python -m dse.runner --spaces 331 1 365 --methods random lc:basic lc:basic-ST \
        --seeds 10 --budget-frac 0.02 --workers 24
    python -m dse.runner --summarise
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DEFAULT_DB, PHASE1_SPACES, REPO_ROOT, load_space
from .metrics import SpaceEvaluator
from .oracle import Oracle

RESULTS = REPO_ROOT / "results" / "phase_2"
TRACES = RESULTS / "traces"


def make_strategy(method: str):
    """Method names: ``random``, ``phase1:<B|S|S+R>``, ``lc:<variant>[-penalty]``, ``sun:<variant>``, ``hm:<hm1|hm2>``."""
    if method.split("@")[0] == "random":  # "random@x8" only labels a longer-budget run
        from .baselines import RandomSearch
        return RandomSearch()
    family, _, variant = method.partition(":")
    if family == "phase1":  # e.g. phase1:S+R; "@b48" only labels a run made with a different budget
        from .phase1_baseline import Phase1OneShot
        return Phase1OneShot(variant.split("@")[0])
    if family == "lc":
        from .liu_carloni import LiuCarloniDSE
        kw = {}
        if "@m" in variant:  # initial-set size, e.g. lc:basic-ST@m30 (paper-protocol runs)
            variant, m = variant.split("@m")
            kw["n_init"] = int(m)
        for suffix, opt in (("-allfront", {"front": "all"}), ("-penalty", {"infeasible": "penalty"})):
            if variant.endswith(suffix):
                variant = variant[: -len(suffix)]
                kw.update(opt)
        return LiuCarloniDSE(variant, **kw)
    if family == "hm":
        from .hypermapper import HyperMapper
        return HyperMapper.from_variant(variant.split("@")[0])  # "@1pct" only labels the budget
    if family == "sun":
        from .sun_dcgp import SunDCGP
        return SunDCGP.from_variant(variant)
    raise ValueError(f"unknown method {method}")


def trace_path(space: str, method: str, seed: int) -> Path:
    return TRACES / space / method.replace(":", "__") / f"seed{seed:02d}.npz"


def _run_one(cs_id: int, method: str, seed: int, budget: int, db: str) -> str:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass
    warnings.filterwarnings("ignore")
    space = load_space(cs_id, db)
    out = trace_path(space.name, method, seed)
    if out.exists():
        return f"skip {out.relative_to(RESULTS)}"
    oracle = Oracle(space)
    t0 = time.time()
    make_strategy(method).run(oracle, budget, seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, history=np.asarray(oracle.history), seconds=time.time() - t0, budget=budget)
    return f"done {out.relative_to(RESULTS)} ({time.time() - t0:.0f}s)"


def run_grid(spaces, methods, seeds, budget_frac, budget_min, workers, db=str(DEFAULT_DB)):
    tasks = []
    for cs in spaces:
        n = load_space(cs, db).n
        budget = max(budget_min, int(round(budget_frac * n)))
        for m in methods:
            for s in range(seeds):
                tasks.append((cs, m, s, budget, db))
    print(f"{len(tasks)} runs on {workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_one, *t) for t in tasks]
        skipped = 0
        for f in as_completed(futs):
            try:
                msg = f.result()
                if msg.startswith("skip"):
                    skipped += 1
                else:
                    print(msg, flush=True)
            except Exception as e:  # keep the grid going; report failures
                print(f"FAILED: {e!r}", flush=True)
    if skipped:
        print(f"{skipped} runs already done (skipped)", flush=True)


def summarise(checkpoints_frac=(0.005, 0.01, 0.02, 0.04), fixed=(50, 100, 200), methods=None,
              out: str = "curves.csv") -> pd.DataFrame:
    """Metric curves for every stored trace (or only ``methods``) -> results/phase_2/<out>."""
    rows = []
    for cs, name in PHASE1_SPACES.items():
        if not (TRACES / name).exists():
            continue
        space = load_space(cs)
        ev = SpaceEvaluator(space.Y, space.feasible)
        cps = sorted({*fixed, *(int(round(f * space.n)) for f in checkpoints_frac)})
        dense = list(range(5, 10_000, 5))
        for mdir in sorted((TRACES / name).iterdir()):
            method = mdir.name.replace("__", ":")
            if methods is not None and method not in methods:
                continue
            for tf in sorted(mdir.glob("seed*.npz")):
                z = np.load(tf)
                h = z["history"]
                pts = sorted({c for c in [*cps, *dense] if c <= len(h)} | {len(h)})
                for r in ev.curve(space.Y[h], space.feasible[h], pts):
                    rows.append({"space": name, "method": method, "seed": int(tf.stem[4:]),
                                 "seconds": float(z["seconds"]), "checkpoint": r["evals"] in cps, **r})
    df = pd.DataFrame(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS / out, index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spaces", type=int, nargs="+", default=list(PHASE1_SPACES))
    ap.add_argument("--methods", nargs="+", default=["random"])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--budget-frac", type=float, default=0.02)
    ap.add_argument("--budget-min", type=int, default=200)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    ap.add_argument("--summarise", action="store_true")
    a = ap.parse_args()
    if a.summarise:
        df = summarise()
        print(json.dumps({"rows": len(df)}))
        return
    run_grid(a.spaces, a.methods, a.seeds, a.budget_frac, a.budget_min, a.workers)


if __name__ == "__main__":
    main()
