"""
Runs the LLM4DSE reproduction on DB4HLS and writes runs, tables, plots and LLM transcripts.

    python src/run.py --provider mock                    # test everything (no LLM, ~10 s)
    python src/run.py --provider gemini --model gemini-3.5-flash ...   # free tier (set GEMINI_API_KEY)
    python src/run.py --provider ollama                  # local, free

Methods (--methods, comma-separated):
    llm_best          LLM4DSE with the paper's best prompt (PEODSE)           [main result]
    llm_opro / llm_cot / llm_fewshot   the paper's other prompt modes        [prompt comparison]
    loop_random       the SAME loop, but random answers instead of the LLM   [control: isolates the LLM]
    ga                genetic algorithm, adapted from the official EAExplorer  [non-LLM baseline]
    sa                simulated annealing, adapted from the official SAExplorer [non-LLM baseline]
    aco               ant colony optimization, adapted from official ACOExplorer [non-LLM baseline]
    random            random sampling                                         [reference]
(LLMMH from the paper is NOT implemented: it needs extra LLM calls, a free-tier resource limit.)

Every method gets the same kernel and budget (default 100 UNIQUE designs = 100 DB4HLS lookups;
nothing is synthesized again) and is scored with ADRS against the exact Pareto front.

Resuming: every finished run is appended to <out>/runs.csv together with its experiment
identity (kernel, method, seed, provider, model, budget, prompt version, memory, temperature
policy, algorithm parameters, dataset hash). Re-running the same command skips runs whose
identity already exists; a run with different settings is never mistaken for a finished one.
If the free-tier quota or --max-api-requests stops the experiment, finished runs stay saved,
the interrupted run is noted in <out>/partial_runs.csv and the same command can be repeated
later (replies already received are cached on disk and cost no new request).
"""

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

import db4hls
import report
from db4hls_adapter import DesignSpace
from evaluator import BudgetedSpace, check_budget
from ga_baseline import GA_PARAMS, ga, random_search
from llm4dse import PROMPT_VERSIONS, TEMPERATURE_POLICIES, run_llm4dse
from llm_client import LLM, ApiStop
from sa_aco_baselines import ACO_MAX_STALLED_ITERATIONS, ACO_PARAMS, SA_PARAMS, aco, sa

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root (this file is in src/)
SEMANTICS_VERSION = 2   # bump when evaluation semantics change (2 = BudgetedSpace, SHA-256 mock seeds)
METHODS = {  # name: (label, uses the real LLM?)
    "llm_best":    ("MPM-LLM4DSE, best prompt (PEODSE)", True),
    "llm_opro":    ("MPM-LLM4DSE, OPRO prompt", True),
    "llm_cot":     ("MPM-LLM4DSE, CoT prompt", True),
    "llm_fewshot": ("MPM-LLM4DSE, few-shot prompt", True),
    "loop_random": ("Same loop, random answers (no LLM)", False),
    "ga":          ("Genetic algorithm (adapted EAExplorer)", False),
    "sa":          ("Simulated annealing (adapted SAExplorer)", False),
    "aco":         ("Ant colony optimization (adapted ACOExplorer)", False),
    "random":      ("Random sampling", False),
}
LLM_MODES = {"llm_best": "best", "llm_opro": "OPRO", "llm_cot": "CoT", "llm_fewshot": "few-shot"}
ALGORITHM_PARAMS = {"ga": GA_PARAMS, "sa": SA_PARAMS,
                    "aco": {**ACO_PARAMS, "max_stalled_iterations": ACO_MAX_STALLED_ITERATIONS}, "random": {}}


# ---------------------------------------------------------------------------------------------
# Experiment identity (what makes two runs interchangeable)
# ---------------------------------------------------------------------------------------------
_DATASET_ID = []


def dataset_id():
    """Short SHA-256 of the DB4HLS database file (computed once per process)."""
    if not _DATASET_ID:
        h = hashlib.sha256()
        with open(db4hls.SQLITE, "rb") as f:
            for block in iter(lambda: f.read(1 << 24), b""):
                h.update(block)
        _DATASET_ID.append(h.hexdigest()[:12])
    return _DATASET_ID[0]


def experiment_identity(args, llm, method, kernel, seed):
    """Everything that changes the meaning of a result. Its hash is the run's `config_id`."""
    identity = {"kernel": kernel, "method": method, "seed": seed, "budget": args.budget,
                "dataset": dataset_id(), "semantics": SEMANTICS_VERSION}
    if METHODS[method][1] or method == "loop_random":
        real = METHODS[method][1]
        identity.update(provider=llm.provider if real else "mock", model=llm.model if real else "mock",
                        prompt_version=args.prompt_version, memory=args.memory,
                        temperature_policy=args.temperature_policy,
                        fixed_temperature=args.fixed_temperature if args.temperature_policy == "fixed" else None)
    else:
        identity.update(provider="-", model="-", algorithm_params=ALGORITHM_PARAMS[method])
    return identity


def config_id_of(identity):
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------------------------
def run_one(method, space, llm, mock, args, seed):
    """Run one method on one BudgetedSpace. Returns (evaluation order, stats)."""
    if method in LLM_MODES:
        return run_llm4dse(space, llm, args.budget, LLM_MODES[method], seed, args.temperature_policy,
                           args.fixed_temperature, args.memory, args.prompt_version)
    if method == "loop_random":
        return run_llm4dse(space, mock, args.budget, "best", seed, args.temperature_policy,
                           args.fixed_temperature, args.memory, args.prompt_version)
    if method == "ga":
        return ga(space, args.budget, seed)
    if method == "sa":
        return sa(space, args.budget, seed)
    if method == "aco":
        return aco(space, args.budget, seed)
    return random_search(space, args.budget, seed)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kernels", default="stencil3d_stencil3d_stencil,viterbi_viterbi_viterbi,stencil2d")
    ap.add_argument("--methods", default="llm_best,loop_random,ga,random")
    ap.add_argument("--budget", type=int, default=100, help="unique designs each run may look up (max 100 for the project)")
    ap.add_argument("--seeds", type=int, default=3, help="runs per LLM method")
    ap.add_argument("--baseline-seeds", type=int, default=10, help="runs per non-LLM method")
    ap.add_argument("--memory", choices=["fastest", "spread"], default="fastest",
                    help="which top-10 designs the LLM sees (spread = our modification, optional separate experiment)")
    ap.add_argument("--prompt-version", choices=PROMPT_VERSIONS, default="original",
                    help="original = verbatim official prompts (mpm_prompts.py); "
                         "db4hls = prompts adapted to the DB4HLS pragmas and fitness format (db4hls_prompts.py)")
    ap.add_argument("--temperature-policy", choices=TEMPERATURE_POLICIES, default="cooldown",
                    help="cooldown = LMEAExplorer-style cool-down (project default); fixed = PromptExplorer-style constant")
    ap.add_argument("--fixed-temperature", type=float, default=1.0, help="temperature for --temperature-policy fixed")
    ap.add_argument("--provider", default="mock")
    ap.add_argument("--model", default=None)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--max-api-requests", type=int, default=None,
                    help="stop safely after this many UNCACHED API requests (0 = only replay the cache)")
    ap.add_argument("--max-retries", type=int, default=5, help="bounded retries per request on rate limits")
    ap.add_argument("--min-interval", type=float, default=0.0,
                    help="seconds to wait between two new API requests (free-tier per-minute limits); "
                         "does not change any result")
    ap.add_argument("--quota-waits", type=int, default=3,
                    help="on a PER-MINUTE quota error, wait as the provider asks and retry this many times; "
                         "a DAILY quota error always stops safely")
    ap.add_argument("--out", default=None)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.budget > 100:
        raise SystemExit("The project limits the budget to 100 unique designs per kernel, method and run.")
    llm = LLM(args.provider, args.model, args.api_key, args.base_url,
              max_api_requests=args.max_api_requests, max_retries=args.max_retries,
              min_interval=args.min_interval, quota_waits=args.quota_waits)
    mock = LLM("mock")
    suffix = ("" if args.memory == "fastest" else "_" + args.memory) + \
             ("" if args.prompt_version == "original" else "_" + args.prompt_version)
    out = args.out or os.path.join(HERE, "results", args.provider + suffix)
    os.makedirs(out, exist_ok=True)
    runs_path = os.path.join(out, "runs.csv")
    runs = pd.read_csv(runs_path) if os.path.exists(runs_path) else pd.DataFrame()
    if len(runs) and "config_id" not in runs:
        runs["config_id"] = np.nan                    # first-version rows are kept but never reused
    done_ids = set(runs["config_id"].dropna()) if len(runs) else set()
    methods = [m.strip() for m in args.methods.split(",")]
    for m in methods:
        if m not in METHODS:
            raise SystemExit(f"Unknown method {m}. Choose from {list(METHODS)}")
    print(f"LLM: {llm.name} | budget {args.budget} unique designs | prompt {args.prompt_version} | "
          f"memory {args.memory} | temperature {args.temperature_policy} | results in {out}\n")

    active_ids, stop_reason = set(), None
    for kernel in [k.strip() for k in args.kernels.split(",")]:
        ds = DesignSpace(kernel)
        print(f"== {kernel}: {len(ds.table)} designs, {len(ds.names)} pragmas, "
              f"true Pareto front {len(ds.true_front)} designs")
        for method in methods:
            uses_llm = METHODS[method][1]
            for seed in range(args.seeds if uses_llm else args.baseline_seeds):
                identity = experiment_identity(args, llm, method, kernel, seed)
                cid = config_id_of(identity)
                active_ids.add(cid)
                if cid in done_ids:
                    continue
                space = BudgetedSpace(ds, args.budget)       # fresh budget for every run
                n_log = len(llm.log)
                requests_before = llm.api_requests
                t0 = time.time()
                try:
                    order, stats = run_one(method, space, llm, mock, args, seed)
                except ApiStop as stop:
                    stop_reason = str(stop)
                    save_partial(out, kernel, method, seed, space, stop_reason)
                    break
                check_budget(space)
                curve = db4hls.adrs_curve(ds.table, order, ds.true_front)
                calls = llm.log[n_log:] if uses_llm else []
                row = {"kernel": kernel, "method": method, "seed": seed,
                       "provider": identity["provider"], "model": identity["model"],
                       "prompt_version": identity.get("prompt_version", "-"),
                       "memory": identity.get("memory", "-"),
                       "temperature_policy": identity.get("temperature_policy", "-"),
                       "budget": args.budget, "dataset": identity["dataset"], "config_id": cid,
                       "identity": json.dumps(identity, sort_keys=True),
                       "seconds": round(time.time() - t0, 1),
                       "evaluations": len(order), "adrs_final": curve[-1], **stats,
                       "api_requests": llm.api_requests - requests_before if uses_llm else 0,
                       "cache_hits": sum(c["cached"] for c in calls),
                       "order": json.dumps([int(i) for i in order]),
                       "curve": json.dumps([None if not np.isfinite(c) else round(c, 6) for c in curve])}
                runs = pd.concat([runs, pd.DataFrame([row])], ignore_index=True)
                runs.to_csv(runs_path, index=False)
                done_ids.add(cid)
                if calls:
                    tdir = os.path.join(out, "transcripts", kernel)
                    os.makedirs(tdir, exist_ok=True)
                    with open(os.path.join(tdir, f"{method}_seed{seed}.json"), "w") as f:
                        json.dump(calls, f, indent=1)
                print(f"  {method:12s} seed {seed}: ADRS {100 * curve[-1]:7.1f}%  ({len(order)} designs)"
                      + (f"  ({stats.get('llm_calls', 0)} LLM calls, "
                         f"{row['api_requests']} API requests)" if uses_llm else ""))
            if stop_reason:
                break
        if stop_reason:
            break

    # tables and plots come ONLY from runs that finished with the identity of this invocation
    view = runs[runs["config_id"].isin(active_ids)].copy() if len(runs) else runs
    if len(view):
        make_reports(out, view, args, [k.strip() for k in args.kernels.split(",")])
    if stop_reason:
        print(f"\nSTOPPED SAFELY: {stop_reason}\n"
              f"Finished runs are saved in {runs_path}; the interrupted run is noted in partial_runs.csv.\n"
              "Run the SAME command again later (new free-tier quota period) to resume: finished runs are\n"
              "skipped and already received replies are read from the cache.")
        sys.exit(2)
    print(f"\nDone. Open {out}/summary.md and the plots.")


def save_partial(out, kernel, method, seed, space, reason):
    """Note an interrupted run. It is NOT a result and never enters the summaries."""
    path = os.path.join(out, "partial_runs.csv")
    row = pd.DataFrame([{"kernel": kernel, "method": method, "seed": seed, "evaluations_so_far": space.n_evaluated,
                         "reason": reason, "time": time.strftime("%Y-%m-%d %H:%M:%S")}])
    row.to_csv(path, mode="a", header=not os.path.exists(path), index=False)


# ---------------------------------------------------------------------------------------------
def make_reports(out, view, args, kernels):
    view = view.copy()
    view["series"] = view["method"].map(lambda m: METHODS[m][0])
    for kernel in kernels:
        if (view.kernel == kernel).any():
            ds = DesignSpace(kernel)
            title = f"{kernel}: mean ADRS over runs (solid = LLM, dashed = no LLM)" + (" [mock LLM]" if args.provider == "mock" and view["method"].str.startswith(("llm_", "loop_")).any() else "")
            report.plot_convergence(view, kernel, args.budget, os.path.join(out, f"{kernel}_adrs.png"), title)
            curves_csv = os.path.join(out, f"{kernel}_adrs_mean_curves.csv")
            if os.path.exists(curves_csv):                 # keep the file name of the first version too
                os.replace(curves_csv, os.path.join(out, f"{kernel}_curves_mean.csv"))
            report.plot_fronts(view, ds, args.budget, os.path.join(out, f"{kernel}_front.png"),
                               f"{kernel}: Pareto fronts after {args.budget} designs (lowest seed of each method)")
    kt = report.kernel_table(view, args.budget)
    wide, overall = report.overall_table(kt, args.budget, llm_series=METHODS["llm_best"][0])
    notes = ["Provider 'mock' means random edits instead of an LLM: not evidence of LLM performance."] \
        if args.provider == "mock" else []
    report.write_tables(out, kt, wide, overall, f"Results on DB4HLS ({args.budget} unique designs; ADRS: lower = better)",
                        args.budget, notes)
    print("\n" + kt.round(2).to_string(index=False))
    if len(overall):
        print("\nOverall (mean of per-kernel means):\n" + overall.round(2).to_string(index=False))
    examples(out)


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
                  "**User message** (system message = the PEODSE prompt of the chosen --prompt-version):\n",
                  "```", c["user"].strip(), "```\n", "**LLM reply:**\n", "```", c["reply"].strip()[:3000], "```\n"]
    with open(os.path.join(out, "llm_examples.md"), "w") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
