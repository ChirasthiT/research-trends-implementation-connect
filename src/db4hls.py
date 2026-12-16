"""
Shared DB4HLS loader and scoring helpers, for every phase (1-4).

All phases should use the SAME:
  * design space  -> load_space(name)
  * "simulation"  -> a lookup in that table (one lookup = one evaluation)
  * objectives    -> latency (cycles) vs. area (LUTs by default), both minimized
  * score         -> ADRS against the exhaustive (true) Pareto front, lower is better

Quick use:
    import db4hls
    db4hls.list_spaces()                      # what kernels exist
    space = db4hls.load_space("ncubed")       # one pandas DataFrame
    space.knobs                               # the pragma columns
    true_front = db4hls.pareto_front(space.valid)
    db4hls.adrs(found_designs, true_front)    # how close a method got

Data: DB4HLS, Ferretti et al., IEEE Embedded Systems Letters 2021,
https://www.db4hls.inf.usi.ch/  (convert it once with db4hls_convert.py)
Tool used to build DB4HLS: Vivado HLS 2018.2, target xczu9eg (Zynq UltraScale+).
"""

import ast
import os
import re
import sqlite3

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root (this file is in src/)
SQLITE = os.path.join(HERE, "data", "db4hls.sqlite")
MACHSUITE = os.path.join(HERE, "data", "machsuite")

# Resources of the target FPGA (xczu9eg). Designs that do not fit are invalid.
DEVICE = {"lut": 274080, "ff": 548160, "dsp": 2520, "bram": 1824}

# Which column is "area". LUT is the default; change here to try another.
AREA = "lut"
OBJECTIVES = ["latency", AREA]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def _connect():
    if not os.path.exists(SQLITE):
        raise FileNotFoundError(
            f"{SQLITE} not found. Run once:  python db4hls_convert.py DB4HLS.zip")
    return sqlite3.connect(SQLITE)


def list_spaces():
    """All design spaces, largest first."""
    with _connect() as db:
        return pd.read_sql("""
            SELECT cs.name AS space, cs.top_module AS top_function, d.name AS design,
                   d.relative_path AS path,
                   (SELECT COUNT(*) FROM configuration c
                     WHERE c.id_configuration_space = cs.id_configuration_space) AS n_configs
            FROM configuration_space cs JOIN design d ON d.id_design = cs.id_design
            ORDER BY n_configs DESC""", db)


def _knob(line):
    """Turn one Tcl directive line into (knob_name, value)."""
    t = line.split()
    target = t[-1].strip('"')
    if line.startswith("set_directive_array_partition"):
        kind = t[t.index("-type") + 1]
        factor = t[t.index("-factor") + 1] if "-factor" in t else None
        return f"partition:{target}", kind if factor is None else f"{kind}-{factor}"
    if line.startswith("set_directive_unroll"):
        return f"unroll:{target}", int(t[t.index("-factor") + 1])
    if line.startswith("set_directive_resource"):
        return f"resource:{target}", t[t.index("-core") + 1]
    if line.startswith("set_directive_inline"):
        return f"inline:{target}", "off" if "-off" in t else "on"
    if line.startswith("set_directive_pipeline"):
        return f"pipeline:{target}", "on"
    if line.startswith("create_clock"):
        return "clock_ns", float(t[t.index("-period") + 1])
    return f"other:{line}", line


class Space(pd.DataFrame):
    """A DataFrame with a few extra attributes (kept small on purpose)."""
    _metadata = ["name", "knobs", "top_function", "path"]

    @property
    def _constructor(self):
        return Space

    @property
    def valid(self):
        return self[self["valid"]]


def load_space(name):
    """One row per configuration: knob columns + latency/resources + valid flag."""
    with _connect() as db:
        cs = db.execute("""SELECT cs.id_configuration_space, cs.top_module, d.relative_path
                           FROM configuration_space cs JOIN design d ON d.id_design = cs.id_design
                           WHERE cs.name = ?""", (name,)).fetchone()
        if cs is None:
            raise KeyError(f"No space '{name}'. See list_spaces().")
        rows = db.execute("""
            SELECT c.config_script, i.hls_exit_value,
                   p.average_latency, p.best_latency, p.worst_latency, p.estimated_clock,
                   r.hls_lut, r.hls_ff, r.hls_dsp, r.hls_bram
            FROM configuration c
            LEFT JOIN implementation i ON i.hash_configuration = c.hash_configuration
            LEFT JOIN performance_results p ON p.id_performance_result = i.id_performance_results
            LEFT JOIN resource_results r ON r.id_resource_result = i.id_resource_results
            WHERE c.id_configuration_space = ?""", (cs[0],)).fetchall()

    records = []
    for script, exit_value, lat, best, worst, clk, lut, ff, dsp, bram in rows:
        rec = dict(_knob(l.strip()) for l in script.strip().splitlines() if l.strip())
        rec.update(exit_value=exit_value, latency=lat, best_latency=best,
                   worst_latency=worst, est_clock_ns=clk,
                   lut=lut, ff=ff, dsp=dsp, bram=bram)
        records.append(rec)
    df = pd.DataFrame(records)

    knobs = [c for c in df.columns if ":" in c or c == "clock_ns"]
    knobs = [k for k in knobs if df[k].nunique(dropna=False) > 1]  # drop fixed knobs
    for k in knobs:
        df[k] = df[k].fillna("default")
    fits = np.ones(len(df), dtype=bool)
    for res, cap in DEVICE.items():
        fits &= df[res].fillna(np.inf).to_numpy() <= cap
    df["valid"] = (df["exit_value"] == 0) & (df["latency"].fillna(0) > 0) & fits
    df = df.drop_duplicates(subset=knobs).reset_index(drop=True)

    space = Space(df[knobs + ["latency", "best_latency", "worst_latency",
                              "est_clock_ns", "lut", "ff", "dsp", "bram", "valid"]])
    space.name, space.knobs = name, knobs
    space.top_function, space.path = cs[1], cs[2]
    return space


def kernel_source(space, max_chars=6000):
    """C code of the top function plus size #defines (for LLM prompts)."""
    folder = os.path.join(MACHSUITE, space.path.replace("MachSuite/", ""))
    code = "\n".join(open(os.path.join(folder, f)).read()
                     for f in sorted(os.listdir(folder)) if f.endswith(".c"))
    header = "\n".join(l.rstrip() for f in os.listdir(folder) if f.endswith(".h")
                       for l in open(os.path.join(folder, f)) if l.startswith("#define"))
    m = re.search(r"\b\w[\w\s\*]*\b" + re.escape(space.top_function) + r"\s*\([^;{]*\)\s*\{", code)
    if m:
        depth, i = 0, m.end() - 1
        while i < len(code):
            depth += {"{": 1, "}": -1}.get(code[i], 0)
            if depth == 0:
                break
            i += 1
        code = code[m.start():i + 1]
    return (header + "\n\n" + code)[:max_chars]


# ---------------------------------------------------------------------------
# Scoring (the same for every phase)
# ---------------------------------------------------------------------------
def pareto_front(df, objectives=None):
    """Rows not dominated on the objectives (all minimized)."""
    objectives = objectives or OBJECTIVES
    pts = df[objectives].to_numpy(dtype=float)
    order = np.lexsort(pts.T[::-1])
    keep, best_second = [], np.inf
    for i in order:  # sorted by first objective, then second
        if pts[i, 1] < best_second:
            keep.append(i)
            best_second = pts[i, 1]
    return df.iloc[sorted(keep)]


def adrs(found, true_front, objectives=None):
    """Average Distance from Reference Set (Ferretti et al. use this on DB4HLS).

    For each true Pareto point, take the closest found design, where the
    distance is the worst relative excess over the objectives. 0 = exact front.
    """
    objectives = objectives or OBJECTIVES
    found = found[found["valid"]] if "valid" in found else found
    if len(found) == 0:
        return float("inf")
    f = found[objectives].to_numpy(dtype=float)
    t = true_front[objectives].to_numpy(dtype=float)
    rel = np.maximum(0.0, (f[None, :, :] - t[:, None, :]) / t[:, None, :])
    return float(rel.max(axis=2).min(axis=1).mean())


def adrs_curve(space, evaluated_indices, true_front=None):
    """ADRS after each evaluation, for 'quality vs. number of simulations' plots."""
    true_front = pareto_front(space.valid) if true_front is None else true_front
    t = true_front[OBJECTIVES].to_numpy(dtype=float)
    closest = np.full(len(t), np.inf)  # best distance so far for each true point
    curve = []
    for idx in evaluated_indices:
        row = space.loc[idx]
        if row["valid"]:
            f = row[OBJECTIVES].to_numpy(dtype=float)
            d = np.maximum(0.0, (f[None, :] - t) / t).max(axis=1)
            closest = np.minimum(closest, d)
        curve.append(float(closest.mean()))
    return curve


if __name__ == "__main__":
    pd.set_option("display.width", 160)
    print(list_spaces().to_string(index=False))
