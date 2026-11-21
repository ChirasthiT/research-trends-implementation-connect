"""
NEW CODE (not from the paper): connects MPM-LLM4DSE's search to DB4HLS.

It replaces two things in the official code:
  * the per-kernel design-space JSON files + Explorer.get_config_dafault_options()
    -> DesignSpace.pragmas_possible_value  (knob -> list of allowed values)
  * the MPM predictor behind Explorer.get_results()
    -> DesignSpace.evaluate()  (exact DB4HLS lookup: real latency / LUTs / valid)

Tied knobs: DB4HLS links some directives together (the '@A' marks in its design-space
descriptors), e.g. in md_kernel the arrays force_x, force_y and force_z must always use the
same partition factor. A design that sets them differently does not exist in DB4HLS. So
knobs that always move together are merged into ONE entry, and every combination of the
entries is a real DB4HLS design (checked for all 44 spaces).
"""

import re
from itertools import product

import numpy as np

import db4hls


def _split(knob, value):
    """partition 'cyclic-8' -> type 'cyclic' + factor 8 (they can be tied separately)."""
    v = str(value)
    m = re.fullmatch(r"(cyclic|block)-(\d+)", v)
    if knob.startswith("partition:") and m:
        return {f"{knob}#type": m.group(1), f"{knob}#factor": int(m.group(2))}
    if knob.startswith("partition:") and v == "complete":
        return {f"{knob}#type": "complete", f"{knob}#factor": 0}
    return {knob: int(v) if re.fullmatch(r"\d+", v) else v}


def _name(group):
    """Readable name for a knob (or group of tied knobs), used as the pragma name."""
    target = lambda g: g.split(":", 1)[-1].replace("#factor", "").replace("#type", "")
    kinds = {g.split(":")[0] for g in group}
    if len(group) == 1:
        g = group[0]
        if g.endswith("#factor"):
            return f"partition_factor[{target(g)}]"
        if g.endswith("#type"):
            return f"partition_type[{target(g)}]"
        return g.replace(":", "[", 1) + "]" if ":" in g else g
    joined = ",".join(target(g) for g in group)
    if kinds == {"partition"}:
        return f"partition_factor[{joined}]"
    if kinds == {"unroll"}:
        return f"unroll[{joined}]"
    return f"tied_factor[{joined}]"


class DesignSpace:
    def __init__(self, kernel):
        self.kernel = kernel
        self.table = db4hls.load_space(kernel)           # every design + real HLS results
        self.true_front = db4hls.pareto_front(self.table.valid)

        # 1) knob values per design (partition split into type + factor), keep knobs that vary
        rows = [dict(kv for k in self.table.knobs for kv in _split(k, r[k]).items())
                for _, r in self.table[self.table.knobs].iterrows()]
        knobs = [k for k in rows[0] if len({str(r[k]) for r in rows}) > 1]
        values = {k: sorted({r[k] for r in rows}, key=lambda v: (isinstance(v, str), str(v).zfill(9)))
                  for k in knobs}
        level = np.array([[values[k].index(r[k]) for k in knobs] for r in rows])

        # 2) merge knobs whose level is always the same (DB4HLS ties)
        groups, used = [], set()
        for i, k in enumerate(knobs):
            if k in used:
                continue
            g = [k] + [m for j, m in enumerate(knobs) if j > i and m not in used
                       and len(values[m]) == len(values[k]) and (level[:, i] == level[:, j]).all()]
            used.update(g)
            groups.append(g)

        # 3) pragmas_possible_value: the format the official prompts expect
        self.pragmas_possible_value = {_name(g): values[g[0]] for g in groups}
        self.names = list(self.pragmas_possible_value)
        cols = [knobs.index(g[0]) for g in groups]
        self._levels = level[:, cols]
        self._row_of = {tuple(lv): r for r, lv in enumerate(self._levels)}
        n_combos = int(np.prod([len(v) for v in self.pragmas_possible_value.values()]))
        assert n_combos == len(self._row_of), "tie detection failed for this kernel"

    # ------------------------------------------------------------------
    def config_of(self, row):
        """Row index -> {pragma: value} (what the LLM reads and writes)."""
        return {n: self.pragmas_possible_value[n][lv] for n, lv in zip(self.names, self._levels[row])}

    def row_of(self, config):
        """{pragma: value} from the LLM -> (row index, None) or (None, reason it is invalid)."""
        norm = {re.sub(r"\s+", "", str(k)).lower(): v for k, v in config.items()}
        levels = []
        for n in self.names:
            key = re.sub(r"\s+", "", n).lower()
            if key not in norm:
                return None, f"missing pragma {n}"
            allowed = [str(v).lower() for v in self.pragmas_possible_value[n]]
            given = str(norm[key]).strip().lower()
            if given not in allowed:
                return None, f"{n}={norm[key]!r} is not an allowed value"
            levels.append(allowed.index(given))
        return self._row_of[tuple(levels)], None

    def random_row(self, rng):
        return rng.randrange(len(self.table))

    def evaluate(self, row):
        """Replaces the MPM predictor: the REAL synthesis result from DB4HLS."""
        r = self.table.loc[row]
        return {"latency": int(r["latency"]) if r["valid"] else None,
                "LUT": int(r["lut"]) if r["valid"] else None,
                "valid": bool(r["valid"])}


if __name__ == "__main__":
    for k in ["md_kernel_knn_md", "bbgemm_blocked_gemm", "stencil3d_stencil3d_stencil"]:
        ds = DesignSpace(k)
        print(f"\n{k}: {len(ds.table)} designs, true Pareto front = {len(ds.true_front)} designs")
        for name, vals in ds.pragmas_possible_value.items():
            print(f"   {name}: {vals}")
        cfg = ds.config_of(7)
        print("   example design:", cfg, "->", ds.evaluate(ds.row_of(cfg)[0]))
