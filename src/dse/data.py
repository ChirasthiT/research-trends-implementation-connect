"""Load and encode a DB4HLS configuration space.

The encoding follows the Phase 1 notebook (``load_and_preprocess_space``) so the two
phases see identical features, with two differences needed for search:

* failed syntheses (``hls_exit_value != 0``) are **kept** and flagged infeasible,
  because a search strategy can propose them and must pay for the evaluation;
* constant columns are dropped (they carry no information for any model).

Directive factors are min-max scaled linearly, as in Phase 1 and Sun et al. (Sec. 3.2):
e.g. factors {2, 5, 10} -> {0, 0.375, 1}.
"""

from __future__ import annotations

import ast
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = REPO_ROOT / "data" / "db4hls.db"

# The three spaces studied in Phase 1.
PHASE1_SPACES = {1: "aes_notable", 365: "backprop_weights3", 331: "stencil2d"}

OBJECTIVES = ("latency", "lut")  # both minimised


@dataclass
class Space:
    cs_id: int
    name: str
    X: np.ndarray                  # (n, d) encoded features in [0, 1]
    Y: np.ndarray                  # (n, 2) [average_latency, hls_lut]; NaN where infeasible
    feasible: np.ndarray           # (n,) bool
    feature_names: list[str]
    configs: list[str] = field(repr=False)

    @property
    def n(self) -> int:
        return len(self.X)

    def summary(self) -> dict:
        return {
            "cs_id": self.cs_id,
            "space": self.name,
            "points": self.n,
            "feasible": int(self.feasible.sum()),
            "infeasible": int((~self.feasible).sum()),
            "features": self.X.shape[1],
        }


def _encode(records: list[dict]) -> tuple[pd.DataFrame, list[str]]:
    df = pd.DataFrame(records)
    parts: list[pd.Series | pd.DataFrame] = []
    for col in df.columns:
        s = df[col]
        if s.nunique() <= 1:
            continue  # constant knob in this space
        try:
            v = s.astype(float)
            parts.append(((v - v.min()) / (v.max() - v.min())).rename(f"{col}_scaled"))
            continue
        except (ValueError, TypeError):
            pass
        low = s.astype(str).str.lower()
        if low.isin(["on", "off"]).all():
            parts.append((low == "on").astype(float).rename(f"{col}_bool"))
        else:
            parts.append(pd.get_dummies(s, prefix=col, dtype=float))
    enc = pd.concat(parts, axis=1)
    return enc, list(enc.columns)


def load_space(cs_id: int, db_path: Path | str = DEFAULT_DB, name: str | None = None) -> Space:
    """Return every configuration of a space with its objectives and feasibility."""
    db_path = Path(db_path)
    if not db_path.exists():
        raise FileNotFoundError(
            f"{db_path} not found. Download https://www.db4hls.inf.usi.ch/db4hls.sql to data/ "
            "and run scripts/import_sql_to_sqlite.py"
        )
    query = """
    SELECT c.config, i.hls_exit_value, p.average_latency, r.hls_lut
    FROM configuration c
    JOIN implementation i ON c.hash_configuration = i.hash_configuration
    LEFT JOIN performance_results p ON i.id_performance_results = p.id_performance_result
    LEFT JOIN resource_results r ON i.id_resource_results = r.id_resource_result
    WHERE c.id_configuration_space = ?
    ORDER BY c.hash_configuration
    """
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(query, (cs_id,)).fetchall()
    if not rows:
        raise ValueError(f"configuration space {cs_id} has no implementations")

    records, ys, feas, cfgs = [], [], [], []
    for cfg_str, exit_value, lat, lut in rows:
        cfg = ast.literal_eval(cfg_str)
        item = {}
        for idx, val in enumerate(cfg):
            if isinstance(val, (list, tuple)):  # array partition: (type, factor) in either order
                kind, factor = (val[1], val[0]) if str(val[0]).isdigit() else (val[0], val[1])
                item[f"p_{idx}_type"] = kind
                item[f"p_{idx}_factor"] = factor
            else:
                item[f"p_{idx}"] = val
        records.append(item)
        ok = exit_value == 0 and lat is not None and lut is not None and float(lat) > 0
        feas.append(ok)
        ys.append([float(lat), float(lut)] if ok else [np.nan, np.nan])
        cfgs.append(cfg_str)

    enc, names = _encode(records)
    return Space(
        cs_id=cs_id,
        name=name or PHASE1_SPACES.get(cs_id, f"cs{cs_id}"),
        X=enc.to_numpy(dtype=np.float64),
        Y=np.asarray(ys, dtype=np.float64),
        feasible=np.asarray(feas, dtype=bool),
        feature_names=names,
        configs=cfgs,
    )
