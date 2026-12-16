"""Join DB4HLS labels and design inputs, keeping each program graph only once."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from .directives import parse_script
from .dump import DUMP_SHA256, import_dump

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SQL = ROOT / "data/db4hls.sql"
GRAPH_FILE = ROOT / "data/graphs.json.gz"
CACHE_FILE = ROOT / "data/prepared-v1.npz"
CLASS_CACHE_FILE = ROOT / "data/prepared-class-v1.npz"
CLASS_NAMES = ("invalid", "valid")
TARGETS = (
    "average_latency",
    "hls_lut",
    "hls_ff",
    "hls_dsp",
    "hls_bram",
    "best_latency",
    "worst_latency",
    "estimated_clock",
    "initiation_interval_min",
    "initiation_interval_max",
)
DEFAULT_TARGETS = TARGETS[:5]
RESOURCE_CAPACITY = {"hls_lut": 274080, "hls_ff": 548160, "hls_dsp": 2520, "hls_bram": 1824}
UNITS = {
    t: ("ns" if t == "estimated_clock" else "count" if t in RESOURCE_CAPACITY else "cycles")
    for t in TARGETS
}

JOIN = """
    FROM implementation i
    JOIN configuration c ON c.hash_configuration = i.hash_configuration
    JOIN configuration_space s ON s.id_configuration_space = c.id_configuration_space
    JOIN design d ON d.id_design = s.id_design
    JOIN hls_tool h ON h.id_hls_tool = i.id_hls_tool
    JOIN performance_results p ON p.id_performance_result = i.id_performance_results
    JOIN resource_results r ON r.id_resource_result = i.id_resource_results
"""
SELECT = """SELECT i.id_implementation,c.hash_configuration,c.id_configuration_space,c.config_script,
                   p.average_latency,r.hls_lut,r.hls_ff,r.hls_dsp,r.hls_bram,
                   p.best_latency,p.worst_latency,p.estimated_clock,p.initiation_interval_min,p.initiation_interval_max """
VALID = """ WHERE i.hls_exit_value = 0 AND p.average_latency>0 AND p.best_latency>0 AND p.worst_latency>0
    AND p.estimated_clock>0 AND p.initiation_interval_min>0 AND p.initiation_interval_max>0
    AND min(r.hls_lut,r.hls_ff,r.hls_dsp,r.hls_bram)>=0 """


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_templates():
    with gzip.open(GRAPH_FILE, "rt", encoding="utf-8") as f:
        return {int(k): v for k, v in json.load(f).items()}


def encode_script(script, slots, categories):
    knobs = parse_script(script)
    cats = np.zeros(len(slots), np.int16)
    values = np.zeros(len(slots), np.float32)
    for key, (category, number) in knobs.items():
        if key not in slots:
            raise ValueError(f"Directive location {key!r} is outside this space.")
        if category not in categories:
            raise ValueError(f"Unrecognised directive value {category!r}.")
        slot = slots[key]
        cats[slot], values[slot] = categories[category], number
    return cats, values, knobs


# Categories are part of the Tcl input schema. The model's categorical vocabulary
# is separately fitted on the training rows. Zero denotes a missing command.
CATEGORIES = (
    "absent",
    "clock",
    "unroll",
    "partition:block",
    "partition:cyclic",
    "partition:complete",
    "resource:RAM_1P_BRAM",
    "resource:RAM_2P_BRAM",
    "inline:off",
    "inline:on",
)
CATEGORY_IDS = {k: i for i, k in enumerate(CATEGORIES)}


def canonical_group(template, knobs):
    # Identical normalized commands for the same source variant and top
    # function must stay in one partition, even across exploration spaces.
    canonical = [template["source"], template["top"], template["tableless"], sorted(knobs.items())]
    return hashlib.sha256(json.dumps(canonical, separators=(",", ":")).encode()).hexdigest()


def extract(conn, templates, graph_digest):
    slots = {
        sid: {tuple(b["site"]): i for i, b in enumerate(t["bindings"])} for sid, t in templates.items()
    }
    query_count = lambda q: conn.execute(q).fetchone()[0]
    total = query_count("SELECT count(*) FROM implementation")
    success = query_count("SELECT count(*) FROM implementation WHERE hls_exit_value=0")
    n = query_count("SELECT count(*) " + JOIN + VALID)
    devices = conn.execute("SELECT DISTINCT h.technology " + JOIN + VALID).fetchall()
    if devices != [("xczu9eg-ffvb1156-2-e",)]:
        raise ValueError(f"Unexpected target device {devices}")
    width = max(map(len, slots.values()))
    ids, spaces = np.empty(n, np.int64), np.empty(n, np.int16)
    hashes, groups = np.empty(n, "S32"), np.empty(n, "S64")
    labels = np.empty((n, len(TARGETS)), np.float64)
    cats, values = np.zeros((n, width), np.int16), np.zeros((n, width), np.float32)
    for row, (key, digest, sid, script, *y) in enumerate(
        conn.execute(SELECT + JOIN + VALID + " ORDER BY i.id_implementation")
    ):
        cc, vv, knobs = encode_script(script, slots[sid], CATEGORY_IDS)
        group = canonical_group(templates[sid], knobs)
        ids[row], hashes[row], spaces[row], groups[row] = key, digest, sid, group
        labels[row] = y
        cats[row, : len(cc)], values[row, : len(vv)] = cc, vv
    if len(np.unique(ids)) != n or len(np.unique(hashes)) != n:
        raise ValueError("Unexpected repeated implementation ID or configuration hash.")
    audit = {
        "dump_sha256": DUMP_SHA256,
        "graphs_sha256": graph_digest,
        "cache_version": 1,
        "configurations": query_count("SELECT count(*) FROM configuration"),
        "synthesis_runs": total,
        "failed_exit_status": total - success,
        "successful_runs": success,
        "successful_runs_missing_join_or_target": success - n,
        "regression_rows": n,
        "canonical_configuration_groups": len(np.unique(groups)),
        "spaces": len(np.unique(spaces)),
        "top_functions": len({templates[int(s)]["top"] for s in spaces}),
        "device": devices[0][0],
        "exit_codes": dict(
            conn.execute("SELECT hls_exit_value,count(*) FROM implementation GROUP BY 1")
        ),
        "rows_by_space": dict(sorted(Counter(map(int, spaces)).items())),
    }
    arrays = {
        "ids": ids,
        "hashes": hashes,
        "spaces": spaces,
        "groups": groups,
        "labels": labels,
        "cats": cats,
        "values": values,
    }
    return arrays, audit


def prepare(sql=DEFAULT_SQL, cache=CACHE_FILE):
    sql, cache = Path(sql), Path(cache)
    digest = sha256(GRAPH_FILE)
    if sha256(sql) != DUMP_SHA256:
        raise ValueError("The SQL file differs from the uploaded db4hls.sql. See data/SHA256SUMS.")
    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            audit = json.loads(str(z["audit"]))
            if (
                audit.get("graphs_sha256") == digest
                and audit.get("dump_sha256") == DUMP_SHA256
                and audit.get("cache_version") == 1
            ):
                return {k: z[k] for k in z.files if k != "audit"}, audit
    print("Preparing DB4HLS from the SQL dump ...", flush=True)
    with sqlite3.connect(":memory:") as conn:
        import_dump(sql, conn)
        arrays, audit = extract(conn, read_templates(), digest)
    # Atomically publish a complete cache, including its provenance.
    cache.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=cache.parent, suffix=".npz", delete=False) as f:
        temp = Path(f.name)
    try:
        np.savez_compressed(temp, **arrays, audit=np.array(json.dumps(audit)))
        os.replace(temp, cache)
    finally:
        temp.unlink(missing_ok=True)
    return arrays, audit


def extract_failed(conn, templates, graph_digest):
    """Designs whose HLS run ended with a nonzero exit status (errors, crashes, timeouts).

    Upstream GNN-DSE labels such designs invalid (class 0) and every design with
    synthesis results valid (class 1).
    """
    slots = {
        sid: {tuple(b["site"]): i for i, b in enumerate(t["bindings"])} for sid, t in templates.items()
    }
    query = """SELECT i.id_implementation,c.hash_configuration,c.id_configuration_space,c.config_script,
                      i.hls_exit_value
               FROM implementation i JOIN configuration c ON c.hash_configuration = i.hash_configuration
               WHERE i.hls_exit_value <> 0 ORDER BY i.id_implementation"""
    rows = conn.execute(query).fetchall()
    n = len(rows)
    width = max(map(len, slots.values()))
    ids, spaces, exits = np.empty(n, np.int64), np.empty(n, np.int16), np.empty(n, np.int16)
    hashes, groups = np.empty(n, "S32"), np.empty(n, "S64")
    cats, values = np.zeros((n, width), np.int16), np.zeros((n, width), np.float32)
    for row, (key, digest, sid, script, code) in enumerate(rows):
        if sid not in templates:
            raise ValueError(f"Failed implementation {key} uses space {sid}, which has no graph.")
        cc, vv, knobs = encode_script(script, slots[sid], CATEGORY_IDS)
        ids[row], hashes[row], spaces[row], exits[row] = key, digest, sid, code
        groups[row] = canonical_group(templates[sid], knobs)
        cats[row, : len(cc)], values[row, : len(vv)] = cc, vv
    audit = {
        "dump_sha256": DUMP_SHA256,
        "graphs_sha256": graph_digest,
        "cache_version": 1,
        "failed_rows": n,
        "failed_rows_by_space": dict(sorted(Counter(map(int, spaces)).items())),
    }
    arrays = {
        "ids": ids,
        "hashes": hashes,
        "spaces": spaces,
        "groups": groups,
        "cats": cats,
        "values": values,
        "exit_codes": exits,
    }
    return arrays, audit


def prepare_class(sql=DEFAULT_SQL, cache=CLASS_CACHE_FILE):
    """Regression rows (valid, in their original order and indices) followed by failed rows (invalid).

    Because the successful rows keep their indices, a regression split manifest
    applies unchanged to the first ``n_success`` rows.
    """
    ok, audit = prepare(sql)
    cache = Path(cache)
    digest = audit["graphs_sha256"]
    failed = None
    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            fa = json.loads(str(z["audit"]))
            if (
                fa.get("graphs_sha256") == digest
                and fa.get("dump_sha256") == DUMP_SHA256
                and fa.get("cache_version") == 1
            ):
                failed = {k: z[k] for k in z.files if k != "audit"}
    if failed is None:
        print("Extracting failed synthesis runs for classification ...", flush=True)
        with sqlite3.connect(":memory:") as conn:
            import_dump(sql, conn)
            failed, fa = extract_failed(conn, read_templates(), digest)
        with tempfile.NamedTemporaryFile(dir=cache.parent, suffix=".npz", delete=False) as f:
            temp = Path(f.name)
        try:
            np.savez_compressed(temp, **failed, audit=np.array(json.dumps(fa)))
            os.replace(temp, cache)
        finally:
            temp.unlink(missing_ok=True)
    n_ok, n_bad = len(ok["ids"]), len(failed["ids"])
    if np.intersect1d(ok["ids"], failed["ids"]).size or np.intersect1d(ok["hashes"], failed["hashes"]).size:
        raise ValueError("A design appears as both a successful and a failed implementation.")
    data = {k: np.concatenate([ok[k], failed[k]]) for k in ("ids", "hashes", "spaces", "groups", "cats", "values")}
    data["labels"] = np.concatenate([ok["labels"], np.full((n_bad, ok["labels"].shape[1]), np.nan)])
    data["valid"] = np.concatenate([np.ones(n_ok, np.int64), np.zeros(n_bad, np.int64)])
    data["exit_codes"] = np.concatenate([np.zeros(n_ok, np.int16), failed["exit_codes"]])
    data["n_success"] = n_ok
    audit = {**audit, "classification_rows": n_ok + n_bad, "valid_rows": n_ok, "invalid_rows": n_bad}
    return data, audit


def transform(y, targets, inverse=False):
    out = np.asarray(y, dtype=np.float64).copy()
    for j, name in enumerate(targets):
        if name in RESOURCE_CAPACITY:
            capacity = RESOURCE_CAPACITY[name]
            out[:, j] = out[:, j] * capacity if inverse else out[:, j] / capacity
        elif name != "estimated_clock":
            out[:, j] = 1e7 * np.exp2(-out[:, j]) if inverse else np.log2(1e7 / out[:, j])
    if not np.isfinite(out).all():
        raise FloatingPointError("A non-finite value occurred in the target transformation.")
    return out
