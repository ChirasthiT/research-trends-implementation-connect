"""Read only the INSERT data in this particular public MySQL export into SQLite."""

from __future__ import annotations

import hashlib
import re
import sqlite3
from pathlib import Path

DUMP_SHA256 = "b0ef570490fcb9d54f2dbe92c1edf88239b6d6b21c0118e702d39b047c9da9bd"
# Column order follows CREATE TABLE in the supplied dump.
SCHEMAS = {
    "algorithm": "name TEXT, id_algorithm INTEGER PRIMARY KEY",
    "benchmark": "name TEXT, version TEXT, website TEXT, id_benchmark INTEGER PRIMARY KEY",
    "design": "name TEXT, id_design INTEGER PRIMARY KEY, id_algorithm INTEGER, relative_path TEXT, src_files TEXT, testbench_file TEXT",
    "configuration_space": "configuration_space_descriptor TEXT, top_module TEXT, id_configuration_space INTEGER PRIMARY KEY, id_design INTEGER, name TEXT",
    "configuration": "id_configuration_space INTEGER, hash_configuration TEXT PRIMARY KEY, config TEXT, config_script TEXT",
    "implementation": "timeout REAL, hls_execution_time TEXT, hls_exit_value INTEGER, id_implementation INTEGER PRIMARY KEY, id_hls_tool INTEGER, id_host INTEGER, id_performance_results INTEGER, id_resource_results INTEGER, timestamp TEXT, hash_configuration TEXT",
    "performance_results": "estimated_clock REAL, target_clock REAL, best_latency INTEGER, worst_latency INTEGER, initiation_interval_min INTEGER, initiation_interval_max INTEGER, id_performance_result INTEGER PRIMARY KEY, average_latency INTEGER",
    "resource_results": "hls_ff INTEGER, hls_lut INTEGER, hls_bram INTEGER, hls_dsp INTEGER, id_resource_result INTEGER PRIMARY KEY",
    "hls_tool": "name TEXT, version TEXT, vendor TEXT, technology TEXT, id_hls_tool INTEGER PRIMARY KEY",
}
_PREFIX = re.compile(r"INSERT INTO `(\w+)` VALUES ")
_STRING = r"'(?:[^'\\]|\\.)*'"
_TOKEN = re.compile(rf"({_STRING}|NULL|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)([,\)])")
_ESCAPE = re.compile(r"\\(.)")
_ESCAPES = {"0": "\0", "b": "\b", "n": "\n", "r": "\r", "t": "\t", "Z": "\x1a"}


def rows(values: str):
    pos = 0
    while pos < len(values):
        if values[pos] != "(":
            raise ValueError(f"Expected an opening parenthesis at offset {pos}.")
        pos += 1
        row = []
        while True:
            m = _TOKEN.match(values, pos)
            if not m:
                raise ValueError(f"Unknown dump syntax at offset {pos}.")
            token, stop = m.groups()
            if token[0] == "'":
                token = _ESCAPE.sub(lambda x: _ESCAPES.get(x[1], x[1]), token[1:-1])
            elif token == "NULL":
                token = None
            row.append(token)
            pos = m.end()
            if stop == ")":
                break
        yield row
        if pos == len(values) - 1 and values[pos] == ";":
            return
        if pos >= len(values) or values[pos] != ",":
            raise ValueError(f"Expected a row separator at offset {pos}.")
        pos += 1


def import_dump(path: Path, conn: sqlite3.Connection) -> str:
    digest = hashlib.sha256()
    with conn, path.open("rb") as src:
        for name, schema in SCHEMAS.items():
            conn.execute(f"CREATE TABLE {name} ({schema})")
        for line in src:
            digest.update(line)
            if not line.startswith(b"INSERT INTO "):
                continue
            statement = line.decode("utf-8").rstrip()
            match = _PREFIX.match(statement)
            if match is None:
                raise ValueError("Unexpected INSERT structure in DB4HLS dump.")
            name = match[1]
            if name in SCHEMAS:
                columns = SCHEMAS[name].count(",") + 1
                placeholders = ",".join("?" for _ in range(columns))
                conn.executemany(
                    f"INSERT INTO {name} VALUES ({placeholders})", rows(statement[match.end() :])
                )
    if digest.hexdigest() != DUMP_SHA256:
        raise ValueError(
            f"This project is paired with the supplied db4hls.sql (SHA-256 {DUMP_SHA256}). Found {digest.hexdigest()}."
        )
    return digest.hexdigest()
