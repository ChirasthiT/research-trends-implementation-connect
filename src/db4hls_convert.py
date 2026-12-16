"""
Convert the DB4HLS MySQL dump (db4hls.sql) into a SQLite file (db4hls.sqlite).

Why: the official DB4HLS release is a MySQL dump. SQLite ships with Python, so
after this one-time step nobody on the team needs to install MySQL.

Usage:
    python src/db4hls_convert.py path/to/db4hls.sql            # -> data/db4hls.sqlite
    python src/db4hls_convert.py path/to/DB4HLS.zip            # zip also works

Source data: DB4HLS, Ferretti et al., IEEE Embedded Systems Letters 2021,
https://www.db4hls.inf.usi.ch/
"""

import io
import os
import re
import sqlite3
import sys
import zipfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root (this file is in src/)
OUT = os.path.join(HERE, "data", "db4hls.sqlite")


def open_dump(path):
    if path.endswith(".zip"):
        z = zipfile.ZipFile(path)
        name = next(n for n in z.namelist() if n.endswith(".sql"))
        return io.TextIOWrapper(z.open(name), encoding="utf-8", errors="replace")
    return open(path, encoding="utf-8", errors="replace")


def parse_values(text):
    """Parse "(1,'a',NULL),(2,'b\\'c',3.5)" into a list of tuples."""
    rows, row, i, n = [], [], 0, len(text)
    while i < n:
        c = text[i]
        if c == "(":
            row = []
            i += 1
        elif c == ")":
            rows.append(tuple(row))
            i += 1
        elif c in ",; \n":
            i += 1
        elif c == "'":
            i += 1
            buf = []
            while True:
                ch = text[i]
                if ch == "\\":
                    nxt = text[i + 1]
                    buf.append({"n": "\n", "t": "\t", "r": "\r", "0": "\0"}.get(nxt, nxt))
                    i += 2
                elif ch == "'":
                    if i + 1 < n and text[i + 1] == "'":  # '' escape
                        buf.append("'")
                        i += 2
                    else:
                        i += 1
                        break
                else:
                    buf.append(ch)
                    i += 1
            row.append("".join(buf))
        else:
            j = i
            while j < n and text[j] not in ",)":
                j += 1
            tok = text[i:j].strip()
            if tok.upper() == "NULL":
                row.append(None)
            else:
                try:
                    row.append(int(tok))
                except ValueError:
                    row.append(float(tok))
            i = j
    return rows


def convert(dump_path, out_path=OUT):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if os.path.exists(out_path):
        os.remove(out_path)
    db = sqlite3.connect(out_path)
    columns = {}
    current, cols = None, []
    for line in open_dump(dump_path):
        m = re.match(r"CREATE TABLE `(\w+)`", line)
        if m:
            current, cols = m.group(1), []
            continue
        if current and line.startswith("  `"):
            cols.append(re.match(r"  `(\w+)`", line).group(1))
            continue
        if current and line.startswith(")"):
            columns[current] = cols
            db.execute(f"CREATE TABLE {current} ({', '.join(cols)})")
            current = None
            continue
        m = re.match(r"INSERT INTO `(\w+)` VALUES (.*)", line, re.S)
        if m:
            table, rows = m.group(1), parse_values(m.group(2))
            marks = ",".join("?" * len(columns[table]))
            db.executemany(f"INSERT INTO {table} VALUES ({marks})", rows)
            print(f"  {table:<24} +{len(rows):>7} rows")
    db.commit()
    db.close()
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    convert(sys.argv[1])
