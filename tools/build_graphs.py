"""Rebuild the bundled ProGraML templates from the pinned MachSuite sources (optional, Linux)."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import sqlite3
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gnn.directives import parse_line
from gnn.dump import import_dump


def compile_graph(source, tableless, binary_dir):
    code = source.read_text()
    if tableless:
        old = "#define BACK_TO_TABLES"
        if code.count(old) != 1:
            raise ValueError("Unexpected MachSuite AES source")
        code = code.replace(old, "/* DB4HLS tableless AES variant */")
    inc = subprocess.check_output(["gcc", "-print-file-name=include"], text=True).strip()
    multiarch = subprocess.check_output(["gcc", "-print-multiarch"], text=True).strip()
    cmd = [
        str(binary_dir / "clang2graph-10"),
        "-xc",
        "-",
        "-std=gnu11",
        "-O0",
        "-fno-discard-value-names",
        "-I",
        str(source.parent),
        "-I",
        str(ROOT / "sources/MachSuite/common"),
        "-isystem",
        inc,
        "-isystem",
        "/usr/include/" + multiarch,
    ]
    proto = subprocess.run(cmd, input=code.encode(), stdout=subprocess.PIPE, check=True).stdout
    result = subprocess.run(
        [str(binary_dir / "graph2json"), "--stdin_fmt=pb"],
        input=proto,
        stdout=subprocess.PIPE,
        check=True,
    )
    return json.loads(result.stdout), code


def ir(node):
    return node.get("features", {}).get("full_text", [""])[0]


def reachable(program, top):
    """Retain the entry, transitive callees, their shared constants, and the external root."""
    names = [f["name"] for f in program["graph"]["function"]]
    nodes = program["nodes"]
    by_fun = defaultdict(list)
    for n in nodes:
        if n["id"] and n["type"] != 2:
            by_fun[names[n["function"]]].append(n)
    todo, seen = [top], set()
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        if name not in by_fun:
            raise KeyError(f"Missing function {name}")
        for n in by_fun[name]:
            if n["text"] == "call":
                m = re.search(r"@([\w.$-]+)\(", ir(n))
                if m and m[1] in by_fun:
                    todo.append(m[1])
    keep = {n["id"] for name in seen for n in by_fun[name]} | {0}
    constants = {n["id"] for n in nodes if n["type"] == 2}
    for e in program["links"]:
        if e["source"] in constants and e["target"] in keep:
            keep.add(e["source"])
    edges = [e for e in program["links"] if e["source"] in keep and e["target"] in keep]
    return names, [n for n in nodes if n["id"] in keep], edges, by_fun


def loop_order(source, fun):
    # Strip comments, then isolate the C definition with brace balancing.
    code = re.sub(r"/\*.*?\*/|//[^\n]*", "", source, flags=re.DOTALL)
    match = re.search(r"\b" + re.escape(fun) + r"\s*\([^;{}]*\)\s*\{", code)
    if not match:
        raise ValueError(f"Cannot locate {fun} in C source")
    start, depth = match.end(), 1
    end = start
    while depth:
        depth += (code[end] == "{") - (code[end] == "}")
        end += 1
    return [m[1] or "" for m in re.finditer(r"(?:(\b\w+)\s*:\s*)?\b(?:for|while)\s*\(", code[start:end])]


def loop_anchor(name, fnodes, site_names, source, fun):
    # In -O0 IR the loop condition branches to the named for/while body.
    branches = [
        n
        for n in fnodes
        if n["text"] == "br"
        and ir(n).startswith("br i1 ")
        and re.search(r"label %(?:for|while)\.body\d*\b", ir(n))
    ]
    labels = loop_order(source, fun)
    if len(labels) != len(branches):
        raise ValueError(f"{fun}: {len(labels)} C loops vs {len(branches)} loop tests")
    if name in labels:
        idx, method = labels.index(name), "source loop label"
    elif labels and not any(labels) and len(labels) == len(site_names):
        # DB4HLS names otherwise unlabeled backprop loops. Site order in the
        # original Tcl follows lexical C loop order, including nested loops.
        idx, method = site_names.index(name), "lexical loop order (DB4HLS backprop labels)"
    else:
        raise ValueError(f"Cannot match {fun}/{name}")
    branch = branches[idx]
    cond = re.match(r"br i1 (%[\w.]+),", ir(branch))
    definitions = [
        n for n in fnodes if cond and n["block"] == branch["block"] and ir(n).startswith(cond[1] + " = ")
    ]
    return (definitions or [branch])[-1], method


def make_template(graph, source, top, sites):
    names, selected, edges, by_fun = reachable(graph, top)
    ids = {n["id"]: idx for idx, n in enumerate(selected)}
    used_funs = sorted({n["function"] for n in selected if n["id"] and n["type"] != 2})
    fmap = {f: i for i, f in enumerate(used_funs)}
    blocks = sorted({(n["function"], n["block"]) for n in selected if n["id"] and n["type"] != 2})
    bmap = {b: i for i, b in enumerate(blocks)}

    def fblock(n):
        if not n["id"] or n["type"] == 2:
            return -1, -1
        return fmap[n["function"]], bmap[n["function"], n["block"]]

    nodes = [[n["type"], n["text"], *fblock(n)] for n in selected]
    links = [[ids[e["source"]], ids[e["target"]], e["flow"], e["position"]] for e in edges]
    bindings = []
    for pos, site in enumerate(sites):
        kind, fun, loc, _dim = site
        fnodes = by_fun.get(fun or top, [])
        if kind == "clock":
            anchor, method = by_fun[top][0], "top entry"
        elif fun == "merget" and top == "merge":
            # The SQL really spells this "merget". Do not invent a match in the C source.
            anchor, method = selected[0], "unresolved Tcl function merget (external root)"
        elif kind == "unroll":
            loops = [s[2] for s in sites if s[:2] == ("unroll", fun)]
            anchor, method = loop_anchor(loc, fnodes, loops, source, fun)
        elif kind == "inline":
            anchor, method = fnodes[0], "callee entry"
        else:
            if "->" in loc:
                member = re.escape(loc.split("->")[1])
                matches = [
                    n
                    for n in fnodes
                    if n["text"] == "getelementptr" and re.match(r"%" + member + r"\d* = ", ir(n))
                ]
                method = "struct member GEP"
            else:
                symbol = re.escape(loc)
                matches = [
                    n
                    for n in fnodes
                    if n["text"] == "alloca" and re.match(r"%" + symbol + r"(?:\.addr)? = ", ir(n))
                ]
                method = "local/argument alloca"
            if not matches:
                raise ValueError(f"Unresolved array {fun}/{loc}")
            anchor = matches[0]
        base = ids[anchor["id"]]
        pragma = len(nodes)
        nodes.append([3, kind, *fblock(anchor)])
        links.extend([[base, pragma, 3, pos], [pragma, base, 3, pos]])
        bindings.append(
            {"site": site, "node": pragma, "anchor": base, "method": method, "ir": ir(anchor)}
        )
    # Same fixed-point rule as upstream prune_redundant_nodes (outdegree zero).
    alive = set(range(len(nodes)))
    while True:
        outgoing = {a for a, b, _, _ in links if a in alive and b in alive}
        if outgoing == alive:
            break
        alive = outgoing
    remap = {i: j for j, i in enumerate(sorted(alive))}
    for item in bindings:
        item["node"], item["anchor"] = remap[item["node"]], remap[item["anchor"]]
    return {
        "nodes": [nodes[i] for i in sorted(alive)],
        "edges": [[remap[a], remap[b], f, p] for a, b, f, p in links if a in alive and b in alive],
        "bindings": bindings,
        "functions": [names[f] for f in used_funs],
    }


def structural_signature(template):
    """Compare two independently compiled graphs while ignoring arbitrary operand IDs."""
    nodes = template["nodes"]
    anchors = {}
    for i, n in enumerate(nodes):
        if n[0] == 0:
            anchors[i] = ("op", len(anchors))
    for binding in template["bindings"]:
        anchors[binding["node"]] = ("pragma", *binding["site"])
    neighbors = defaultdict(list)
    for a, b, flow, position in template["edges"]:
        if a not in anchors:
            neighbors[a].append(("out", anchors[b], flow, position))
        if b not in anchors:
            neighbors[b].append(("in", anchors[a], flow, position))
    keys = [
        (tuple(n), anchors.get(i, ("operand", tuple(sorted(neighbors[i]))))) for i, n in enumerate(nodes)
    ]
    edges = Counter((keys[a], keys[b], flow, pos) for a, b, flow, pos in template["edges"])
    return Counter(keys), edges


def build(conn, bin_dir, out):
    # Use every recorded input script, regardless of outcome. Only structural
    # site names are used here. HLS reports are never read by graph generation.
    site_order = defaultdict(dict)
    for sid, script in conn.execute(
        "SELECT id_configuration_space,config_script FROM configuration ORDER BY rowid"
    ):
        for line in script.splitlines():
            if line.strip():
                key, _, _ = parse_line(line.strip())
                site_order[sid].setdefault(key, None)
    sources, templates = {}, {}
    rows = conn.execute("""SELECT s.id_configuration_space, s.top_module, d.name, d.relative_path, d.src_files
                           FROM configuration_space s JOIN design d USING(id_design) ORDER BY 1""")
    for sid, top, design, directory, files in rows:
        src = next(f.strip() for f in files.split(",") if f.strip().endswith(".c"))
        source = ROOT / "sources" / directory / src
        tableless = design == "notable-noexpanded"
        key = (source, tableless)
        if key not in sources:
            sources[key] = compile_graph(source, tableless, bin_dir)
        program, code = sources[key]
        template = make_template(program, code, top, list(site_order[sid]))
        template.update(top=top, design=design, source=f"{directory}/{src}", tableless=tableless)
        templates[str(sid)] = template
    released = ROOT / "data/graphs.json.gz"
    if released.exists():
        original = json.loads(gzip.decompress(released.read_bytes()))
        if original.keys() != templates.keys():
            raise ValueError("Rebuilt configuration-space IDs differ from the release.")
        for sid, template in templates.items():
            if structural_signature(original[sid]) != structural_signature(template):
                raise ValueError(f"Rebuilt graph for space {sid} differs from the release.")
        print("All rebuilt nodes, directed edges, positions and pragma sites match the release.")
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(templates, separators=(",", ":"), sort_keys=True).encode()
    out.write_bytes(gzip.compress(raw, compresslevel=9, mtime=0))
    fields = [
        "space",
        "top",
        "source",
        "kind",
        "function",
        "target",
        "dimension",
        "node",
        "anchor",
        "method",
        "anchor_IR",
    ]
    with out.with_name("graph_bindings.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        for sid, t in templates.items():
            for b in t["bindings"]:
                writer.writerow(
                    [
                        sid,
                        t["top"],
                        t["source"],
                        *b["site"],
                        b["node"],
                        b["anchor"],
                        b["method"],
                        b["ir"],
                    ]
                )
    print(f"Built {len(templates)} configuration-space templates.", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--programl-bin", required=True, type=Path)
    p.add_argument("--sql", type=Path, default=ROOT / "data/db4hls.sql")
    p.add_argument("--out-dir", type=Path, default=ROOT / "rebuilt_graphs")
    args = p.parse_args()
    with sqlite3.connect(":memory:") as connection:
        import_dump(args.sql, connection)
        build(connection, args.programl_bin, args.out_dir / "graphs.json.gz")
