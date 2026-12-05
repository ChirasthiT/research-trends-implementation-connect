"""Training-only feature fitting and memory-bounded batches of DB4HLS program graphs."""

from __future__ import annotations

import numpy as np
import torch
from torch_geometric.data import Data

from .data import CATEGORIES

FIELD_ORDER = ("type", "pragma", "numeric", "instruction", "function", "block")


def fit_vocab(templates, data, train):
    fields = {k: set() for k in FIELD_ORDER if k != "numeric"}
    fields["pragma"].add("none")
    for sid in np.unique(data["spaces"][train]):
        g = templates[int(sid)]
        positions = len(g["bindings"])
        idx = train[data["spaces"][train] == sid]
        fields["pragma"].update(CATEGORIES[k] for k in np.unique(data["cats"][idx, :positions]))
        for kind, inst, fun, block in g["nodes"]:
            for k, val in (("type", kind), ("instruction", inst), ("function", fun), ("block", block)):
                fields[k].add(val)
    return {k: sorted(vals) for k, vals in fields.items()}


class Graphs:
    def __init__(self, templates, vocab):
        self.positions = {}
        self.width = 0
        for field in FIELD_ORDER:
            if field == "numeric":
                self.numeric = self.width
                self.width += 1
                continue
            self.positions[field] = {v: self.width + i for i, v in enumerate(vocab[field])}
            self.width += len(vocab[field])
        self.category_col = torch.tensor([self.positions["pragma"].get(c, -1) for c in CATEGORIES])
        self.base, self.edges, self.sites = {}, {}, {}
        self.sizes = {}
        for sid, g in templates.items():
            base = torch.zeros(len(g["nodes"]), self.width)
            for i, (kind, inst, fun, block) in enumerate(g["nodes"]):
                fields = (("type", kind), ("instruction", inst), ("function", fun), ("block", block))
                for f, v in fields:
                    col = self.positions[f].get(v)
                    if col is not None:
                        base[i, col] = 1
                if kind != 3:
                    base[i, self.positions["pragma"]["none"]] = 1
            self.sizes[sid] = len(g["nodes"])
            self.base[sid] = base
            self.edges[sid] = torch.tensor(
                [(e[0], e[1]) for e in g["edges"]], dtype=torch.long
            ).T.contiguous()
            self.sites[sid] = torch.tensor([b["node"] for b in g["bindings"]], dtype=torch.long)

    def inputs(self, sid, cats, values):
        base, sites = self.base[sid].clone(), self.sites[sid]
        cols = self.category_col[torch.as_tensor(cats[: len(sites)], dtype=torch.long)]
        known = cols >= 0
        base[sites[known], cols[known]] = 1
        base[sites, self.numeric] = torch.as_tensor(values[: len(sites)], dtype=torch.float32)
        return base

    def batches(self, indices, spaces, max_graphs, max_nodes):
        batch, total = [], 0
        for i in indices:
            n = self.sizes[int(spaces[i])]
            if batch and (len(batch) == max_graphs or (max_nodes and total + n > max_nodes)):
                yield batch
                batch, total = [], 0
            batch.append(i)
            total += n
        if batch:
            yield batch

    def batch(self, indices, arrays, device):
        nodes, edges, membership = [], [], []
        offset = 0
        for j, i in enumerate(indices):
            sid = int(arrays["spaces"][i])
            x = self.inputs(sid, arrays["cats"][i], arrays["values"][i])
            nodes.append(x)
            edges.append(self.edges[sid] + offset)
            membership.append(torch.full((x.size(0),), j, dtype=torch.long))
            offset += x.size(0)
        g = Data(x=torch.cat(nodes), edge_index=torch.cat(edges, 1), batch=torch.cat(membership))
        g.num_designs = len(indices)
        return g.to(device)
