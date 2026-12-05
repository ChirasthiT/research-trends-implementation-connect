"""Check the port against the pinned upstream regression path on actual DB4HLS graphs."""

from __future__ import annotations

import ast
import sys
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import JumpingKnowledge
from torch_geometric.nn.inits import reset
from torch_geometric.utils import scatter, softmax

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gnn.data import DEFAULT_TARGETS, prepare, read_templates, transform
from gnn.graphs import Graphs, fit_vocab
from gnn.model import Regressor, sum_rmse
from reference.pyg_2_0_2.transformer_conv import (
    TransformerConv as LegacyTransformerConv,
)


def definitions(file, names, namespace):
    # The original files import logging/Redis/training globals at module level.
    # Load just their verbatim class/function definitions for this reference test.
    source = (ROOT / "reference/GNN-DSE" / file).read_text(encoding="utf-8")
    tree = ast.parse(source)
    tree.body = [node for node in tree.body if getattr(node, "name", None) in names]
    if len(tree.body) != len(names):
        raise ValueError(f"Missing upstream definitions in {file}")
    exec(compile(tree, file, "exec"), namespace)  # noqa: S102 - pinned source definitions only


def check():
    torch.set_num_threads(1)
    torch.manual_seed(100)
    targets = list(DEFAULT_TARGETS)
    flags = SimpleNamespace(
        task="regression",
        gnn_type="transformer",
        no_graph=False,
        only_pragma=False,
        encode_edge=False,
        num_layers=6,
        D=64,
        target=targets,
        activation="elu",
        jkn_enable=True,
        jkn_mode="max",
        node_attention=True,
        loss="RMSE",
        subtask="train",
    )
    # Modern PyG exposes sum/scatter without the old compiled torch_scatter import.
    scope = {
        "torch": torch,
        "nn": nn,
        "F": F,
        "FLAGS": flags,
        "TransformerConv": LegacyTransformerConv,
        "JumpingKnowledge": JumpingKnowledge,
        "OrderedDict": OrderedDict,
        "Sequential": nn.Sequential,
        "Linear": nn.Linear,
        "ReLU": nn.ReLU,
        "softmax": softmax,
        "reset": reset,
        "scatter_add": lambda src, index, dim, dim_size: scatter(
            src, index, dim, dim_size, reduce="sum"
        ),
    }
    definitions("utils.py", {"MLP", "create_act", "_get_y_with_target"}, scope)
    definitions("nn_att.py", {"MyGlobalAttention"}, scope)
    definitions("model.py", {"Net"}, scope)
    data, _ = prepare()
    templates = read_templates()
    # Two designs from one kernel and two from other kernels; positive labels and real edges.
    rows = np.array(
        [
            *np.flatnonzero(data["spaces"] == 440)[:2],
            np.flatnonzero(data["spaces"] == 396)[0],
            np.flatnonzero(data["spaces"] == 447)[0],
        ]
    )
    gram = Graphs(templates, fit_vocab(templates, data, rows))
    batch = gram.batch(rows, data, "cpu")
    true = torch.from_numpy(transform(data["labels"][rows, : len(targets)], targets).astype(np.float32))
    for j, t in enumerate(targets):
        setattr(batch, t, true[:, j])
    old = scope["Net"](gram.width)
    new = Regressor(gram.width, targets)
    new.load_state_dict(old.state_dict(), strict=True)
    outputs, old_loss, _ = old(batch)
    expected = torch.cat(list(outputs.values()), 1)
    pred = new(batch)
    loss = sum_rmse(pred, true)
    torch.testing.assert_close(pred, expected, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(loss, old_loss, atol=2e-6, rtol=1e-6)
    old_loss.backward()
    loss.backward()
    other = dict(old.named_parameters())
    worst_grad = 0.0
    for name, param in new.named_parameters():
        ref = other[name].grad
        torch.testing.assert_close(param.grad, ref, atol=3e-5, rtol=3e-5)
        worst_grad = max(worst_grad, float((param.grad - ref).abs().max()))
    print(f"Passed for {len(rows)} real graphs and {len(targets)} heads on CPU with shared weights.")
    print(f"Max absolute prediction difference: {(pred - expected).abs().max().item():.3g}")
    print(f"Absolute loss difference: {abs(loss.item() - old_loss.item()):.3g}")
    print(f"Max absolute gradient difference: {worst_grad:.3g}")


if __name__ == "__main__":
    check()
