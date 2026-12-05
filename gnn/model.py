"""Active regression path of UCLA-VAST/GNN-DSE (BSD-3-Clause, see licenses/)."""

import itertools

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import JumpingKnowledge, TransformerConv, global_add_pool
from torch_geometric.utils import softmax


class Head(nn.Module):
    """Upstream utils.MLP with D=64, ELU hidden activations, no batch norm."""

    def __init__(self, out_dim=1):
        super().__init__()
        dims = (64, 32, 16, 8, out_dim)
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in itertools.pairwise(dims))
        for layer in self.layers:
            nn.init.xavier_normal_(layer.weight, gain=nn.init.calculate_gain("relu"))

    def forward(self, x):
        for layer in self.layers[:-1]:
            x = F.elu(layer(x))
        return self.layers[-1](x)


class AttentionPool(nn.Module):
    def __init__(self, gate):
        super().__init__()
        self.gate_nn = gate
        # Upstream MyGlobalAttention resets the supplied gate in its constructor.
        for layer in gate:
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()

    def forward(self, x, batch, size):
        gate = softmax(self.gate_nn(x), batch, num_nodes=size)
        return global_add_pool(gate * x, batch, size=size)


class Regressor(nn.Module):
    """Six one-head TransformerConv layers, JK-max, graph attention, and independent heads.

    ``out_dim=2`` gives the upstream classifier (task 'class'): one head whose
    two outputs are the logits of invalid and valid, trained with cross-entropy.
    """

    def __init__(self, in_channels, targets, out_dim=1):
        super().__init__()
        self.conv_first = TransformerConv(in_channels, 64)
        self.conv_layers = nn.ModuleList(TransformerConv(64, 64) for _ in range(5))
        self.jkn = JumpingKnowledge("max", channels=64, num_layers=2)
        self.gate_nn = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
        self.glob = AttentionPool(self.gate_nn)
        self.MLPs = nn.ModuleDict({name: Head(out_dim) for name in targets})

    def forward(self, graph):
        x = F.elu(self.conv_first(graph.x, graph.edge_index))
        layers = [x]
        for idx, conv in enumerate(self.conv_layers):
            x = conv(x, graph.edge_index)
            if idx < len(self.conv_layers) - 1:
                x = F.elu(x)
            layers.append(x)
        shared = self.glob(self.jkn(layers), graph.batch, graph.num_designs)
        return torch.cat([head(shared) for head in self.MLPs.values()], dim=1)


def sum_rmse(pred, true):
    # ||residual|| / sqrt(batch size) equals sqrt(mean squared error).
    # vector_norm also has a defined zero gradient for an exactly matched head.
    return (torch.linalg.vector_norm(pred - true, dim=0) / (true.shape[0] ** 0.5)).sum()
