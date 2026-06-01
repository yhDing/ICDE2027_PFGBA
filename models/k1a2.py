'''
Degree Edge Kernel & Median Aggregation
'''

import math
from copy import deepcopy
from typing import Optional, Tuple, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import utils

def _remove_self_loops(
    edge_index: torch.Tensor,
    edge_weight: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Remove self-loops from COO edge_index (2, E)."""
    src, dst = edge_index
    mask = (src != dst)
    edge_index = edge_index[:, mask]
    if edge_weight is None:
        return edge_index, None
    return edge_index, edge_weight[mask]


def _add_self_loops(
    edge_index: torch.Tensor,
    edge_weight: Optional[torch.Tensor],
    num_nodes: int,
    fill_value: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    device = edge_index.device
    loop = torch.arange(num_nodes, device=device, dtype=edge_index.dtype)
    loop_index = torch.stack([loop, loop], dim=0)  # (2, N)

    if edge_weight is None:
        loop_weight = torch.full((num_nodes,), fill_value, device=device)
        edge_index = torch.cat([edge_index, loop_index], dim=1)
        edge_weight = loop_weight
    else:
        loop_weight = torch.full(
            (num_nodes,), fill_value, device=device, dtype=edge_weight.dtype
        )
        edge_index = torch.cat([edge_index, loop_index], dim=1)
        edge_weight = torch.cat([edge_weight, loop_weight], dim=0)

    return edge_index, edge_weight


def _gcn_norm(
    edge_index: torch.Tensor,
    edge_weight: Optional[torch.Tensor],
    num_nodes: int,
    add_self_loops: bool = True,
    fill_value: float = 1.0,
    eps: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if edge_weight is None:
        edge_weight = torch.ones((edge_index.size(1),), device=edge_index.device)

    # Remove pre-existing self-loops, then (optionally) add exactly one loop per node.
    edge_index, edge_weight = _remove_self_loops(edge_index, edge_weight)
    if add_self_loops:
        edge_index, edge_weight = _add_self_loops(edge_index, edge_weight, num_nodes, fill_value)

    src, dst = edge_index

    # Degree on destination nodes (incoming aggregation convention).
    deg = torch.zeros((num_nodes,), device=edge_weight.device, dtype=edge_weight.dtype)
    deg.index_add_(0, dst, edge_weight)
    deg_inv_sqrt = deg.clamp(min=eps).pow(-0.5)

    norm = edge_weight * deg_inv_sqrt[src] * deg_inv_sqrt[dst]
    return edge_index, norm


def _scatter_add(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    """Minimal scatter_add along dim=0 using index_add_."""
    out_shape = (int(dim_size),) + tuple(src.shape[1:])
    out = src.new_zeros(out_shape)
    out.index_add_(0, index, src)
    return out


def _scatter_max_1d(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    """Scatter amax for 1D src using scatter_reduce_."""
    out = src.new_full((int(dim_size),), -float("inf"))
    out.scatter_reduce_(0, index, src, reduce="amax", include_self=True)
    return out


def _segment_softmax(src: torch.Tensor, index: torch.Tensor, dim_size: int, eps: float = 1e-12) -> torch.Tensor:
    """Softmax over segments defined by destination ids."""
    m = _scatter_max_1d(src, index, dim_size)
    exp = torch.exp(src - m[index])
    denom = _scatter_add(exp, index, dim_size)
    return exp / (denom[index] + eps)


def _smooth_dimwise_median(
    X_edge: torch.Tensor,
    dst: torch.Tensor,
    num_nodes: int,
    iters: int = 2,
    tau: float = 0.2,
    eps: float = 1e-12,
) -> torch.Tensor:
    E, d = X_edge.shape
    ones = X_edge.new_ones((E,))
    deg = _scatter_add(ones, dst, num_nodes).clamp(min=1.0)  # (N,)
    m = _scatter_add(X_edge, dst, num_nodes) / deg.unsqueeze(1)  # (N,d)

    tau = max(float(tau), 1e-6)
    for _ in range(int(iters)):
        diff = (m[dst] - X_edge) / tau  # (E,d)
        tnh = torch.tanh(diff)
        g = _scatter_add(tnh, dst, num_nodes)  # (N,d)
        h = _scatter_add(1.0 - tnh * tnh, dst, num_nodes) / tau  # (N,d)
        m = m - g / (h + eps)

    return m


def _degree_mid_softmedian_aggregate_fast(
    X_edge: torch.Tensor,
    dst: torch.Tensor,
    a: torch.Tensor,
    num_nodes: int,
    T: float,
    median_iters: int = 2,
    median_tau: float = 0.2,
    eps: float = 1e-12,
) -> torch.Tensor:
    assert X_edge.dim() == 2 and dst.dim() == 1 and a.dim() == 1
    assert dst.numel() == X_edge.size(0) and a.numel() == X_edge.size(0)

    E, d = X_edge.shape
    N = int(num_nodes)
    m = _smooth_dimwise_median(X_edge, dst, N, iters=median_iters, tau=median_tau, eps=eps)  # (N,d)
    scale = max(float(T), 1e-6) * math.sqrt(d)
    c = torch.norm(X_edge - m[dst], p=2, dim=1)  # (E,)
    s = _segment_softmax(-c / scale, dst, N, eps=eps)  # (E,)
    a_pos = a.clamp(min=0)
    w_raw = s * a_pos
    sum_a = _scatter_add(a_pos, dst, N)      # (N,)
    sum_w = _scatter_add(w_raw, dst, N)      # (N,)
    C = sum_a / (sum_w + eps)                # (N,)
    w = w_raw * C[dst]                       # (E,)
    out = _scatter_add(w.unsqueeze(1) * X_edge, dst, N)  # (N,d)
    return out


class MedianConv(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        T: float = 1.0,
        bias: bool = True,
        median_iters: int = 2,
        median_tau: float = 0.2,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.T = float(T)

        self.median_iters = int(median_iters)
        self.median_tau = float(median_tau)

        self.lin = nn.Linear(in_channels, out_channels, bias=False)
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter("bias", None)
        self._cache: Dict[str, Any] = {}

    def reset_parameters(self):
        self.lin.reset_parameters()
        if self.bias is not None:
            nn.init.zeros_(self.bias)
        self._cache.clear()

    def _cache_key(self, edge_index: torch.Tensor, edge_weight: Optional[torch.Tensor], num_nodes: int) -> Tuple[int, int, int, int, int]:
        ew_ptr = 0 if edge_weight is None else int(edge_weight.data_ptr())
        # Include device index via `edge_index.device` string hash is stable enough here.
        dev_hash = hash(str(edge_index.device)) & 0xFFFFFFFF
        return (int(edge_index.data_ptr()), ew_ptr, int(num_nodes), int(edge_index.size(1)), int(dev_hash))

    def _get_cached_norm(
        self,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor],
        num_nodes: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (src, dst, a) for GCN-normed (A+I), using cache."""
        key = self._cache_key(edge_index, edge_weight, num_nodes)
        if self._cache.get("key", None) != key:
            edge_index_norm, a = _gcn_norm(edge_index, edge_weight, num_nodes=num_nodes, add_self_loops=True)
            src, dst = edge_index_norm
            self._cache = {"key": key, "src": src, "dst": dst, "a": a}
        return self._cache["src"], self._cache["dst"], self._cache["a"]

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward signature matches GCNConv: forward(x, edge_index, edge_weight=None)."""
        N = int(x.size(0))
        x = self.lin(x)

        cacheable = (edge_weight is None) or (not edge_weight.requires_grad)
        if cacheable:
            src, dst, a = self._get_cached_norm(edge_index, edge_weight, num_nodes=N)
        else:
            # No caching: edge weights may carry gradients.
            edge_index_norm, a = _gcn_norm(edge_index, edge_weight, num_nodes=N, add_self_loops=True)
            src, dst = edge_index_norm

        X_edge = x[src]
        out = _degree_mid_softmedian_aggregate_fast(
            X_edge,
            dst,
            a,
            num_nodes=N,
            T=self.T,
            median_iters=self.median_iters,
            median_tau=self.median_tau,
        )

        if self.bias is not None:
            out = out + self.bias
        return out


class k1a2(nn.Module):

    def __init__(
        self,
        nfeat,
        nhid,
        nclass,
        dropout=0.5,
        lr=0.01,
        weight_decay=5e-4,
        layer=2,
        device=None,
        layer_norm_first=False,
        use_ln=False,
    ):

        super(k1a2, self).__init__()

        assert device is not None, "Please specify 'device'!"
        self.device = device
        self.nfeat = nfeat
        self.hidden_sizes = [nhid]
        self.nclass = nclass
        self.T = 1.0

        self.convs = nn.ModuleList()
        self.convs.append(MedianConv(nfeat, nhid, T=self.T))

        self.lns = nn.ModuleList()
        self.lns.append(torch.nn.LayerNorm(nfeat))
        for _ in range(layer - 2):
            self.convs.append(MedianConv(nhid, nhid, T=self.T))
            self.lns.append(nn.LayerNorm(nhid))
        self.lns.append(nn.LayerNorm(nhid))

        self.gc2 = MedianConv(nhid, nclass, T=self.T)

        self.dropout = dropout
        self.lr = lr
        self.output = None
        self.edge_index = None
        self.edge_weight = None
        self.features = None
        self.weight_decay = weight_decay

        self.layer_norm_first = layer_norm_first
        self.use_ln = use_ln

    def forward(self, x, edge_index, edge_weight=None):
        for conv in list(self.convs) + [self.gc2]:
            conv.T = float(self.T)

        if self.layer_norm_first:
            x = self.lns[0](x)

        i = 0
        for conv in self.convs:
            x = F.relu(conv(x, edge_index, edge_weight))
            if self.use_ln:
                x = self.lns[i + 1](x)
            i += 1
            x = F.dropout(x, self.dropout, training=self.training)

        features = x
        x = self.gc2(x, edge_index, edge_weight)
        return F.log_softmax(x, dim=1), features

    def get_h(self, x, edge_index):
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))
        return x

    def fit(self, features, edge_index, edge_weight, labels, idx_train, idx_val=None, train_iters=200, verbose=False):
        """Train the model. Mirrors the interface in `GCN.py`."""

        self.edge_index, self.edge_weight = edge_index, edge_weight
        self.features = features.to(self.device)
        self.labels = labels.to(self.device)

        if idx_val is None:
            self._train_without_val(self.labels, idx_train, train_iters, verbose)
        else:
            self._train_with_val(self.labels, idx_train, idx_val, train_iters, verbose)

    def _train_without_val(self, labels, idx_train, train_iters, verbose):
        self.train()
        optimizer = optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        for i in range(train_iters):
            optimizer.zero_grad()
            output, _ = self.forward(self.features, self.edge_index, self.edge_weight)
            loss_train = F.nll_loss(output[idx_train], labels[idx_train])
            loss_train.backward()
            optimizer.step()
            if verbose and i % 10 == 0:
                print('Epoch {}, training loss: {}'.format(i, loss_train.item()))

        self.eval()
        output, _ = self.forward(self.features, self.edge_index, self.edge_weight)
        self.output = output

    def _train_with_val(self, labels, idx_train, idx_val, train_iters, verbose):
        if verbose:
            print('=== training gcn model ===')
        optimizer = optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        best_acc_val = 0
        weights = deepcopy(self.state_dict())

        for i in range(train_iters):
            self.train()
            optimizer.zero_grad()
            output, _ = self.forward(self.features, self.edge_index, self.edge_weight)
            loss_train = F.nll_loss(output[idx_train], labels[idx_train])
            loss_train.backward()
            optimizer.step()

            self.eval()
            output, _ = self.forward(self.features, self.edge_index, self.edge_weight)
            acc_val = utils.accuracy(output[idx_val], labels[idx_val])

            if verbose and i % 10 == 0:
                print('Epoch {}, training loss: {}'.format(i, loss_train.item()))
                print("acc_val: {:.4f}".format(acc_val))

            if acc_val > best_acc_val:
                best_acc_val = acc_val
                self.output = output
                weights = deepcopy(self.state_dict())

        if verbose:
            print('=== picking the best model according to the performance on validation ===')
        self.load_state_dict(weights)

    def test(self, features, edge_index, edge_weight, labels, idx_test):
        self.eval()
        with torch.no_grad():
            output, _ = self.forward(features, edge_index, edge_weight)
            acc_test = utils.accuracy(output[idx_test], labels[idx_test])
        return float(acc_test)

    def test_with_correct_nodes(self, features, edge_index, edge_weight, labels, idx_test):
        self.eval()
        output, _ = self.forward(features, edge_index, edge_weight)
        correct_nids = (output.argmax(dim=1)[idx_test] == labels[idx_test]).nonzero().flatten()
        acc_test = utils.accuracy(output[idx_test], labels[idx_test])
        return acc_test, correct_nids
