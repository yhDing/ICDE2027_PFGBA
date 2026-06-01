'''
Similarity Edge Kernel & Median Aggregation
'''

from copy import deepcopy
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import utils
from torch_geometric.utils import add_self_loops, remove_self_loops, softmax


def _scatter_add(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    out_shape = (int(dim_size),) + tuple(src.shape[1:])
    out = src.new_zeros(out_shape)
    out.index_add_(0, index, src)
    return out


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
    deg = _scatter_add(ones, dst, num_nodes).clamp(min=1.0)
    m = _scatter_add(X_edge, dst, num_nodes) / deg.unsqueeze(1)

    tau = max(float(tau), 1e-6)
    for _ in range(int(iters)):
        diff = (m[dst] - X_edge) / tau
        tnh = torch.tanh(diff)
        g = _scatter_add(tnh, dst, num_nodes)
        h = _scatter_add(1.0 - tnh * tnh, dst, num_nodes) / tau
        m = m - g / (h + eps)
    return m


def _softmedian_aggregate_fast(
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
    m = _smooth_dimwise_median(X_edge, dst, N, iters=median_iters, tau=median_tau, eps=eps)
    scale = max(float(T), 1e-6) * (float(d) ** 0.5)
    c = torch.norm(X_edge - m[dst], p=2, dim=1)
    s = softmax(-c / scale, dst, num_nodes=N)

    a_pos = a.clamp(min=0)
    w_raw = s * a_pos
    sum_a = _scatter_add(a_pos, dst, N)
    sum_w = _scatter_add(w_raw, dst, N)
    C = sum_a / (sum_w + eps)
    w = w_raw * C[dst]
    out = _scatter_add(w.unsqueeze(1) * X_edge, dst, N)
    return out


class SimMedianConv(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        prune_threshold: float = 0.3,
        eps: float = 1e-12,
        bias: bool = True,
        soft_prune: bool = True,
        soft_prune_temperature: float = 0.01,
        T: float = 1.0,
        median_iters: int = 2,
        median_tau: float = 0.2,
    ):
        super().__init__()
        self.prune_threshold = prune_threshold
        self.eps = eps
        self.soft_prune = soft_prune
        self.soft_prune_temperature = soft_prune_temperature
        self.T = float(T)
        self.median_iters = int(median_iters)
        self.median_tau = float(median_tau)

        self.lin = nn.Linear(in_channels, out_channels, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None

    def reset_parameters(self):
        self.lin.reset_parameters()
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    @staticmethod
    def _cosine_gate(x_src: torch.Tensor, x_dst: torch.Tensor) -> torch.Tensor:
        g = F.cosine_similarity(x_dst, x_src, dim=-1)
        return torch.relu(g)

    @staticmethod
    def _index_add_1d(values: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
        out = values.new_zeros(dim_size)
        out.index_add_(0, index, values)
        return out

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: Optional[torch.Tensor] = None):
        N = x.size(0)

        edge_index, edge_weight_clean = remove_self_loops(edge_index, edge_weight)
        if edge_weight_clean is None:
            edge_index, _ = add_self_loops(edge_index, num_nodes=N)
            edge_weight_loop = None
        else:
            edge_index, edge_weight_loop = add_self_loops(edge_index, edge_weight_clean, fill_value=1.0, num_nodes=N)

        src, dst = edge_index[0], edge_index[1]
        gate = self._cosine_gate(x[src], x[dst])

        if self.prune_threshold > 0.0:
            if self.soft_prune:
                T_prune = max(self.soft_prune_temperature, 1e-6)
                mask = torch.sigmoid((gate - self.prune_threshold) / T_prune)
                gate = gate * mask
            else:
                gate = gate * (gate >= self.prune_threshold).to(gate.dtype)

        if edge_weight_loop is not None:
            e = gate * edge_weight_loop
        else:
            e = gate

        deg_dst = self._index_add_1d(e, dst, N) + self.eps
        deg_src = self._index_add_1d(e, src, N) + self.eps
        alpha = e / (deg_src[src].sqrt() * deg_dst[dst].sqrt())

        x = self.lin(x)
        X_edge = x[src]
        out = _softmedian_aggregate_fast(
            X_edge=X_edge,
            dst=dst,
            a=alpha,
            num_nodes=N,
            T=self.T,
            median_iters=self.median_iters,
            median_tau=self.median_tau,
            eps=self.eps,
        )

        if self.bias is not None:
            out = out + self.bias
        return out


class k3a2(nn.Module):
    """Similarity edge kernel + robust median aggregation surrogate."""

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
        prune_threshold=0.3,
        soft_prune=True,
        soft_prune_temperature=0.01,
    ):
        super().__init__()
        assert device is not None, "Please specify 'device'!"
        assert layer >= 2, "layer should be >= 2"

        self.device = device
        self.nfeat = nfeat
        self.hidden_sizes = [nhid]
        self.nclass = nclass
        self.T = 1.0

        self.convs = nn.ModuleList()
        self.convs.append(
            SimMedianConv(
                nfeat,
                nhid,
                prune_threshold=prune_threshold,
                soft_prune=soft_prune,
                soft_prune_temperature=soft_prune_temperature,
                T=self.T,
            )
        )

        self.lns = nn.ModuleList()
        self.lns.append(nn.LayerNorm(nfeat))
        for _ in range(layer - 2):
            self.convs.append(
                SimMedianConv(
                    nhid,
                    nhid,
                    prune_threshold=prune_threshold,
                    soft_prune=soft_prune,
                    soft_prune_temperature=soft_prune_temperature,
                    T=self.T,
                )
            )
            self.lns.append(nn.LayerNorm(nhid))
        self.lns.append(nn.LayerNorm(nhid))

        self.gc2 = SimMedianConv(
            nhid,
            nclass,
            prune_threshold=prune_threshold,
            soft_prune=soft_prune,
            soft_prune_temperature=soft_prune_temperature,
            T=self.T,
        )

        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.output = None
        self.edge_index = None
        self.edge_weight = None
        self.features = None
        self.labels = None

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
            x = F.relu(conv(x, edge_index, None))
        return x

    def fit(self, features, edge_index, edge_weight, labels, idx_train, idx_val=None, train_iters=200, verbose=False):
        self.edge_index = edge_index.to(self.device)
        self.edge_weight = None if edge_weight is None else edge_weight.to(self.device)
        self.features = features.to(self.device)
        if torch.is_tensor(labels):
            self.labels = labels.to(self.device)
        else:
            self.labels = torch.tensor(labels, dtype=torch.long, device=self.device)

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
                print(f"Epoch {i}, training loss: {loss_train.item():.6f}")

        self.eval()
        output, _ = self.forward(self.features, self.edge_index, self.edge_weight)
        self.output = output

    def _train_with_val(self, labels, idx_train, idx_val, train_iters, verbose):
        if verbose:
            print("=== training guardlike model ===")
        optimizer = optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        best_acc_val = 0.0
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
            loss_val = F.nll_loss(output[idx_val], labels[idx_val])
            acc_val = utils.accuracy(output[idx_val], labels[idx_val])

            if verbose and i % 10 == 0:
                print(f"Epoch {i}, training loss: {loss_train.item():.6f}, val loss: {loss_val.item():.6f}")
                print(f"acc_val: {acc_val:.4f}")

            if acc_val > best_acc_val:
                best_acc_val = acc_val
                self.output = output
                weights = deepcopy(self.state_dict())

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


# Aliases for compatibility with different import styles.
SimMedian = k3a2
Sim = k3a2
