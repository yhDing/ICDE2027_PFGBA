'''
Attention Edge Kernel & Median Aggregation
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
    """Minimal scatter_add along dim=0 using index_add_."""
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
    """Approximate per-destination, dimension-wise median via Newton iterations."""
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
    """
    Robust median-style aggregation weighted by edge kernel a.
    a can be any nonnegative edge kernel (e.g., attention, similarity, degree norm).
    """
    assert X_edge.dim() == 2 and dst.dim() == 1 and a.dim() == 1
    assert dst.numel() == X_edge.size(0) and a.numel() == X_edge.size(0)

    E, d = X_edge.shape
    N = int(num_nodes)

    m = _smooth_dimwise_median(X_edge, dst, N, iters=median_iters, tau=median_tau, eps=eps)  # (N,d)
    scale = max(float(T), 1e-6) * (float(d) ** 0.5)
    c = torch.norm(X_edge - m[dst], p=2, dim=1)  # (E,)
    s = softmax(-c / scale, dst, num_nodes=N)  # (E,)

    a_pos = a.clamp(min=0)
    w_raw = s * a_pos
    sum_a = _scatter_add(a_pos, dst, N)      # (N,)
    sum_w = _scatter_add(w_raw, dst, N)      # (N,)
    C = sum_a / (sum_w + eps)                # (N,)
    w = w_raw * C[dst]                       # (E,)

    out = _scatter_add(w.unsqueeze(1) * X_edge, dst, N)  # (N,d)
    return out


class AttnMedianConv(nn.Module):
    """GAT-style attention kernel with robust median aggregation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        heads: int = 1,
        concat: bool = True,
        dropout: float = 0.0,
        negative_slope: float = 0.2,
        add_self_loop: bool = True,
        bias: bool = True,
        T: float = 1.0,
        median_iters: int = 2,
        median_tau: float = 0.2,
        eps: float = 1e-12,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.heads = int(heads)
        self.concat = bool(concat)
        self.dropout = float(dropout)
        self.negative_slope = float(negative_slope)
        self.add_self_loop = bool(add_self_loop)
        self.T = float(T)
        self.median_iters = int(median_iters)
        self.median_tau = float(median_tau)
        self.eps = float(eps)

        self.lin = nn.Linear(in_channels, self.heads * self.out_channels, bias=False)
        self.att_src = nn.Parameter(torch.empty(1, self.heads, self.out_channels))
        self.att_dst = nn.Parameter(torch.empty(1, self.heads, self.out_channels))

        if bias:
            if self.concat:
                self.bias = nn.Parameter(torch.zeros(self.heads * self.out_channels))
            else:
                self.bias = nn.Parameter(torch.zeros(self.out_channels))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self):
        self.lin.reset_parameters()
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # edge_weight is intentionally ignored (same behavior as GAT-based k2a1 in practice).
        del edge_weight

        N = int(x.size(0))
        if self.add_self_loop:
            edge_index, _ = remove_self_loops(edge_index)
            edge_index, _ = add_self_loops(edge_index, num_nodes=N)

        x_proj = self.lin(x).view(N, self.heads, self.out_channels)  # (N,H,C)
        src, dst = edge_index[0], edge_index[1]

        x_src = x_proj[src]  # (E,H,C)
        x_dst = x_proj[dst]  # (E,H,C)

        alpha_logits = (x_src * self.att_src).sum(dim=-1) + (x_dst * self.att_dst).sum(dim=-1)  # (E,H)
        alpha_logits = F.leaky_relu(alpha_logits, negative_slope=self.negative_slope)
        alpha = softmax(alpha_logits, dst, num_nodes=N)  # (E,H)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)

        # Robust aggregation per head.
        out_heads = []
        for h in range(self.heads):
            out_h = _softmedian_aggregate_fast(
                X_edge=x_src[:, h, :],
                dst=dst,
                a=alpha[:, h],
                num_nodes=N,
                T=self.T,
                median_iters=self.median_iters,
                median_tau=self.median_tau,
                eps=self.eps,
            )
            out_heads.append(out_h)
        out = torch.stack(out_heads, dim=1)  # (N,H,C)

        if self.concat:
            out = out.reshape(N, self.heads * self.out_channels)
        else:
            out = out.mean(dim=1)

        if self.bias is not None:
            out = out + self.bias
        return out


class k2a2(nn.Module):

    def __init__(
        self,
        nfeat,
        nhid,
        nclass,
        heads=8,
        dropout=0.5,
        lr=0.01,
        weight_decay=5e-4,
        with_relu=True,
        with_bias=True,
        self_loop=True,
        device=None,
    ):
        super(k2a2, self).__init__()

        assert device is not None, "Please specify 'device'!"
        self.device = device
        self.nfeat = nfeat
        self.hidden_sizes = [nhid]
        self.nclass = nclass
        self.heads = heads
        self.T = 1.0

        self.gc1 = AttnMedianConv(
            nfeat,
            nhid,
            heads=heads,
            concat=True,
            dropout=dropout,
            add_self_loop=self_loop,
            bias=with_bias,
            T=self.T,
        )
        self.gc2 = AttnMedianConv(
            heads * nhid,
            nclass,
            heads=1,
            concat=False,
            dropout=dropout,
            add_self_loop=self_loop,
            bias=with_bias,
            T=self.T,
        )

        self.dropout = dropout
        self.lr = lr
        if not with_relu:
            self.weight_decay = 0
        else:
            self.weight_decay = weight_decay
        self.with_relu = with_relu
        self.with_bias = with_bias
        self.output = None
        self.best_model = None
        self.best_output = None
        self.edge_index = None
        self.edge_weight = None
        self.features = None
        self.labels = None

    def forward(self, x, edge_index, edge_weight=None):
        self.gc1.T = float(self.T)
        self.gc2.T = float(self.T)

        x = F.dropout(x, p=self.dropout, training=self.training)
        h = self.gc1(x, edge_index, edge_weight)
        x = F.elu(h) if self.with_relu else h
        x = F.dropout(x, self.dropout, training=self.training)
        features = x
        x = self.gc2(x, edge_index, edge_weight)
        return F.log_softmax(x, dim=1), features

    def initialize(self):
        self.gc1.reset_parameters()
        self.gc2.reset_parameters()

    def fit(self, features, edge_index, edge_weight, labels, idx_train, idx_val=None, train_iters=200, initialize=True, verbose=False):
        if initialize:
            self.initialize()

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
