'''
Similarity Edge Kernel & Mean Aggregation
'''
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

import utils
from copy import deepcopy
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops


class SimConv(MessagePassing):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        prune_threshold: float = 0.3,  
        eps: float = 1e-12,
        bias: bool = True,
        soft_prune: bool = True,
        soft_prune_temperature: float = 0.01,
    ):
        super().__init__()
        self.prune_threshold = prune_threshold
        self.eps = eps

        self.lin = nn.Linear(in_channels, out_channels, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        self.soft_prune = soft_prune
        self.soft_prune_temperature = soft_prune_temperature

    @staticmethod
    def _cosine_gate(x_src: torch.Tensor, x_dst: torch.Tensor) -> torch.Tensor:
        # cosine in [-1, 1] -> relu -> [0, 1]
        g = F.cosine_similarity(x_dst, x_src, dim=-1)  # edge is src->dst
        return torch.relu(g)

    @staticmethod
    def _index_add_1d(values: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
        out = values.new_zeros(dim_size)
        out.index_add_(0, index, values)
        return out

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor = None):
        N = x.size(0)
        if edge_weight is None:
            edge_index, _ = add_self_loops(edge_index, num_nodes=N)
            edge_weight_loop = None
        else:
            edge_index, edge_weight_loop = add_self_loops(edge_index, edge_weight, fill_value=1.0, num_nodes=N)

        src, dst = edge_index[0], edge_index[1]
        gate = self._cosine_gate(x[src], x[dst])  # (E',)

        if self.prune_threshold > 0.0:
            if self.soft_prune:
                T = max(self.soft_prune_temperature, 1e-6)
                mask = torch.sigmoid((gate - self.prune_threshold) / T)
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

        out = self.propagate(edge_index=edge_index, x=x, alpha=alpha, size=(N, N))

        if self.bias is not None:
            out = out + self.bias
        return out

    def message(self, x_j: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        return x_j * alpha.view(-1, 1)


class k3a1(nn.Module):
    """
    Drop-in surrogate model following the structure of GCN.py, but with GuardConv.
    """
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

        self.convs = nn.ModuleList()
        self.convs.append(SimConv(nfeat, nhid, prune_threshold=prune_threshold,soft_prune=soft_prune,soft_prune_temperature=soft_prune_temperature))

        self.lns = nn.ModuleList()
        self.lns.append(nn.LayerNorm(nfeat))
        for _ in range(layer - 2):
            self.convs.append(SimConv(nhid, nhid, prune_threshold=prune_threshold,soft_prune=soft_prune,soft_prune_temperature=soft_prune_temperature))
            self.lns.append(nn.LayerNorm(nhid))
        self.lns.append(nn.LayerNorm(nhid))

        self.gc2 = SimConv(nhid, nclass, prune_threshold=prune_threshold,soft_prune=soft_prune,soft_prune_temperature=soft_prune_temperature)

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
            output,_ = self.forward(self.features, self.edge_index, self.edge_weight)
            loss_train = F.nll_loss(output[idx_train], labels[idx_train])
            loss_train.backward()
            optimizer.step()
            if verbose and i % 10 == 0:
                print(f"Epoch {i}, training loss: {loss_train.item():.6f}")

        self.eval()
        output,_ = self.forward(self.features, self.edge_index, self.edge_weight)
        self.output = output

    def _train_with_val(self, labels, idx_train, idx_val, train_iters, verbose):
        optimizer = optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        best_acc_val = 0.0
        weights = deepcopy(self.state_dict())

        for i in range(train_iters):
            self.train()
            optimizer.zero_grad()
            output,_ = self.forward(self.features, self.edge_index, self.edge_weight)
            loss_train = F.nll_loss(output[idx_train], labels[idx_train])
            loss_train.backward()
            optimizer.step()

            self.eval()
            output,_ = self.forward(self.features, self.edge_index, self.edge_weight)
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
            output,_ = self.forward(features, edge_index, edge_weight)
            acc_test = utils.accuracy(output[idx_test], labels[idx_test])
        return float(acc_test)

    def test_with_correct_nodes(self, features, edge_index, edge_weight, labels, idx_test):
        self.eval()
        output, _ = self.forward(features, edge_index, edge_weight)
        correct_nids = (output.argmax(dim=1)[idx_test] == labels[idx_test]).nonzero().flatten()
        acc_test = utils.accuracy(output[idx_test], labels[idx_test])
        return acc_test, correct_nids
