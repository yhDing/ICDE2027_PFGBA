"""Torch module for RobustGCN."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import scipy.sparse as sp
import torch.optim as optim
import utils
from copy import deepcopy

from typing import Optional, Union, Tuple

try:
    # torch_sparse is required by RobustGCN's sparse operations
    from torch_sparse import SparseTensor, fill_diag, sum as sparsesum, mul
except Exception as e:  # pragma: no cover
    SparseTensor = None  # type: ignore
    fill_diag = None  # type: ignore
    sparsesum = None  # type: ignore
    mul = None  # type: ignore


def _to_sparse_tensor(
    adj: Union[torch.Tensor, 'SparseTensor'],
    num_nodes: int,
    edge_weight: Optional[torch.Tensor] = None,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
) -> 'SparseTensor':
    """Convert various adjacency representations to torch_sparse.SparseTensor.

    Supported inputs:
      - torch_sparse.SparseTensor (returned as-is)
      - edge_index Tensor with shape [2, E] (optionally with edge_weight)
      - torch.sparse_coo Tensor with shape [N, N]
      - dense adjacency Tensor with shape [N, N] (not recommended for large graphs)
    """
    if SparseTensor is None:
        raise ImportError(
            "torch_sparse is required but not available. Please install torch-sparse that matches your PyTorch/CUDA."
        )

    if isinstance(adj, SparseTensor):
        return adj.to(device) if device is not None else adj

    if not torch.is_tensor(adj):
        raise TypeError(f"Unsupported adj type: {type(adj)}")

    # Case 1: edge_index format [2, E]
    if adj.dim() == 2 and adj.size(0) == 2:
        row, col = adj[0].long(), adj[1].long()
        if edge_weight is None:
            ew = torch.ones(row.numel(), device=adj.device, dtype=dtype or torch.float32)
        else:
            ew = edge_weight.to(device=adj.device)
            if dtype is not None:
                ew = ew.to(dtype)
        out = SparseTensor(row=row, col=col, value=ew, sparse_sizes=(num_nodes, num_nodes))
        return out.to(device) if device is not None else out

    # Case 2: torch sparse COO adjacency [N, N]
    if adj.is_sparse:
        adj = adj.coalesce()
        idx = adj.indices()
        row, col = idx[0].long(), idx[1].long()
        val = adj.values()
        if edge_weight is not None:
            val = edge_weight.to(device=adj.device)
        if dtype is not None:
            val = val.to(dtype)
        out = SparseTensor(row=row, col=col, value=val, sparse_sizes=adj.size())
        return out.to(device) if device is not None else out

    # Case 3: dense adjacency [N, N] (fallback; can be expensive)
    if adj.dim() == 2 and adj.size(0) == num_nodes and adj.size(1) == num_nodes:
        row, col = adj.nonzero(as_tuple=True)
        val = adj[row, col]
        if edge_weight is not None:
            # If user provides edge_weight in dense case, we ignore it because mapping is ambiguous.
            pass
        if dtype is not None:
            val = val.to(dtype)
        out = SparseTensor(row=row.long(), col=col.long(), value=val, sparse_sizes=(num_nodes, num_nodes))
        return out.to(device) if device is not None else out

    raise ValueError(
        f"Unsupported adjacency shape {tuple(adj.shape)}. Expected [2,E], sparse [N,N], or dense [N,N]."
    )


def GCNAdjNorm(adj, order=-0.5):
    adj = sp.eye(adj.shape[0]) + adj
    # for i in range(len(adj.data)):
    #     if adj.data[i] > 0 and adj.data[i] != 1:
    #         adj.data[i] = 1
    adj.data[np.where((adj.data > 0) * (adj.data == 1))[0]] = 1
    adj = sp.coo_matrix(adj)
    rowsum = np.array(adj.sum(1))
    d_inv_sqrt = np.power(rowsum, order).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    adj = d_mat_inv_sqrt @ adj @ d_mat_inv_sqrt

    return adj

def gcn_norm(adj_t: 'SparseTensor', order: float = -0.5, add_self_loops: bool = True) -> 'SparseTensor':
    """GCN-style normalization for torch_sparse.SparseTensor.

    Note: This function expects a torch_sparse.SparseTensor. If you currently have a PyG edge_index Tensor
    (shape [2, E]), convert it first via _to_sparse_tensor(...).
    """
    if SparseTensor is None:
        raise ImportError(
            "torch_sparse is required but not available. Please install torch-sparse that matches your PyTorch/CUDA."
        )
    if not isinstance(adj_t, SparseTensor):
        raise TypeError(
            f"gcn_norm expects torch_sparse.SparseTensor, but got {type(adj_t)}. "
            "Pass edge_index into _to_sparse_tensor(...) before calling gcn_norm."
        )

    # Ensure explicit values (unweighted graphs default to 1.0).
    # If your SparseTensor has no value field, fill it with ones.
    try:
        if not adj_t.has_value():
            adj_t = adj_t.fill_value(1.0, dtype=None)
    except Exception:
        # Older torch_sparse versions may not expose has_value/fill_value; assume values exist.
        pass

    if add_self_loops:
        adj_t = fill_diag(adj_t, 1.0)

    deg = sparsesum(adj_t, dim=1)  # [N]
    deg_inv = deg.pow(order)
    deg_inv.masked_fill_(deg_inv == float("inf"), 0.0)

    adj_t = mul(adj_t, deg_inv.view(-1, 1))
    adj_t = mul(adj_t, deg_inv.view(1, -1))
    return adj_t

from torch.distributions.multivariate_normal import MultivariateNormal
class RobustGCN(nn.Module):
    r"""
    Description
    -----------
    Robust Graph Convolutional Networks (`RobustGCN <http://pengcui.thumedialab.com/papers/RGCN.pdf>`__)
    Parameters
    ----------
    in_features : int
        Dimension of input features.
    out_features : int
        Dimension of output features.
    hidden_features : int or list of int
        Dimension of hidden features. List if multi-layer.
    dropout : bool, optional
        Whether to dropout during training. Default: ``True``.
    """
    def __init__(self, nfeat, nhid, nclass, num_layers=2, dropout=0.5, lr=0.01, weight_decay=5e-4, device=None):
        # def __init__(self, in_features, out_features, hidden_features, dropout=True):
        super(RobustGCN, self).__init__()
        self.device= device
        self.in_features = nfeat
        self.out_features = nclass

        self.act0 = F.elu
        self.act1 = F.relu

        self.layers = nn.ModuleList()
        self.layers.append(RobustGCNConv(nfeat, nhid, act0=self.act0, act1=self.act1,
                                         initial=True, dropout=dropout))
        for i in range(num_layers - 2):
            self.layers.append(RobustGCNConv(nhid, nhid,
                                             act0=self.act0, act1=self.act1, dropout=dropout))
        self.layers.append(RobustGCNConv(nhid, nclass, act0=self.act0, act1=self.act1))
        self.dropout = dropout
        self.use_ln = True
        self.gaussian = None
        
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay

    
    def reset_parameters(self):
        for layer in self.layers:
            layer.reset_parameters()

    def forward(self, x: torch.Tensor, adj, edge_weights: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        This follows the same convention as your `GCN.forward`: it returns
        (log_probabilities, features), where `features` are the node embeddings
        right before the final classification layer. In RobustGCN, we use the
        *mean* embedding of that penultimate layer as `features`.

        Parameters
        ----------
        x : torch.Tensor
            Node feature matrix, shape [N, F].
        adj :
            Adjacency in one of the following forms:
              - torch_sparse.SparseTensor
              - edge_index Tensor with shape [2, E]
              - torch.sparse_coo adjacency Tensor with shape [N, N]
        edge_weights : Optional[torch.Tensor]
            Edge weights aligned with edge_index when adj is [2, E]. If None, treated as all-ones.

        Returns
        -------
        (torch.Tensor, torch.Tensor)
            - log_probabilities: shape [N, C]
            - features (penultimate mean embedding): shape [N, H]
        """
        # Normalize expects SparseTensor; convert if user passes edge_index / torch sparse.
        adj_t = _to_sparse_tensor(
            adj, num_nodes=x.size(0), edge_weight=edge_weights, device=x.device, dtype=x.dtype
        )

        adj0 = gcn_norm(adj_t, order=-0.5, add_self_loops=True)
        adj1 = gcn_norm(adj_t, order=-1.0, add_self_loops=True)

        mean = x
        var = x  # will be re-initialized in the first layer

        features: Optional[torch.Tensor] = None
        n_layers = len(self.layers)

        for li, layer in enumerate(self.layers):
            mean, var = layer(mean, var=var, adj0=adj0, adj1=adj1)
            # Capture embeddings right before the final classification layer (GCN-style).
            if li == n_layers - 2:
                features = mean

        # Fallback for degenerate 1-layer settings (no separate penultimate layer).
        if features is None:
            features = mean

        # Numerical safety: ensure variance is non-negative before sqrt.
        var = var.clamp_min(1e-8)
        sample = torch.randn_like(var)
        logits = mean + sample * torch.sqrt(var)
        return logits.log_softmax(dim=-1), features

    def initialize(self):
        for layer in self.layers:
            layer.reset_parameters()

    def fit(
        self,
        features: torch.Tensor,
        edge_index,
        edge_weights: Optional[torch.Tensor],
        labels: torch.Tensor,
        idx_train: torch.Tensor,
        idx_val: Optional[torch.Tensor] = None,
        train_iters: int = 200,
        initialize: bool = True,
        verbose: bool = False,
    ):
        """Train RobustGCN.

        Notes
        -----
        - This implementation expects adjacency to be convertible to torch_sparse.SparseTensor.
        - idx_train/idx_val will be moved onto self.device to avoid CPU/GPU indexing errors.
        """
        self.sim = None

        if initialize:
            self.initialize()

        features = features.to(self.device)
        labels = labels.to(self.device)
        idx_train = idx_train.to(self.device)
        if idx_val is not None:
            idx_val = idx_val.to(self.device)

        # Build SparseTensor adjacency on device.
        adj = _to_sparse_tensor(
            edge_index, num_nodes=features.size(0), edge_weight=edge_weights, device=self.device, dtype=features.dtype
        )

        self.adj_norm = adj
        self.features = features
        self.labels = labels

        if idx_val is None:
            self._train_without_val(labels, idx_train, train_iters, verbose)
        else:
            self._train_with_val(labels, idx_train, idx_val, train_iters, verbose)

    def _train_without_val(self, labels: torch.Tensor, idx_train: torch.Tensor, train_iters: int, verbose: bool):
        if verbose:
            print('=== training RobustGCN model (no validation) ===')
        optimizer = optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        for i in range(train_iters):
            self.train()
            optimizer.zero_grad()
            output, _ = self.forward(self.features, self.adj_norm)
            loss_train = F.nll_loss(output[idx_train], labels[idx_train])
            loss_train.backward()
            optimizer.step()

        # Cache last output for downstream use
        self.eval()
        with torch.no_grad():
            self.output, _ = self.forward(self.features, self.adj_norm)

    def _train_with_val(self, labels: torch.Tensor, idx_train: torch.Tensor, idx_val: torch.Tensor, train_iters: int, verbose: bool):
        if verbose:
            print('=== training RobustGCN model (with validation) ===')
        optimizer = optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        best_loss_val = float("inf")
        best_acc_val = -1.0
        weights = deepcopy(self.state_dict())

        for i in range(train_iters):
            self.train()
            optimizer.zero_grad()
            output, _ = self.forward(self.features, self.adj_norm)
            loss_train = F.nll_loss(output[idx_train], labels[idx_train])
            loss_train.backward()
            optimizer.step()

            # Validation should be evaluated on the UPDATED parameters.
            self.eval()
            with torch.no_grad():
                output_val,_ = self.forward(self.features, self.adj_norm)
                loss_val = F.nll_loss(output_val[idx_val], labels[idx_val])
                acc_val = utils.accuracy(output_val[idx_val], labels[idx_val])

            if loss_val.item() < best_loss_val:
                best_loss_val = loss_val.item()
                self.output = output_val
                weights = deepcopy(self.state_dict())

            if acc_val > best_acc_val:
                best_acc_val = acc_val
                self.output = output_val
                weights = deepcopy(self.state_dict())

        if verbose:
            print('=== picking the best model according to validation ===')
        self.load_state_dict(weights)

    def test(self, features, edge_index, edge_weight, labels, idx_test):
        """Evaluate RobustGCN performance on test set."""
        self.eval()
        features = features.to(self.device)
        labels = labels.to(self.device)
        idx_test = idx_test.to(self.device)

        adj = _to_sparse_tensor(
            edge_index, num_nodes=features.size(0), edge_weight=edge_weight, device=self.device, dtype=features.dtype
        )

        with torch.no_grad():
            output, _ = self.forward(features, adj)
            acc_test = utils.accuracy(output[idx_test], labels[idx_test])
        return float(acc_test)

class RobustGCNConv(nn.Module):
    r"""
    Description
    -----------
    RobustGCN convolutional layer.
    Parameters
    ----------
    in_features : int
        Dimension of input features.
    out_features : int
        Dimension of output features.
    act0 : func of torch.nn.functional, optional
        Activation function. Default: ``F.elu``.
    act1 : func of torch.nn.functional, optional
        Activation function. Default: ``F.relu``.
    initial : bool, optional
        Whether to initialize variance.
    dropout : bool, optional
        Whether to dropout during training. Default: ``False``.
    """

    def __init__(self, in_features, out_features, act0=F.elu, act1=F.relu, initial=False, dropout=0.5):
        super(RobustGCNConv, self).__init__()
        self.mean_conv = nn.Linear(in_features, out_features)
        self.var_conv = nn.Linear(in_features, out_features)
        self.act0 = act0
        self.act1 = act1
        self.initial = initial
        self.dropout = dropout

    def reset_parameters(self):
        self.mean_conv.reset_parameters()
        self.var_conv.reset_parameters()
    
    def forward(self, mean, var=None, adj0=None, adj1=None):
        r"""
        Parameters
        ----------
        mean : torch.Tensor
            Tensor of mean of input features.
        var : torch.Tensor, optional
            Tensor of variance of input features. Default: ``None``.
        adj0 : torch.SparseTensor, optional
            Sparse tensor of adjacency matrix 0. Default: ``None``.
        adj1 : torch.SparseTensor, optional
            Sparse tensor of adjacency matrix 1. Default: ``None``.
        dropout : float, optional
            Rate of dropout. Default: ``0.0``.
        Returns
        -------
        """
        if self.initial:
            mean = F.dropout(mean, p=self.dropout, training=self.training)
            var= mean
            mean = self.mean_conv(mean)
            var = self.var_conv(var)
            mean = self.act0(mean)
            var = self.act1(var)
        else:
            mean = F.dropout(mean, p=self.dropout, training=self.training)
            var= F.dropout(var, p=self.dropout, training=self.training)
            mean = self.mean_conv(mean)
            var = self.var_conv(var)
            mean = self.act0(mean)
            var = self.act1(var)+1e-6 #avoid abnormal gradient
            attention = torch.exp(-var)
            mean = mean * attention
            var = var * attention * attention
            # print("adj0 mean",adj0,mean.shape)
            mean = adj0 @ mean
            var = adj1 @ var
            # print("mean1",mean.shape)
        return mean, var