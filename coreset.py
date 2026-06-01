'''
python coreset.py \
  --dataset Cora \
  --target_class 0 \
  --outter_num 512 \
  --k1a1 \
  --ensemble_mode single \
  --device_id 6 \
  --save_path ./selected/gm_nodes_Cora_t0_512_seed10.pt \
  --save_txt \
  --warmup_epochs 1
'''

import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import argparse
import math
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

# PyG dataset loading (aligned with run_test_phase_surrogate.py)
from torch_geometric.datasets import Planetoid, Flickr, Amazon, Coauthor
import torch_geometric.transforms as T

from models.k1a1 import k1a1
from models.k2a1 import k2a1
from models.k3a1 import k3a1

'''
python coreset.py \
  --dataset Cora \
  --target_class 0 \
  --outter_num 512 \
  --k1a1 \
  --ensemble_mode single \
  --device_id 0 \
  --save_path ./selected/gm_nodes_Cora_t0_512_seed10.pt \
  --save_txt \
  --warmup_epochs 1

'''

# -----------------------------
# Reproducibility
# -----------------------------
def reset_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False
    # torch.backends.cuda.matmul.allow_tf32 = False
    # torch.backends.cudnn.allow_tf32 = False
    # torch.use_deterministic_algorithms(True, warn_only=True)


# -----------------------------
# Trigger generator (GraphTrojanNet) and helper for trigger edges
# -----------------------------
class GradWhere(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, thrd, device):
        ctx.save_for_backward(input)
        rst = torch.where(
            input > thrd,
            torch.tensor(1.0, device=device, requires_grad=True),
            torch.tensor(0.0, device=device, requires_grad=True),
        )
        return rst

    @staticmethod
    def backward(ctx, grad_output):
        (input,) = ctx.saved_tensors
        grad_input = grad_output.clone()
        return grad_input, None, None


class GraphTrojanNet(nn.Module):
    """
    Input:  x_center (B, nfeat)
    Output: feat_raw  (B, trigger_size * nfeat)   [trigger node features flattened]
            edge_raw  (B, intra_edges)            [trigger intra-edge weights]
    """
    def __init__(self, device, nfeat, trigger_size, layernum=2, dropout=0.0):
        super().__init__()
        layers = []
        if dropout > 0:
            layers.append(nn.Dropout(p=dropout))
        for _ in range(layernum - 1):
            layers.append(nn.Linear(nfeat, nfeat))
            layers.append(nn.ReLU(inplace=True))
            if dropout > 0:
                layers.append(nn.Dropout(p=dropout))
        self.layers = nn.Sequential(*layers).to(device)

        self.feat = nn.Linear(nfeat, trigger_size * nfeat)
        self.edge = nn.Linear(nfeat, int(trigger_size * (trigger_size - 1) / 2))
        self.device = device

    def forward(self, x_center: torch.Tensor, thrd: float):
        GW = GradWhere.apply
        h = self.layers(x_center)
        feat_raw = self.feat(h)         # (B, trigger_size*nfeat)
        edge_raw = self.edge(h)         # (B, intra_edges)
        edge_raw = GW(edge_raw, thrd, self.device)  # binarize-like w/ straight-through grad
        return feat_raw, edge_raw


def get_trigger_index_multi(trigger_size: int, link_num: int, device: torch.device) -> torch.Tensor:
    """
    Build a template for a trigger component with:
      - link_num edges from attach node -> each trigger node (placeholders)
      - complete graph among trigger nodes (intra edges)
    Returned edge_index shape: (2, link_num + intra_edges)
    """
    edge_list = []
    for _ in range(link_num):
        edge_list.append([0, 0])  # placeholder [attach, trigger_node_i]
    for j in range(trigger_size):
        for k in range(j):
            edge_list.append([j, k])
    return torch.tensor(edge_list, device=device, dtype=torch.long).t()


def get_trojan_edge_multi(
    start: int,
    idx_attach: torch.Tensor,
    trigger_size: int,
    link_num: int,
    trigger_index_multi: torch.Tensor,
) -> torch.Tensor:
    """
    For each attach node, create a trigger component of size trigger_size.
    start: the starting node id of trigger nodes in the current graph
    idx_attach: (B,) attach node indices in the current graph
    Returns: undirected edge_index (2, 2 * B*(link_num+intra_edges))
    """
    edge_list = []
    s = start
    for idx in idx_attach.tolist():
        edges = trigger_index_multi.clone()

        # fill attach links
        for i in range(link_num):
            edges[0, i] = int(idx)
            edges[1, i] = int(s + i)  # connect to trigger node i

        # shift intra edges by start
        edges[:, link_num:] = edges[:, link_num:] + int(s)

        edge_list.append(edges)
        s += trigger_size

    edge_index = torch.cat(edge_list, dim=1)  # directed template edges
    row = torch.cat([edge_index[0], edge_index[1]], dim=0)
    col = torch.cat([edge_index[1], edge_index[0]], dim=0)
    return torch.stack([row, col], dim=0)


# -----------------------------
# Data loading (aligned with run_test_phase_surrogate.py)
# -----------------------------

def load_data(args,device):
    from torch_geometric.utils import to_undirected
    import torch_geometric.transforms as T
    transform = T.Compose([T.NormalizeFeatures()])

    if(args.dataset == 'Cora' or args.dataset == 'Citeseer' or args.dataset == 'Pubmed'):
        dataset = Planetoid(root='./data/', \
                            name=args.dataset,\
                            transform=transform)
    elif(args.dataset == 'Flickr'):
        dataset = Flickr(root='./data/Flickr/', \
                        transform=transform)
    elif(args.dataset == 'ogbn-arxiv'):
        from ogb.nodeproppred import PygNodePropPredDataset
        # Download and process data at './dataset/ogbg_molhiv/'
        dataset = PygNodePropPredDataset(name = 'ogbn-arxiv', root='./data/')
        split_idx = dataset.get_idx_split() 
    elif(args.dataset == 'Photo'):
        dataset = Amazon(root='./data/', \
                        name='Photo', \
                        transform=T.NormalizeFeatures())
    elif(args.dataset == 'Computers'):
        dataset = Amazon(root='./data/', \
                        name='Computers', \
                        transform=T.NormalizeFeatures())
    elif(args.dataset == 'CS' or args.dataset == 'Physics'):
        dataset = Coauthor(name = args.dataset, root='./data/',transform=transform)
    elif(args.dataset == 'Home' or args.dataset == 'Tech'):
        dataset = torch.zeros(10)

    data = dataset[0].to(device)

    if(args.dataset == 'ogbn-arxiv'):
        nNode = data.x.shape[0]
        setattr(data,'train_mask',torch.zeros(nNode, dtype=torch.bool).to(device))
        data.val_mask = torch.zeros(nNode, dtype=torch.bool).to(device)
        data.test_mask = torch.zeros(nNode, dtype=torch.bool).to(device)
        data.y = data.y.squeeze(1)
    if(args.dataset == 'Home' or args.dataset == 'Tech'):
        data = torch.load(f'./data/{args.dataset}/data.pt').to(device)
        data.y = data.y.squeeze(1)
    # we build our own train test split 
    #%% 
    from utils import get_split
    data, idx_train, idx_val, idx_clean_test, idx_atk = get_split(args,data,device)
    from torch_geometric.utils import to_undirected
    from utils import subgraph
    data.edge_index = to_undirected(data.edge_index)
    train_edge_index,_, edge_mask = subgraph(torch.bitwise_not(data.test_mask),data.edge_index,relabel_nodes=False)
    mask_edge_index = data.edge_index[:,torch.bitwise_not(edge_mask)]
    features = data.x
    labels = data.y
    edge_weight = torch.ones(train_edge_index.size(1), device=device, dtype=torch.float32)
    idx_unlabeled = (torch.bitwise_not(data.test_mask)&torch.bitwise_not(data.train_mask)).nonzero().flatten()

    return data, features, train_edge_index, edge_weight, labels, idx_train, idx_unlabeled, idx_val




"""Note

This script intentionally performs warmup and GradMatch coreset selection on the *full graph*.
The downstream step "build 2-hop ego subgraphs from selected centers" is a separate stage and
should be implemented elsewhere (after coreset selection), per your pipeline design.

Therefore, all subgraph-extraction utilities have been removed from this file to avoid
accidental usage and to keep the semantics unambiguous.
"""


# -----------------------------
# Surrogate ensemble: log-prob mixture
# -----------------------------
def ensemble_logprob_from_logp_list(
    logp_list: List[torch.Tensor],
    name_list: List[str],
    ensemble_mode: str,
    static_weights: Optional[Dict[str, float]] = None,
) -> torch.Tensor:
    """
    logp_list: list of (N,C) log_softmax outputs
    ensemble_mode:
      - single: return the first element
      - uniform: log( average_k exp(logp_k) ) = logsumexp(logp_k) - log(K)
      - static:  logsumexp(logp_k + log w_k)
    """
    if len(logp_list) == 0:
        raise RuntimeError("Empty surrogate outputs.")
    if len(logp_list) == 1 or ensemble_mode == "single":
        return logp_list[0]

    logp = torch.stack(logp_list, dim=0)  # (M,N,C)
    M = logp.size(0)

    mode = ensemble_mode.lower()
    if mode == "uniform":
        return torch.logsumexp(logp, dim=0) - math.log(float(M))

    if mode == "static":
        if static_weights is None:
            static_weights = {n: 1.0 for n in name_list}
        w = torch.tensor([float(static_weights.get(n, 1.0)) for n in name_list], device=logp.device, dtype=logp.dtype)
        w = torch.clamp(w, min=0.0)
        if w.sum().item() <= 0:
            w = torch.ones_like(w) / float(M)
        else:
            w = w / w.sum()
        logw = torch.log(w.clamp_min(1e-12))
        return torch.logsumexp(logp + logw.view(-1, 1, 1), dim=0)

    raise ValueError(f"Unknown ensemble_mode={ensemble_mode}")


def ensure_logprob(x: torch.Tensor) -> torch.Tensor:
    """Ensure `x` is log-probabilities (log softmax).

    Many codebases return `log_softmax` outputs for node classification and use `F.nll_loss`.
    Some models, however, return raw logits. This helper checks the log-normalizer:
        logsumexp(logp, dim=1) ~= 0  (for log-probabilities)
    and applies `F.log_softmax` if needed.
    """
    if x.numel() == 0:
        return x

    # Use a small sample to reduce overhead.
    n = x.size(0)
    take = min(256, n)
    xs = x[:take]
    lse = torch.logsumexp(xs, dim=1)
    # For log-probabilities, lse should be ~0.
    if torch.isfinite(lse).all() and lse.abs().median().item() < 1e-2:
        return x
    return F.log_softmax(x, dim=1)


# -----------------------------
# Coreset selection (unweighted) on gradient features
# -----------------------------
def greedy_select_unweighted(G: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Unweighted (unit-coefficient) greedy selection for
        min_{S:|S|=k} || g_full - sum_{v in S} g_v ||_2^2,
    where g_full := sum_{v in V} g_v and each item has fixed weight 1.

    Let r(S) = g_full - sum_{v in S} g_v be the residual. Adding an item j updates
        r' = r - g_j,
    and the objective change is
        ||r'||^2 - ||r||^2 = -2 <r, g_j> + ||g_j||^2.
    Therefore, the best greedy add step selects
        j = argmin_j ( -2 <r, g_j> + ||g_j||^2 )
          = argmax_j ( <r, g_j> - 0.5 ||g_j||^2 ).

    Returns:
      chosen: (k,) indices into rows of G, in selection order
      residual: (D,) residual vector after selecting chosen
    """
    if G.dim() != 2:
        raise ValueError(f"G must be 2D, got shape {tuple(G.shape)}")
    N, D = G.shape
    k = int(min(int(k), int(N)))
    device = G.device

    # g_full and initial residual r = g_full
    residual = G.sum(dim=0)  # (D,)
    norm2 = (G * G).sum(dim=1)  # (N,)

    chosen = torch.full((k,), -1, dtype=torch.long, device=device)
    alive = torch.ones(N, dtype=torch.bool, device=device)

    # Greedy forward selection
    for t in range(k):
        # score_j = <r, g_j> - 0.5 ||g_j||^2
        scores = (G @ residual) - 0.5 * norm2
        scores = scores.masked_fill(~alive, float("-inf"))
        j = int(torch.argmax(scores).item())
        chosen[t] = j
        alive[j] = False
        residual = residual - G[j]

    return chosen, residual


def best_improving_swap_unweighted(
    G: torch.Tensor,
    chosen: torch.Tensor,
    residual: torch.Tensor,
    norm2_all: Optional[torch.Tensor] = None,
) -> Tuple[float, int, int]:
    """
    Find the single best 1-swap (remove one selected, add one unselected) that
    strictly decreases the objective, for the same unweighted objective.

    Current objective: f = ||residual||^2 where residual = g_full - sum_{i in chosen} g_i.

    For a swap replacing i in S with j not in S:
        residual' = residual + g_i - g_j
        delta = f' - f = ||residual + g_i - g_j||^2 - ||residual||^2
                     = 2<residual, g_i> - 2<residual, g_j> + ||g_i||^2 + ||g_j||^2 - 2<g_i, g_j>.

    We compute the best swap exactly via a k x (N-k) dot-product matrix.
    Returns:
      best_delta: the minimal delta (negative means improvement)
      pos_i: index position within `chosen` to remove
      idx_j: row index in G to add
    """
    if chosen.numel() == 0:
        return 0.0, -1, -1

    device = G.device
    chosen = chosen.to(device)
    residual = residual.to(device)

    N = G.size(0)
    k = int(chosen.numel())

    inS = torch.zeros(N, dtype=torch.bool, device=device)
    inS[chosen] = True
    outside = torch.where(~inS)[0]  # (N-k,)

    if outside.numel() == 0:
        return 0.0, -1, -1

    Gs = G[chosen]      # (k, D)
    Go = G[outside]     # (m, D), m=N-k
    # Precompute norms (reuse if provided)
    if norm2_all is None:
        norm2_all = (G * G).sum(dim=1)
    norm2_s = norm2_all[chosen]     # (k,)
    norm2_o = norm2_all[outside]    # (m,)

    # A_i = 2<r, g_i> + ||g_i||^2
    rdot_s = Gs @ residual          # (k,)
    A = 2.0 * rdot_s + norm2_s      # (k,)

    # B_j = -2<r, g_j> + ||g_j||^2
    rdot_o = Go @ residual          # (m,)
    B = -2.0 * rdot_o + norm2_o     # (m,)

    # Dot_ij = <g_i, g_j>
    Dot = Gs @ Go.t()               # (k, m)

    # delta(i,j) = A_i + B_j - 2 * Dot_ij
    # For each i, best j minimizes delta: delta_i_min = A_i + min_j (B_j - 2*Dot_ij)
    # => delta_i_min = A_i - max_j (2*Dot_ij - B_j)
    score = 2.0 * Dot - B.view(1, -1)         # (k, m)
    best_score, best_jpos = torch.max(score, dim=1)  # (k,), (k,)
    delta_i_min = A - best_score              # (k,)

    best_delta, pos_i = torch.min(delta_i_min, dim=0)
    best_delta_val = float(best_delta.item())
    pos_i_val = int(pos_i.item())
    idx_j_val = int(outside[int(best_jpos[pos_i_val].item())].item())

    return best_delta_val, pos_i_val, idx_j_val


def refine_by_swaps_unweighted(
    G: torch.Tensor,
    chosen: torch.Tensor,
    residual: torch.Tensor,
    max_iters: int = 50,
    tol: float = 1e-9,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Monotone 1-swap local search refinement:
      repeatedly apply the best improving swap as long as it decreases objective.

    We guarantee f does not increase by accepting only swaps with delta < -tol.
    Returns refined (chosen, residual).
    """
    max_iters = int(max(0, max_iters))
    if max_iters == 0 or chosen.numel() == 0:
        # Ensure residual is consistent with chosen if caller passed a stale residual.
        g_full = G.sum(dim=0)
        residual = g_full - G[chosen].sum(dim=0)
        return chosen, residual

    device = G.device
    chosen = chosen.to(device)
    g_full = G.sum(dim=0)
    norm2_all = (G * G).sum(dim=1)

    # Recompute residual robustly (avoid drift from many incremental updates).
    residual = (g_full - G[chosen].sum(dim=0)).detach()

    for _ in range(max_iters):
        best_delta, pos_i, idx_j = best_improving_swap_unweighted(G, chosen, residual, norm2_all=norm2_all)
        if not (best_delta < -float(tol)) or pos_i < 0 or idx_j < 0:
            break

        idx_i = int(chosen[pos_i].item())

        # Apply swap: replace the element at position pos_i
        chosen[pos_i] = idx_j

        # Update residual exactly and detach to keep it leaf-like for speed
        residual = (residual + G[idx_i] - G[idx_j]).detach()

        # Optional safety: recompute and guard numerical drift (cheap since D is small)
        residual_check = (g_full - G[chosen].sum(dim=0)).detach()
        if (residual_check - residual).abs().max().item() > 1e-5:
            residual = residual_check

    return chosen, residual


def select_greedy_swap_unweighted(
    G: torch.Tensor,
    k: int,
    swap_max_iters: int = 50,
    swap_tol: float = 1e-9,
) -> torch.Tensor:
    """
    Convenience wrapper: greedy init + monotone swap refinement.
    Returns the chosen indices (k,) into rows of G, in a reproducible order.
    """
    chosen, residual = greedy_select_unweighted(G, k)
    chosen, _ = refine_by_swaps_unweighted(G, chosen, residual, max_iters=swap_max_iters, tol=swap_tol)
    return chosen
# -----------------------------
# Main selection routine
# -----------------------------
@torch.no_grad()
def freeze_model_params(m: nn.Module):
    for p in m.parameters():
        p.requires_grad_(False)


def gradmatch_rank_nodes_injected(
    *,
    device: torch.device,
    features: torch.Tensor,
    edge_index: torch.Tensor,
    edge_weight: Optional[torch.Tensor],
    labels: torch.Tensor,
    idx_train: torch.Tensor,
    idx_val: torch.Tensor,
    idx_unlabeled: torch.Tensor,
    target_class: int,
    # trigger / surrogate configs
    hidden: int,
    dropout: float,
    train_lr: float,
    weight_decay: float,
    pretrain_epochs: int,
    use_k1a1: bool,
    use_k2a1: bool,
    use_k3a1: bool,
    ensemble_mode: str,
    w_k1a1: float,
    w_k2a1: float,
    w_k3a1: float,
    # trigger configs
    trigger_size: int,
    link_num: int,
    thrd: float,
    trojan_lr: float,
    trojan_wd: float,
    warmup_epochs: int,
    warmup_centers: int,
    warmup_use_all: bool,
    # coreset configs
    outter_num: int,
    gm_candidate_cap: int,
    gm_chunk_size: int,
    gm_proj_dim: int,
    gm_include_train: bool,
    swap_max_iters: int,
    swap_tol: float,
    seed: int,
) -> torch.Tensor:
    """
    Returns ranked node ids (CPU tensor) in descending importance order, length = min(outter_num, |candidate_pool|).
    """

    reset_all_seeds(seed)

    # ---- candidate pool (optionally include train nodes) + deterministic shuffle + cap ----
    # By default we use unlabeled (non-train, non-test) nodes as candidates, aligned with many test-time
    # attack settings. However, if your objective is to learn triggers that generalize broadly, you may
    # include train nodes as well (labels are *not* used in coreset selection; only the target-class loss
    # on the injected graph is used).
    idx_unlabeled_cpu = idx_unlabeled.detach().cpu() if idx_unlabeled.is_cuda else idx_unlabeled.detach().cpu()
    cand_all = [idx_unlabeled_cpu]
    if gm_include_train:
        idx_train_cpu = idx_train.detach().cpu() if idx_train.is_cuda else idx_train.detach().cpu()
        cand_all.append(idx_train_cpu)

    cand_pool = torch.unique(torch.cat(cand_all, dim=0), sorted=False)

    # Deterministic shuffle to avoid index-order bias when scores are tied/near-tied.
    g = torch.Generator()
    g.manual_seed(seed)
    perm_all = torch.randperm(cand_pool.numel(), generator=g)
    cand_pool = cand_pool[perm_all]

    # Optional cap (subsample) for compute control.
    if gm_candidate_cap > 0 and cand_pool.numel() > gm_candidate_cap:
        cand_pool = cand_pool[: int(gm_candidate_cap)].clone()
    else:
        cand_pool = cand_pool.clone()

    # ---- build surrogate(s) and pretrain on clean graph ----
    nfeat = features.size(1)
    nclass = int(labels.max().item()) + 1

    surrogates: List[Tuple[str, nn.Module]] = []
    if use_k1a1:
        m = k1a1(nfeat=nfeat, nhid=hidden, nclass=nclass, dropout=dropout, device=device).to(device)
        surrogates.append(("k1a1", m))
    if use_k2a1:
        m = k2a1(nfeat=nfeat, nhid=hidden, nclass=nclass, dropout=dropout, lr=train_lr, weight_decay=weight_decay, device=device).to(device)
        surrogates.append(("k2a1", m))
    if use_k3a1:
        m = k3a1(nfeat=nfeat, nhid=hidden, nclass=nclass, dropout=dropout, lr=train_lr, weight_decay=weight_decay, device=device).to(device)
        surrogates.append(("k3a1", m))
    if len(surrogates) == 0:
        raise RuntimeError("No surrogate enabled. Set at least one of {use_k1a1,use_k2a1,use_k3a1}.")

    # clean graph tensors on device
    feat_dev = features.to(device)
    ei_dev = edge_index.to(device)
    if edge_weight is None:
        ew_dev = torch.ones(ei_dev.size(1), dtype=torch.float32, device=device)
    else:
        ew_dev = edge_weight.to(device)

    idx_train_dev = idx_train.to(device)

    for name, m in surrogates:
        opt = optim.Adam(m.parameters(), lr=train_lr, weight_decay=weight_decay)
        for ep in range(pretrain_epochs):
            m.train()
            opt.zero_grad()
            out, _ = m(feat_dev, ei_dev, ew_dev)
            out = ensure_logprob(out)
            loss = F.nll_loss(out[idx_train_dev], labels[idx_train_dev].to(device))
            loss.backward()
            opt.step()
        m.eval()
        freeze_model_params(m)

    # ---- trigger generator ----
    trojan = GraphTrojanNet(device=device, nfeat=nfeat, trigger_size=trigger_size, layernum=2, dropout=0.0).to(device)
    opt_t = optim.Adam(trojan.parameters(), lr=trojan_lr, weight_decay=trojan_wd)

    trigger_index_multi = get_trigger_index_multi(trigger_size=trigger_size, link_num=link_num, device=device)

    # ---- warmup (optional) on random centers, injected graph) ----
    if warmup_epochs > 0:
        # Warmup is only to bring the trigger generator to a reasonable operating point.
        # It does NOT affect which nodes get gradient features later: gradient features are
        # computed for *all* nodes in cand_pool in the next stage.
        #
        # You may warm up on:
        #   (a) all candidates (warmup_use_all=True or warmup_centers<=0), or
        #   (b) a random subset of size warmup_centers (default), for compute control.
        if warmup_use_all or int(warmup_centers) <= 0 or int(warmup_centers) >= int(cand_pool.numel()):
            warm_centers = cand_pool.clone()
        else:
            g = torch.Generator()
            g.manual_seed(seed)
            perm = torch.randperm(cand_pool.numel(), generator=g)
            warm_centers = cand_pool[perm[: int(warmup_centers)]].clone()

        # warmup on full graph injection (centers as idx_attach in full graph)
        warm_centers_dev = warm_centers.to(device)
        for ep in range(warmup_epochs):
            reset_all_seeds(seed + ep)
            trojan.train()
            opt_t.zero_grad()

            feat_raw, edge_raw = trojan(feat_dev[warm_centers_dev], thrd)
            attach_w = torch.ones((warm_centers_dev.numel(), link_num), dtype=torch.float32, device=device)
            trojan_w_full = torch.cat([attach_w, edge_raw], dim=1).flatten()
            trojan_feat_nodes = feat_raw.view(-1, feat_dev.size(1))

            trojan_edge = get_trojan_edge_multi(
                start=int(feat_dev.size(0)),
                idx_attach=warm_centers_dev,
                trigger_size=trigger_size,
                link_num=link_num,
                trigger_index_multi=trigger_index_multi,
            )
            upd_feat = torch.cat([feat_dev, trojan_feat_nodes], dim=0)
            upd_ei = torch.cat([ei_dev, trojan_edge], dim=1)
            upd_ew = torch.cat([ew_dev, trojan_w_full, trojan_w_full], dim=0)

            logp_list, name_list = [], []
            for n, m in surrogates:
                out, _ = m(upd_feat, upd_ei, upd_ew)
                out = ensure_logprob(out)
                logp_list.append(out)
                name_list.append(n)

            ens = ensemble_logprob_from_logp_list(
                logp_list=logp_list,
                name_list=name_list,
                ensemble_mode=ensemble_mode,
                static_weights={"k1a1": w_k1a1, "k2a1": w_k2a1, "k3a1": w_k3a1},
            )
            tgt = torch.full((warm_centers_dev.numel(),), int(target_class), device=device, dtype=torch.long)
            loss_bd = F.nll_loss(ens[warm_centers_dev], tgt)
            loss_bd.backward()
            opt_t.step()

    # ---- gradient feature extraction on injected graphs (chunked) ----
    trojan.eval()
    freeze_model_params(trojan)

    # gradient vector dimension:
    D_feat = int(trigger_size) * int(nfeat)
    D_edge = int(trigger_size * (trigger_size - 1) / 2)
    D = D_feat + D_edge

    # Optional random projection of per-node gradient vectors.
    # Set gm_proj_dim <= 0 to disable projection (use full D-dim gradients).
    # Projection is recommended when D is large, to keep selection efficient.
    use_proj = (int(gm_proj_dim) > 0) and (int(gm_proj_dim) < int(D))
    proj = None
    proj_dim = int(D)
    if use_proj:
        proj_dim = int(gm_proj_dim)
        gen = torch.Generator()
        gen.manual_seed(seed)
        # (D, proj_dim) with Rademacher / sqrt(proj_dim)
        proj = torch.empty((D, proj_dim), dtype=torch.float32)
        proj.bernoulli_(0.5, generator=gen)
        proj = proj * 2.0 - 1.0
        proj = proj / math.sqrt(float(proj_dim))
        proj = proj.to(device)

    Gproj_list = []
    node_list = []

    # loop chunks (enable grad explicitly to guard against outer no_grad contexts)
    total = int(cand_pool.numel())
    chunk = int(max(1, gm_chunk_size))
    with torch.enable_grad():
        for st in range(0, total, chunk):
            ed = min(total, st + chunk)
            centers_chunk_cpu = cand_pool[st:ed].clone()
            B = int(centers_chunk_cpu.numel())
            if B <= 0:
                continue

            # full-graph injection version (inject B triggers at once)
            centers_chunk = centers_chunk_cpu.to(device)
            with torch.no_grad():
                feat_raw0, edge_raw0 = trojan(feat_dev[centers_chunk], thrd)

            feat_raw = feat_raw0.detach().requires_grad_(True)
            edge_raw = edge_raw0.detach().requires_grad_(True)

            attach_w = torch.ones((B, link_num), dtype=torch.float32, device=device)
            trojan_w_full = torch.cat([attach_w, edge_raw], dim=1).flatten()
            trojan_feat_nodes = feat_raw.view(-1, feat_dev.size(1))

            trojan_edge = get_trojan_edge_multi(
                start=int(feat_dev.size(0)),
                idx_attach=centers_chunk,
                trigger_size=trigger_size,
                link_num=link_num,
                trigger_index_multi=trigger_index_multi,
            )
            upd_feat = torch.cat([feat_dev, trojan_feat_nodes], dim=0)
            upd_ei = torch.cat([ei_dev, trojan_edge], dim=1)
            upd_ew = torch.cat([ew_dev, trojan_w_full, trojan_w_full], dim=0)

            logp_list, name_list = [], []
            for n, m in surrogates:
                out, _ = m(upd_feat, upd_ei, upd_ew)
                out = ensure_logprob(out)
                logp_list.append(out)
                name_list.append(n)

            ens = ensemble_logprob_from_logp_list(
                logp_list=logp_list,
                name_list=name_list,
                ensemble_mode=ensemble_mode,
                static_weights={"k1a1": w_k1a1, "k2a1": w_k2a1, "k3a1": w_k3a1},
            )
            tgt = torch.full((B,), int(target_class), device=device, dtype=torch.long)
            loss_bd = F.nll_loss(ens[centers_chunk], tgt, reduction="sum")
            loss_bd.backward()

            g_feat = feat_raw.grad
            g_edge = edge_raw.grad
            if g_feat is None or g_edge is None:
                raise RuntimeError("Gradient extraction failed: got None grads.")

            g = torch.cat([g_feat, g_edge], dim=1)
            if use_proj:
                # (B, D) @ (D, proj_dim) -> (B, proj_dim)
                gproj = (g @ proj).detach().cpu()
            else:
                # Use full D-dim gradient vectors.
                gproj = g.detach().cpu()
            Gproj_list.append(gproj)
            node_list.append(centers_chunk_cpu)

            # clear grads on leaf tensors (good hygiene)
            feat_raw.grad = None
            edge_raw.grad = None

            # free large tensors early to reduce peak memory
            del upd_feat, upd_ei, upd_ew, ens, logp_list, name_list, g

    if len(Gproj_list) == 0:
        raise RuntimeError("No gradient features computed; check gm_chunk_size / candidate pool / data integrity.")

    Gproj_cpu = torch.cat(Gproj_list, dim=0)      # (Ncand, proj_dim) on CPU
    nodes_cpu = torch.cat(node_list, dim=0)       # (Ncand,) node ids on CPU
    row_norm = (Gproj_cpu.float().pow(2).sum(dim=1)).sqrt()
    print("min/median/max norm:", row_norm.min().item(), row_norm.median().item(), row_norm.max().item())
    print("<=1e-12:", (row_norm <= 1e-12).sum().item(), "/", row_norm.numel())
    print("<=1e-8 :", (row_norm <= 1e-8 ).sum().item(), "/", row_norm.numel())

    assert Gproj_cpu.size(0) == nodes_cpu.numel()
    # ---- unweighted coreset selection: greedy init + monotone 1-swap refinement ----
    # Selection is performed on the projected gradient features `Gproj_cpu`.
    # We may move it to CUDA for faster matrix ops if available.
    sel_dev = device if device.type == "cuda" else torch.device("cpu")
    Gsel = Gproj_cpu.to(sel_dev)

    chosen_idx = select_greedy_swap_unweighted(
        Gsel,
        k=int(outter_num),
        swap_max_iters=int(swap_max_iters),
        swap_tol=float(swap_tol),
    ).detach().cpu()

    ranked_nodes = nodes_cpu[chosen_idx]  # (outter_num,)

    return ranked_nodes


# -----------------------------
# CLI
# -----------------------------
def build_arg_parser():
    p = argparse.ArgumentParser("GradMatch coreset selection on injected graphs (trigger training)")
    # Data source (align with run_test_phase_surrogate.py)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--dataset", type=str, default=None,
                     choices=["Cora","Citeseer","Pubmed","Flickr","ogbn-arxiv","Photo","Computers","CS","Physics","Home","Tech"],
                     help="Dataset name (preferred; aligned with run_test_phase_surrogate.py)")
    src.add_argument("--bundle_path", type=str, default=None,
                     help="Optional legacy: torch.load-able graph bundle path")
    p.add_argument("--data_root", type=str, default="./data/",
                   help="Root directory for datasets (same default as run_test_phase_surrogate.py)")

    # Device
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--device_id", type=int, default=None,
                   help="Optional convenience (like run_test_phase_surrogate.py). Overrides --device if set.")
    p.add_argument("--no_cuda", action="store_true", default=False)

    # Output
    p.add_argument("--save_path", type=str, default=None,
                   help="Where to save selected node ids (.pt). If omitted, uses an auto filename.")
    p.add_argument("--save_txt", action="store_true",
                   help="Also write a .txt file with one node id per line.")

    p.add_argument("--seed", type=int, default=10)

    # task / selection
    p.add_argument("--target_class", type=int, required=True)
    p.add_argument("--outter_num", type=int, default=1024)
    p.add_argument("--gm_candidate_cap", type=int, default=16384)
    p.add_argument("--gm_include_train", action="store_true",
                   help="Include idx_train nodes in the candidate pool in addition to idx_unlabeled. "
                        "Selection never uses ground-truth labels; it only uses the target-class loss on injected graphs.")
    p.add_argument("--gm_chunk_size", type=int, default=64)
    p.add_argument("--gm_proj_dim", type=int, default=256,
                   help="Random projection dimension for gradient features. Set <=0 to disable projection and use full gradients.")

    p.add_argument("--swap_max_iters", type=int, default=200,
                   help="Max iterations of monotone 1-swap local search refinement (0 disables).")
    p.add_argument("--swap_tol", type=float, default=1e-9,
                   help="Improvement tolerance for accepting a swap (delta < -swap_tol).")


    # surrogate
    p.add_argument("--k1a1", action="store_true")
    p.add_argument("--k2a1", action="store_true")
    p.add_argument("--k3a1", action="store_true")
    p.add_argument("--ensemble_mode", type=str, default="single", choices=["single", "uniform", "static"])
    p.add_argument("--w_k1a1", type=float, default=1.0)
    p.add_argument("--w_k2a1", type=float, default=1.0)
    p.add_argument("--w_k3a1", type=float, default=1.0)

    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--train_lr", type=float, default=0.01)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--pretrain_epochs", type=int, default=200)

    # trigger generator
    p.add_argument("--trigger_size", type=int, default=3)
    p.add_argument("--link_num", type=int, default=1)
    p.add_argument("--thrd", type=float, default=0.5)
    p.add_argument("--trojan_lr", type=float, default=0.01)
    p.add_argument("--trojan_wd", type=float, default=5e-4)

    # warmup
    p.add_argument("--warmup_epochs", type=int, default=5)
    p.add_argument("--warmup_centers", type=int, default=0,
                   help="Number of warmup centers. If <=0, warm up on ALL candidates.")
    p.add_argument("--warmup_use_all", action="store_true",
                   help="Warm up on all candidates (equivalent to --warmup_centers<=0).")

    return p


def main():
    args = build_arg_parser().parse_args()
    reset_all_seeds(args.seed)

    if args.device_id is not None:
        use_cuda = (not args.no_cuda) and torch.cuda.is_available()
        device = torch.device(f"cuda:{int(args.device_id)}" if use_cuda else "cpu")
    else:
        if str(args.device).startswith("cuda") and (args.no_cuda or not torch.cuda.is_available()):
            print(f"[Warn] CUDA not available/disabled, falling back to CPU (requested: {args.device}).")
            device = torch.device("cpu")
        else:
            device = torch.device(str(args.device))

    # Load data
    data, features, edge_index, edge_weight, labels, idx_train, idx_unlabeled, idx_val = load_data(args, device)

    ranked = gradmatch_rank_nodes_injected(

        device=device,
        features=features,
        edge_index=edge_index,
        edge_weight=edge_weight,
        labels=labels,
        idx_train=idx_train,
        idx_val=idx_val,
        idx_unlabeled=idx_unlabeled,
        target_class=int(args.target_class),
        hidden=int(args.hidden),
        dropout=float(args.dropout),
        train_lr=float(args.train_lr),
        weight_decay=float(args.weight_decay),
        pretrain_epochs=int(args.pretrain_epochs),
        use_k1a1=bool(args.k1a1),
        use_k2a1=bool(args.k2a1),
        use_k3a1=bool(args.k3a1),
        ensemble_mode=str(args.ensemble_mode),
        w_k1a1=float(args.w_k1a1),
        w_k2a1=float(args.w_k2a1),
        w_k3a1=float(args.w_k3a1),
        trigger_size=int(args.trigger_size),
        link_num=int(args.link_num),
        thrd=float(args.thrd),
        trojan_lr=float(args.trojan_lr),
        trojan_wd=float(args.trojan_wd),
        warmup_epochs=int(args.warmup_epochs),
        warmup_centers=int(args.warmup_centers),
        warmup_use_all=bool(args.warmup_use_all),
        outter_num=int(args.outter_num),
        gm_candidate_cap=int(args.gm_candidate_cap),
        gm_chunk_size=int(args.gm_chunk_size),
        gm_proj_dim=int(args.gm_proj_dim),
        gm_include_train=bool(args.gm_include_train),
        swap_max_iters=int(args.swap_max_iters),
        swap_tol=float(args.swap_tol),
        seed=int(args.seed),
    )

    # print ranking high->low (selection order)
    ranked_list = ranked.detach().cpu().tolist()
    print("=== GradMatch selected node ranking (high -> low) ===")
    for i, nid in enumerate(ranked_list):
        print(f"{i:04d}	{nid}")

    # Save selected node ids for downstream usage
    auto_name = None
    if args.dataset is not None:
        auto_name = f"gm_nodes_{args.dataset}_t{int(args.target_class)}_k{int(args.outter_num)}_seed{int(args.seed)}.pt"
    else:
        auto_name = f"gm_nodes_bundle_t{int(args.target_class)}_k{int(args.outter_num)}_seed{int(args.seed)}.pt"
    save_path = args.save_path or auto_name
    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    selected = torch.tensor(ranked_list, dtype=torch.long)
    payload = {
        "selected": selected,
        "dataset": args.dataset,
        "bundle_path": args.bundle_path,
        "target_class": int(args.target_class),
        "outter_num": int(args.outter_num),
        "seed": int(args.seed),
    }
    torch.save(payload, save_path)
    print(f"[Saved] selected node ids to: {save_path}")
    if args.save_txt:
        txt_path = os.path.splitext(save_path)[0] + ".txt"
        with open(txt_path, "w", encoding="utf-8") as f:
            for nid in ranked_list:
                f.write(f"{nid}\n")
        print(f"[Saved] selected node ids txt to: {txt_path}")


if __name__ == "__main__":
    main()
