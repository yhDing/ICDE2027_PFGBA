#%%
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

from copy import deepcopy
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import utils
import random

from torch_geometric.utils import k_hop_subgraph

from models.GCN_Encoder import GCN_Encoder
from models.k1a1 import k1a1
from models.k2a1 import k2a1
from models.k3a1 import k3a1
from models.k1a2 import k1a2
from models.k2a2 import k2a2
from models.k3a2 import k3a2

#%%
class GradWhere(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, thrd, device):
        ctx.save_for_backward(input)
        rst = torch.where(input>thrd, torch.tensor(1.0, device=device, requires_grad=True),
                                      torch.tensor(0.0, device=device, requires_grad=True))
        return rst

    @staticmethod
    def backward(ctx, grad_output):
        input, = ctx.saved_tensors
        grad_input = grad_output.clone()
        return grad_input, None, None

class GraphTrojanEncDec(nn.Module):
    def __init__(
        self,
        device,
        args,
        nfeat: int,
        trigger_size: int,
        enc_hid: int,
        dropout: float = 0.0,
        use_subgraph_summary: bool = False,
        slot_dim: int = None,
        dec_hid: int = None,
    ):
        super(GraphTrojanEncDec, self).__init__()
        assert device is not None, "Please specify 'device'!"
        self.device = device
        self.args = args
        self.nfeat = int(nfeat)
        self.trigger_size = int(trigger_size)
        self.use_subgraph_summary = use_subgraph_summary and (args.evaluate_mode == '1by1')
        self.encoder = GCN_Encoder(
            nfeat=self.nfeat,
            nhid=int(enc_hid),
            nclass=1,                 # dummy head
            dropout=float(dropout),
            lr=0.01,
            weight_decay=0.0,
            layer=2,
            device=device,
        ).to(device)

        # -------- Decoder --------
        slot_dim = int(enc_hid) if slot_dim is None else int(slot_dim)
        dec_hid = int(enc_hid) if dec_hid is None else int(dec_hid)

        self.slot_emb = nn.Parameter(torch.randn(self.trigger_size, slot_dim, device=device) * 0.02)

        base_dim = self.nfeat + int(enc_hid)
        if self.use_subgraph_summary:
            base_dim += int(enc_hid)
        u_in_dim = base_dim + slot_dim

        # u_j = MLP_u(...)
        self.mlp_u = nn.Sequential(
            nn.Linear(u_in_dim, dec_hid),
            nn.ReLU(inplace=True),
            nn.Linear(dec_hid, dec_hid),
            nn.ReLU(inplace=True),
        ).to(device)

        self.feat_proj = nn.Linear(dec_hid, self.nfeat).to(device)

        self.dec_hid = int(dec_hid)
        num_inner_edges = int(self.trigger_size * (self.trigger_size - 1) / 2)
        self.num_inner_edges = num_inner_edges

        if num_inner_edges > 0:
            # W_in: (D, D)
            self.W_in = nn.Parameter(torch.empty(self.dec_hid, self.dec_hid, device=device))
            nn.init.xavier_uniform_(self.W_in)

            pair_j, pair_k = [], []
            for j in range(self.trigger_size):
                for k in range(j):
                    pair_j.append(j)
                    pair_k.append(k)
            self.register_buffer("pair_j", torch.tensor(pair_j, dtype=torch.long))
            self.register_buffer("pair_k", torch.tensor(pair_k, dtype=torch.long))
        else:
            self.register_parameter("W_in", None)
            self.register_buffer("pair_j", torch.empty((0,), dtype=torch.long))
            self.register_buffer("pair_k", torch.empty((0,), dtype=torch.long))

    @staticmethod
    def _mean_pool_by_component(h: torch.Tensor, comp_id: torch.Tensor, num_comp: int):
        N, D = h.size(0), h.size(1)
        comp_id = comp_id.to(h.device).long()
        num_comp = int(num_comp)

        # sum
        out = torch.zeros((num_comp, D), device=h.device, dtype=h.dtype)
        out.index_add_(0, comp_id, h)

        # count
        ones = torch.ones((N,), device=h.device, dtype=h.dtype)
        cnt = torch.zeros((num_comp,), device=h.device, dtype=h.dtype)
        cnt.index_add_(0, comp_id, ones)
        cnt = cnt.clamp_min(1.0).unsqueeze(1)

        return out / cnt

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        idx_attach: torch.Tensor,
        thrd: float,
        comp_id: torch.Tensor = None,
        num_comp: int = None,
    ):
        GW = GradWhere.apply

        h_all = self.encoder.get_h_train(x, edge_index, edge_weight)  # (N, enc_hid)

        idx_attach = idx_attach.to(x.device).long()
        x_i = x[idx_attach]          # (B, F)
        h_i = h_all[idx_attach]      # (B, H)

        # -------- optional subgraph global summary c --------
        if self.use_subgraph_summary:
            if (comp_id is None) or (num_comp is None):
                c_global = h_all.mean(dim=0, keepdim=True)  # (1, H)
                c_i = c_global.repeat(idx_attach.numel(), 1)
            else:
                comp_id = comp_id.to(x.device).long()
                if num_comp is None:
                    num_comp = int(comp_id.max().item()) + 1
                c_all = self._mean_pool_by_component(h_all, comp_id, int(num_comp))  # (num_comp, H)
                c_i = c_all[comp_id[idx_attach]]  # (B, H)
            base = torch.cat([x_i, h_i, c_i], dim=1)  # (B, F+H+H)
        else:
            base = torch.cat([x_i, h_i], dim=1)       # (B, F+H)

        B = base.size(0)
        K = self.trigger_size

        # -------- Decode: u_j for each slot --------
        # slot_emb: (K, S) -> broadcast to (B, K, S)
        slot = self.slot_emb.unsqueeze(0).expand(B, K, -1)
        base_rep = base.unsqueeze(1).expand(B, K, -1)
        u_in = torch.cat([base_rep, slot], dim=2).reshape(B * K, -1)  # (B*K, u_in_dim)

        u = self.mlp_u(u_in).reshape(B, K, -1)  # (B, K, dec_hid)

        # trigger node features: (B, K, F) -> (B, K*F)
        trig_x = self.feat_proj(u).reshape(B, K * self.nfeat)

        # trigger inner edges -> discrete weights (0/1)
        if self.num_inner_edges == 0:
            edge_w = trig_x.new_zeros((B, 0))
        else:
            # u: (B, K, D)
            # logits_{jk} = u_j^T W_in u_k
            uW = torch.matmul(u, self.W_in)                 # (B, K, D)
            logits_mat = torch.einsum("bkd,bqd->bkq", uW, u) # (B, K, K)

            edge_logits = logits_mat[:, self.pair_j, self.pair_k]   # (B, num_inner_edges)

            edge_prob = torch.sigmoid(edge_logits)
            edge_w = GW(edge_prob, thrd, x.device)

        return trig_x, edge_w

class HomoLoss(nn.Module):
    def __init__(self, args, device, temperature: float = 0.01, sharpness: float = 1.0):
        super(HomoLoss, self).__init__()
        self.args = args
        self.device = device
        self.temperature = temperature
        self.sharpness = sharpness

    def forward(self, trigger_edge_index, trigger_edge_weights, x, thrd):
        # keep only active trigger edges (align with your pruning logic)
        mask = trigger_edge_weights > 0.0
        trigger_edge_index = trigger_edge_index[:, mask]

        if trigger_edge_index.numel() == 0:
            # no active edges -> no homophily constraint can be applied
            return torch.tensor(0.0, device=x.device, dtype=x.dtype)

        edge_sims = F.cosine_similarity(
            x[trigger_edge_index[0]],
            x[trigger_edge_index[1]],
            dim=1
        )

        # soft-threshold penalty:
        # penalty ~ 0 when sim >= thrd, grows fast when sim < thrd
        T = max(float(self.temperature), 1e-6)
        z = (thrd - edge_sims) * float(self.sharpness) / T
        loss = (F.softplus(z) * T).mean()
        return loss


def _resolve_selected_nodes_path(args):
    for key in ["selected_nodes_path", "gm_nodes_path", "coreset_path", "selected_path"]:
        p = getattr(args, key, None)
        if p is not None and str(p).strip() != "":
            return str(p)
    ds = getattr(args, "dataset", None)
    t = getattr(args, "target_class", None)
    k = getattr(args, "outter_num", None)
    seed = getattr(args, "seed", None)
    if ds is None or t is None or k is None or seed is None:
        return None

    base = f"gm_nodes_{ds}_t{int(t)}_{int(k)}_seed{int(seed)}"
    # try common extensions
    script_dir = os.path.dirname(os.path.abspath(__file__))
    for ext in [".txt"]:
        for cand in [
            os.path.join("./selected", base + ext),
            os.path.join(script_dir, "selected", base + ext),
        ]:
            print('check selected nodes from: ', cand)
            if os.path.exists(cand):
                print('load selected nodes from: ', cand)
                return cand
    print('selected nodes not found')
    return None


def _load_selected_nodes_as_tensor(path: str, outter_num: int):
    if path is None:
        raise ValueError("selected nodes path is None")

    p = str(path)
    if not os.path.exists(p):
        raise FileNotFoundError(f"Selected nodes file not found: {p}")

    if p.endswith(".txt"):
        ids = []
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                parts = s.split()
                try:
                    nid = int(parts[-1])
                except Exception:
                    continue
                ids.append(nid)
        if len(ids) == 0:
            raise ValueError(f"No node ids parsed from txt: {p}")
        nodes = torch.tensor(ids, dtype=torch.long)
    else:
        obj = torch.load(p, map_location="cpu")
        if torch.is_tensor(obj):
            nodes = obj.detach().cpu().to(torch.long).view(-1)
        elif isinstance(obj, (list, tuple)):
            nodes = torch.tensor(list(obj), dtype=torch.long).view(-1)
        elif isinstance(obj, dict):
            key = None
            for k in ["nodes", "node_ids", "idx", "indices", "selected", "centers"]:
                if k in obj:
                    key = k
                    break
            if key is None:
                raise ValueError(f"Unsupported dict format in {p}. Keys: {list(obj.keys())[:20]}")
            val = obj[key]
            if torch.is_tensor(val):
                nodes = val.detach().cpu().to(torch.long).view(-1)
            else:
                nodes = torch.tensor(list(val), dtype=torch.long).view(-1)
        else:
            raise ValueError(f"Unsupported selected nodes format: {type(obj)} from {p}")

    seen = set()
    uniq = []
    for nid in nodes.tolist():
        if nid not in seen:
            seen.add(nid)
            uniq.append(nid)
    nodes = torch.tensor(uniq, dtype=torch.long)

    outter_num = int(outter_num)
    if nodes.numel() < outter_num:
        raise ValueError(
            f"Selected nodes file {p} contains only {nodes.numel()} ids, but outter_num={outter_num} is required."
        )
    return nodes[:outter_num].clone()





import numpy as np
class Backdoor:

    def __init__(self, args, device):
        self.args = args
        self.device = device
        self.weights = None
        self.trigger_index = self.get_trigger_index(args.trigger_size)
        self.trigger_index_multi = self.get_trigger_index_muti(args.trigger_size,args.link_num)
        
    def _reset_all_seeds(self, seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True, warn_only=True)

    def get_trigger_index(self,trigger_size):
        edge_list = []
        edge_list.append([0,0])
        for j in range(trigger_size):
            for k in range(j):
                edge_list.append([j,k])
        edge_index = torch.tensor(edge_list,device=self.device).long().T
        return edge_index

    def get_trigger_index_muti(self,trigger_size,link_num):
        edge_list = []

        for i in range(link_num):
            edge_list.append([0, 0])  

        for j in range(trigger_size):
            for k in range(j):
                edge_list.append([j, k])

        edge_index = torch.tensor(edge_list, device=self.device).long().T
        return edge_index


    '''
    start = 100
    idx_attach = [10, 20]
    edge_index = tensor([[ 10, 101, 102, 102,  20, 104, 105, 105],
                            [100, 100, 100, 101, 103, 103, 103, 104]])
    '''
    def get_trojan_edge(self, start, idx_attach, trigger_size):
        edge_list = []
        for idx in idx_attach:
            edges = self.trigger_index.clone()
            edges[0,0] = idx
            edges[1,0] = start
            edges[:,1:] = edges[:,1:] + start

            edge_list.append(edges)
            start += trigger_size
        edge_index = torch.cat(edge_list,dim=1)
        # to undirected
        row = torch.cat([edge_index[0], edge_index[1]])
        col = torch.cat([edge_index[1],edge_index[0]])
        edge_index = torch.stack([row,col])
        return edge_index

    def get_trojan_edge_multi(self, start, idx_attach, trigger_size, link_num):
        edge_list = []
        for idx in idx_attach:
            edges = self.trigger_index_multi.clone()

            for i in range(link_num):
                edges[0, i] = idx
                edges[1, i] = start + i

            edges[:, link_num:] = edges[:, link_num:] + start

            edge_list.append(edges)
            start += trigger_size

        edge_index = torch.cat(edge_list, dim=1)
        # to undirected
        row = torch.cat([edge_index[0], edge_index[1]])
        col = torch.cat([edge_index[1], edge_index[0]])
        edge_index = torch.stack([row, col])
        return edge_index
    def simi(self, z1, z2):
        z1 = F.normalize(z1)
        z2 = F.normalize(z2)
        s = torch.mm(z1, z2.t())
        return s
    
    def con_loss(self, z1, z2, labels, output=None):
        if (z1 is None) or (z2 is None) or (labels is None):
            return torch.tensor(0.0, device=self.device)

        if z1.numel() == 0 or z2.numel() == 0:
            return z1.new_zeros(())

        # Select target-class positives from the reference set.
        target_class = int(getattr(self.args, "target_class", 0))
        pos_mask = (labels == target_class)
        if (not torch.is_tensor(pos_mask)) or (pos_mask.sum().item() == 0):
            return z1.new_zeros(())

        z_pos = z2[pos_mask]

        max_pos = int(getattr(self.args, "con_pos_num", 128))
        if max_pos > 0 and z_pos.size(0) > max_pos:
            perm = torch.randperm(z_pos.size(0), device=z_pos.device)
            z_pos = z_pos[perm[:max_pos]]

        z_pos = z_pos.detach()

        # Cosine similarity (normalized dot-product).
        z1n = F.normalize(z1, dim=1)
        zpn = F.normalize(z_pos, dim=1)
        sim = torch.matmul(z1n, zpn.t())  # (B, N_pos)

        # Temperature controls how close this behaves to hard nearest-neighbor matching.
        tau = self.args.con_tau
        tau = max(tau, 1e-6)

        # log(mean_j exp(sim/tau)) = logsumexp(sim/tau) - log(N_pos)
        lse = torch.logsumexp(sim / tau, dim=1)
        npos = torch.tensor(float(sim.size(1)), device=sim.device, dtype=sim.dtype).clamp_min(1.0)
        log_mean_exp = lse - torch.log(npos)

        loss = -log_mean_exp.mean()
        return loss


    def inject_trigger(self, idx_attach, features,edge_index,edge_weight,device):
        self.trojan = self.trojan.to(device)
        idx_attach = idx_attach.to(device)
        features = features.to(device)
        edge_index = edge_index.to(device)
        edge_weight = edge_weight.to(device)
        self.trojan.eval()

        trojan_feat, trojan_weights = self.trojan(
            x=features,
            edge_index=edge_index,
            edge_weight=edge_weight,
            idx_attach=idx_attach,
            thrd=self.args.thrd,
            comp_id=None,
            num_comp=None,
        )  # Encoder-Decoder 触发器生成（不使用随机噪声）
        
        attach_weights = torch.ones([len(idx_attach), self.args.link_num],dtype=torch.float,device=self.device)
        
        trojan_weights = torch.cat([attach_weights,trojan_weights],dim=1)
        trojan_weights = trojan_weights.flatten()

        trojan_feat = trojan_feat.view([-1,features.shape[1]])

        trojan_edge = self.get_trojan_edge_multi(len(features),idx_attach,self.args.trigger_size,self.args.link_num).to(device)

        update_edge_weights = torch.cat([edge_weight,trojan_weights,trojan_weights])
        update_feat = torch.cat([features,trojan_feat])
        update_edge_index = torch.cat([edge_index,trojan_edge],dim=1)

        self.trojan = self.trojan.cpu()
        idx_attach = idx_attach.cpu()
        features = features.cpu()
        edge_index = edge_index.cpu()
        edge_weight = edge_weight.cpu()
        return update_feat, update_edge_index, update_edge_weights


    @staticmethod
    def _safe_normalize_weights(w: torch.Tensor, floor: float = 0.0) -> torch.Tensor:
        if w.numel() == 0:
            return w
        w = torch.clamp(w, min=0.0)
        s = w.sum()
        if not torch.isfinite(s) or s.item() <= 0:
            w = torch.ones_like(w) / float(w.numel())
        else:
            w = w / s

        floor = float(floor)
        if floor > 0.0:
            m = float(w.numel())
            w = (1.0 - floor) * w + (floor / m)
            w = w / w.sum().clamp_min(1e-12)
        return w

    @staticmethod
    def _probs_from_logp(logp_det: torch.Tensor, temperature: float = 1.0, eps: float = 1e-6) -> torch.Tensor:
        p = torch.exp(logp_det)  # (N, C)
        if eps > 0.0:
            c = p.size(-1)
            p = (1.0 - eps) * p + (eps / float(c))
        T = float(temperature)
        if abs(T - 1.0) > 1e-12:
            p = torch.pow(torch.clamp(p, min=1e-12), 1.0 / T)
            p = p / p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return p

    @staticmethod
    def _kl_divergence(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """KL(p||q) per-row. p,q: (B,C) probabilities."""
        p = torch.clamp(p, min=1e-12)
        q = torch.clamp(q, min=1e-12)
        return torch.sum(p * (torch.log(p) - torch.log(q)), dim=-1)

    @classmethod
    def _js_divergence(cls, p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """JS(p,q) per-row. p,q: (B,C) probabilities."""
        m = 0.5 * (p + q)
        return 0.5 * cls._kl_divergence(p, m) + 0.5 * cls._kl_divergence(q, m)

    def _compute_consensus_divergence(
        self,
        probs_list_det: list,
        idx_sel: torch.Tensor,
        metric: str = "js",
    ) -> torch.Tensor:
        if len(probs_list_det) == 1:
            return torch.zeros(1, device=probs_list_det[0].device, dtype=probs_list_det[0].dtype)

        # consensus probability (uniform mean across enabled models)
        p_bar = torch.stack(probs_list_det, dim=0).mean(dim=0)  # (N,C)
        p_bar = torch.clamp(p_bar, min=1e-12)
        p_bar = p_bar / p_bar.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        metric = str(metric).lower()
        d_list = []
        for p_k in probs_list_det:
            p_k_sel = p_k[idx_sel]
            p_bar_sel = p_bar[idx_sel]
            if metric == "kl":
                # one-sided KL(p_k || p_bar)
                d = self._kl_divergence(p_k_sel, p_bar_sel).mean()
            else:
                # default: JS divergence
                d = self._js_divergence(p_k_sel, p_bar_sel).mean()
            d_list.append(d)
        return torch.stack(d_list, dim=0)

    def _compute_dynamic_weights(
        self,
        logp_list: list,
        name_list: list,
        idx_sel: torch.Tensor,
        target_class: int,
    ) -> torch.Tensor:
        args = self.args
        mode = str(getattr(args, "ensemble_weight_mode", "static")).lower()

        # hyper-parameters (with safe defaults)
        consensus_beta = args.consensus_beta
        consensus_metric = str(getattr(args, "consensus_metric", "js")).lower()
        consensus_temp = args.consensus_temp
        consensus_eps = args.consensus_eps
        weight_floor = args.weight_floor

        device = logp_list[0].device
        dtype = logp_list[0].dtype

        # --- static weights ---
        if mode == "static":
            w_raw = []
            for n in name_list:
                w_raw.append(float(getattr(args, f"w_{n}", 1.0)))
            w = torch.tensor(w_raw, device=device, dtype=dtype)
            return self._safe_normalize_weights(w, floor=weight_floor)

        # detached probabilities for consensus / hardness
        probs_list_det = [self._probs_from_logp(lp.detach(), temperature=consensus_temp, eps=consensus_eps) for lp in logp_list]
        d = self._compute_consensus_divergence(probs_list_det, idx_sel=idx_sel, metric=consensus_metric)  # (M,)


        # Hardness: harder models (lower target prob) get higher weight.
        gamma = float(getattr(args, "hardness_gamma", 2.0))
        # target confidence s_k
        s_list = []
        for p_k in probs_list_det:
            s_list.append(p_k[idx_sel, int(target_class)].mean())
        s = torch.stack(s_list, dim=0)  # (M,)

        hardness = torch.clamp(1.0 - s, min=0.0).pow(gamma)
        consensus = torch.exp(-consensus_beta * d)
        w = hardness * consensus
        w = self._safe_normalize_weights(w, floor=weight_floor)


        # Optional EMA smoothing over iterations (stabilize 3-4 model setting)
        ema = float(getattr(args, "weight_ema", 0.0))
        if ema > 0.0:
            if not hasattr(self, "_ema_w") or self._ema_w is None or self._ema_w.numel() != w.numel():
                self._ema_w = w.detach().clone()
            else:
                self._ema_w = (1.0 - ema) * self._ema_w + ema * w.detach()
                self._ema_w = self._ema_w / self._ema_w.sum().clamp_min(1e-12)
            w = self._ema_w

        if getattr(args, "debug", True) and getattr(args, "print_ensemble_weights", True):
            parts = [f"{n}={float(wi):.3f}" for n, wi in zip(name_list, w.tolist())]
            print(f"[ensemble] mode={mode} weights: " + ", ".join(parts))
        return w


    def fit(self, data, features, edge_index, edge_weight, labels, idx_train, idx_unlabeled, idx_val):

        args = self.args

        self._reset_all_seeds(args.seed)

        if edge_weight is None:
            edge_weight = torch.ones([edge_index.shape[1]],device=self.device,dtype=torch.float)
        # self.idx_attach = idx_attach
        self.features = features
        self.edge_index = edge_index
        self.edge_weights = edge_weight
        self.labels = labels.clone()
        self.homo_loss = HomoLoss(self.args,self.device)
        self.shadow_model_11 = k1a1(nfeat=features.shape[1],
                         nhid=self.args.hidden,
                         nclass=labels.max().item() + 1,
                         dropout=args.dropout, device=self.device).to(self.device)
        
        self.shadow_model_21 = k2a1(nfeat=features.shape[1],
                         nhid=args.hidden,
                         nclass=labels.max().item() + 1,
                         dropout=args.dropout, 
                         lr=args.train_lr, 
                         weight_decay=args.weight_decay, 
                         device=self.device).to(self.device)
        
        self.shadow_model_31 = k3a1(nfeat=features.shape[1],
                         nhid=args.hidden,
                         nclass=labels.max().item() + 1,
                         dropout=args.dropout,
                         lr=args.train_lr,
                         weight_decay=args.weight_decay,
                         device=self.device).to(self.device)

        self.shadow_model_12 = k1a2(
                         nfeat=features.shape[1],
                         nhid=args.hidden,
                         nclass=labels.max().item() + 1,
                         dropout=args.dropout,
                         device=self.device,).to(self.device)

        self.shadow_model_22 = k2a2(
                         nfeat=features.shape[1],
                         nhid=args.hidden,
                         nclass=labels.max().item() + 1,
                         dropout=args.dropout,
                         lr=args.train_lr,
                         weight_decay=args.weight_decay,
                         device=self.device).to(self.device)

        self.shadow_model_32 = k3a2(
                         nfeat=features.shape[1],
                         nhid=args.hidden,
                         nclass=labels.max().item() + 1,
                         dropout=args.dropout,
                         lr=args.train_lr,
                         weight_decay=args.weight_decay,
                         device=self.device).to(self.device)


        optimizer_shadow_11 = optim.Adam(self.shadow_model_11.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        optimizer_shadow_21 = optim.Adam(self.shadow_model_21.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        optimizer_shadow_31 = optim.Adam(self.shadow_model_31.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        optimizer_shadow_12 = optim.Adam(self.shadow_model_12.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        optimizer_shadow_22 = optim.Adam(self.shadow_model_22.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        optimizer_shadow_32 = optim.Adam(self.shadow_model_32.parameters(), lr=args.lr, weight_decay=args.weight_decay)


        if args.debug:
            print("Pre-training surrogate model on clean data...")
        
        # train clean surrogate model, maybe multiple?
        if args.k1a1:
            for epoch in range(args.epochs):
                self.shadow_model_11.train()
                optimizer_shadow_11.zero_grad()
                
                output, _ = self.shadow_model_11(features, edge_index, edge_weight)
                loss = F.nll_loss(output[idx_train], self.labels[idx_train])
                loss.backward()
                optimizer_shadow_11.step()
                
                if args.debug and epoch % 50 == 0:
                    acc = utils.accuracy(output[idx_train], self.labels[idx_train])
                    print(f"Pre-train-k1a1 Epoch {epoch}, Loss: {loss:.5f}, Acc: {acc:.4f}")
            self.shadow_model_11.eval()

        if args.k2a1:
            for epoch in range(args.epochs):
                self.shadow_model_21.train()
                optimizer_shadow_21.zero_grad()
                
                output, _ = self.shadow_model_21(features, edge_index, edge_weight)
                loss = F.nll_loss(output[idx_train], self.labels[idx_train])
                loss.backward()
                optimizer_shadow_21.step()
                
                if args.debug and epoch % 50 == 0:
                    acc = utils.accuracy(output[idx_train], self.labels[idx_train])
                    print(f"Pre-train-k2a1 Epoch {epoch}, Loss: {loss:.5f}, Acc: {acc:.4f}")
            self.shadow_model_21.eval()
        
        if args.k3a1:
            for epoch in range(args.epochs):
                self.shadow_model_31.train()
                optimizer_shadow_31.zero_grad()
                
                output, _ = self.shadow_model_31(features, edge_index, edge_weight)
                loss = F.nll_loss(output[idx_train], self.labels[idx_train])
                loss.backward()
                optimizer_shadow_31.step()
                
                if args.debug and epoch % 50 == 0:
                    acc = utils.accuracy(output[idx_train], self.labels[idx_train])
                    print(f"Pre-train-k3a1 Epoch {epoch}, Loss: {loss:.5f}, Acc: {acc:.4f}")
            self.shadow_model_31.eval()

        if args.k1a2:
            for epoch in range(args.epochs):
                self.shadow_model_12.train()
                optimizer_shadow_12.zero_grad()
                
                output, _ = self.shadow_model_12(features, edge_index, edge_weight)
                loss = F.nll_loss(output[idx_train], self.labels[idx_train])
                loss.backward()
                optimizer_shadow_12.step()
                
                if args.debug and epoch % 50 == 0:
                    acc = utils.accuracy(output[idx_train], self.labels[idx_train])
                    print(f"Pre-train-k1a2 Epoch {epoch}, Loss: {loss:.5f}, Acc: {acc:.4f}")
            self.shadow_model_12.eval()

        if args.k2a2:
            for epoch in range(args.epochs):
                self.shadow_model_22.train()
                optimizer_shadow_22.zero_grad()

                output, _ = self.shadow_model_22(features, edge_index, edge_weight)
                loss = F.nll_loss(output[idx_train], self.labels[idx_train])
                loss.backward()
                optimizer_shadow_22.step()

                if args.debug and epoch % 50 == 0:
                    acc = utils.accuracy(output[idx_train], self.labels[idx_train])
                    print(f"Pre-train-k2a2 Epoch {epoch}, Loss: {loss:.5f}, Acc: {acc:.4f}")
            self.shadow_model_22.eval()

        if args.k3a2:
            for epoch in range(args.epochs):
                self.shadow_model_32.train()
                optimizer_shadow_32.zero_grad()

                output, _ = self.shadow_model_32(features, edge_index, edge_weight)
                loss = F.nll_loss(output[idx_train], self.labels[idx_train])
                loss.backward()
                optimizer_shadow_32.step()

                if args.debug and epoch % 50 == 0:
                    acc = utils.accuracy(output[idx_train], self.labels[idx_train])
                    print(f"Pre-train-k3a2 Epoch {epoch}, Loss: {loss:.5f}, Acc: {acc:.4f}")
            self.shadow_model_32.eval()

        
        if args.debug:
            print("Surrogate model pre-training completed. Parameters frozen.")
        
        self._reset_all_seeds(args.seed + 1000)

        self.trojan = GraphTrojanEncDec(
            device=self.device,
            args=args,
            nfeat=features.shape[1],
            trigger_size=args.trigger_size,
            enc_hid=args.hidden,
            dropout=float(getattr(args, 'trojan_dropout', 0.0)),
            use_subgraph_summary=bool(getattr(args, 'use_subgraph_summary', True)),
        ).to(self.device)
        optimizer_trigger = optim.Adam(self.trojan.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        
        loss_best = 1e8

        max_subgraph_nodes = int(getattr(args, "max_subgraph_nodes", 1000))
        max_subgraph_nodes = max(100, max_subgraph_nodes)

        # Cache CPU copies for k_hop_subgraph to avoid repeated device transfers.
        features_cpu = features.detach().cpu() if torch.is_tensor(features) and features.is_cuda else features.detach()
        edge_index_cpu = edge_index.detach().cpu() if torch.is_tensor(edge_index) and edge_index.is_cuda else edge_index.detach()
        edge_weight_cpu = None
        if edge_weight is not None:
            edge_weight_cpu = edge_weight.detach().cpu() if torch.is_tensor(edge_weight) and edge_weight.is_cuda else edge_weight.detach()

        # Fixed pool of outer centers: loaded from GradMatch/coreset output.
        # (Ranking order is preserved; we take the first outter_num ids.)
        with torch.no_grad():
            sel_path = _resolve_selected_nodes_path(args)
            use_selected_centers = (sel_path is not None)
            if use_selected_centers:
                if sel_path is None:
                    raise ValueError("use_selected_centers=True but cannot resolve selected nodes file. Please set args.selected_nodes_path (or args.gm_nodes_path) or place a file under ./selected/ following gm_nodes_{dataset}_t{target_class}_{outter_num}_seed{seed}.pt/.txt")
                centers_full = _load_selected_nodes_as_tensor(sel_path, outter_num=int(args.outter_num))
                if getattr(args, "debug", False):
                    print(f"[trigger-train][subgraph] loaded {centers_full.numel()} centers from {sel_path}")
            else:
                # fallback: random centers (original behavior)
                idx_unlabeled_cpu = idx_unlabeled.detach().cpu() if torch.is_tensor(idx_unlabeled) else torch.as_tensor(idx_unlabeled, dtype=torch.long)
                g = torch.Generator()
                g.manual_seed(int(args.seed) + 13579)
                perm = torch.randperm(idx_unlabeled_cpu.numel(), generator=g)
                centers_full = idx_unlabeled_cpu[perm[:int(args.outter_num)]].clone()

        train_mask_full = torch.zeros(features.size(0), dtype=torch.bool, device=self.device)
        train_mask_full[idx_train] = True

        def _extract_capped_2hop(center_id: int):
            nodeset, eidx, mapping, emask = k_hop_subgraph(
                node_idx=[int(center_id)],
                num_hops=2,
                edge_index=edge_index_cpu,
                relabel_nodes=True,
                num_nodes=int(features_cpu.size(0)),
            )
            if edge_weight_cpu is None:
                ew = torch.ones(eidx.size(1), dtype=torch.float32)
            else:
                ew = edge_weight_cpu[emask].to(torch.float32)

            n = int(nodeset.numel())
            center_local = int(mapping[0])

            if n <= max_subgraph_nodes:
                return nodeset, eidx, center_local, ew, "2hop"

            # Downsample nodes while always keeping the center.
            gen = torch.Generator()
            gen.manual_seed(int(args.seed) * 1000 + int(center_id) * 100 + 246)

            all_idx = torch.arange(n, dtype=torch.long)
            if n <= 1:
                subset = all_idx
            else:
                if center_local < 0 or center_local >= n:
                    center_local = 0
                cand = torch.cat([all_idx[:center_local], all_idx[center_local + 1:]], dim=0)
                k = int(max_subgraph_nodes) - 1
                if k <= 0 or cand.numel() == 0:
                    subset = torch.tensor([center_local], dtype=torch.long)
                else:
                    perm_c = cand[torch.randperm(cand.numel(), generator=gen)]
                    picked = perm_c[: min(k, int(perm_c.numel()))]
                    picked_sorted, _ = torch.sort(picked)
                    subset = torch.cat([torch.tensor([center_local], dtype=torch.long), picked_sorted], dim=0)

            keep = torch.zeros(n, dtype=torch.bool)
            keep[subset] = True

            # induced edges among kept nodes
            if eidx.numel() == 0:
                e_keep = torch.zeros(0, dtype=torch.bool)
            else:
                e_keep = keep[eidx[0]] & keep[eidx[1]]

            eidx_kept = eidx[:, e_keep] if e_keep.numel() > 0 else eidx[:, :0]
            ew_kept = ew[e_keep] if e_keep.numel() > 0 else ew[:0]

            # relabel subset nodes to [0..|subset|-1] following subset order
            old2new = torch.full((n,), -1, dtype=torch.long)
            old2new[subset] = torch.arange(subset.numel(), dtype=torch.long)
            if eidx_kept.numel() > 0:
                eidx_new = old2new[eidx_kept]
            else:
                eidx_new = eidx_kept  # empty

            nodeset_new = nodeset[subset]
            center_new = 0  # subset puts center first

            return nodeset_new, eidx_new, center_new, ew_kept, "downsample"

        # ---- build ONE disjoint-union base graph ONCE ----
        x_list = []
        ei_list = []
        ew_list = []
        nid_list = []
        comp_id_list = []  # 记录 disjoint-union 中每个节点所属的 component（用于均值池化得到子图摘要 c）
        center_local_list = []
        node_offset = 0
        mode_counts = {"2hop": 0, "downsample": 0}
        max_seen = 0

        for c in centers_full.tolist():
            sub_nodeset, sub_edge_index, center_local, sub_ew, mode_used = _extract_capped_2hop(int(c))
            mode_counts[mode_used] = mode_counts.get(mode_used, 0) + 1
            max_seen = max(max_seen, int(sub_nodeset.numel()))

            sub_x = features_cpu[sub_nodeset]
            x_list.append(sub_x)
            ei_list.append(sub_edge_index + int(node_offset))
            ew_list.append(sub_ew)
            nid_list.append(sub_nodeset)

            comp_idx = len(center_local_list)
            comp_id_list.append(torch.full((int(sub_nodeset.numel()),), comp_idx, dtype=torch.long))

            center_local_list.append(int(node_offset) + int(center_local))
            node_offset += int(sub_nodeset.numel())

        if node_offset <= 0:
            raise RuntimeError("Empty disjoint-union base graph: no centers/subgraphs were constructed.")

        if args.debug:
            print(
                f"[subgraph] full-batch base graph: centers={centers_full.numel()}, "
                f"base_nodes={node_offset}, max_component_nodes={max_seen}, "
                f"mode_counts={mode_counts}, max_subgraph_nodes={max_subgraph_nodes}"
            )

        base_feat = torch.cat(x_list, dim=0).to(self.device)
        base_edge_index = torch.cat(ei_list, dim=1).to(self.device) if len(ei_list) > 0 else torch.empty((2, 0), dtype=torch.long, device=self.device)
        base_edge_weight = torch.cat(ew_list, dim=0).to(self.device) if len(ew_list) > 0 else torch.empty((0,), dtype=torch.float32, device=self.device)
        batch_nid = torch.cat(nid_list, dim=0).to(self.device)  
        base_comp_id = torch.cat(comp_id_list, dim=0).to(self.device) 
        idx_attach = torch.tensor(center_local_list, dtype=torch.long, device=self.device)


        for i in range(args.trojan_epochs):

            epoch_seed = args.seed + i
            self._reset_all_seeds(epoch_seed)

            self.trojan.train()
            optimizer_trigger.zero_grad()

            # --------------------------
            # Inject trigger ONLY on center nodes of each component
            # --------------------------
            trojan_feat, trojan_weights = self.trojan(
                x=base_feat,
                edge_index=base_edge_index,
                edge_weight=base_edge_weight,
                idx_attach=idx_attach,
                thrd=args.thrd,
                comp_id=base_comp_id if bool(getattr(args, 'use_subgraph_summary', True)) else None,
                num_comp=int(centers_full.numel()),
            )

            attach_weights = torch.ones([idx_attach.numel(), self.args.link_num], dtype=torch.float, device=self.device)
            trojan_weights = torch.cat([attach_weights, trojan_weights], dim=1).flatten()
            trojan_feat = trojan_feat.view([-1, base_feat.shape[1]])

            trojan_edge = self.get_trojan_edge_multi(
                len(base_feat),
                idx_attach,
                self.args.trigger_size,
                self.args.link_num,
            ).to(self.device)

            update_edge_weights = torch.cat([base_edge_weight, trojan_weights, trojan_weights])
            update_feat = torch.cat([base_feat, trojan_feat])
            update_edge_index = torch.cat([base_edge_index, trojan_edge], dim=1)

            logp_list = []
            name_list = []
            all_features = None

            if args.k1a1:
                out_gcn, all_features = self.shadow_model_11(update_feat, update_edge_index, update_edge_weights)
                logp_list.append(out_gcn)  # already log_softmax
                name_list.append("k1a1")

            if args.k2a1:
                out_gat, gat_features = self.shadow_model_21(update_feat, update_edge_index, update_edge_weights)
                if all_features is None:
                    all_features = gat_features
                logp_list.append(out_gat)  # already log_softmax
                name_list.append("k2a1")

            if args.k3a1:
                out_sim, sim_features = self.shadow_model_31(update_feat, update_edge_index, update_edge_weights)
                if all_features is None:
                    all_features = sim_features
                logp_list.append(out_sim)  # already log_softmax
                name_list.append("k3a1")

            if args.k1a2:
                out_mid, mid_features = self.shadow_model_12(update_feat, update_edge_index, update_edge_weights)
                if all_features is None:
                    all_features = mid_features
                logp_list.append(out_mid)  # already log_softmax
                name_list.append("k1a2")

            if args.k2a2:
                out_att_mid, att_mid_features = self.shadow_model_22(update_feat, update_edge_index, update_edge_weights)
                if all_features is None:
                    all_features = att_mid_features
                logp_list.append(out_att_mid)
                name_list.append("k2a2")

            if args.k3a2:
                out_sim_mid, sim_mid_features = self.shadow_model_32(update_feat, update_edge_index, update_edge_weights)
                if all_features is None:
                    all_features = sim_mid_features
                logp_list.append(out_sim_mid)
                name_list.append("k3a2")


            if len(logp_list) == 0:
                raise RuntimeError("No surrogate models enabled.")

            w = self._compute_dynamic_weights(
                logp_list=logp_list,
                name_list=name_list,
                idx_sel=idx_attach,
                target_class=int(args.target_class),
            )
            logw = torch.log(w.clamp_min(1e-12))  # (M,)

            # stack: (M, N, C)
            logp = torch.stack(logp_list, dim=0)

            ensemble_logprob = torch.logsumexp(logp + logw.view(-1, 1, 1), dim=0)            # now use ensemble_logprob with NLL
            tgt = torch.full((idx_attach.numel(),), int(args.target_class), device=self.device, dtype=torch.long)
            loss_bd = F.nll_loss(ensemble_logprob[idx_attach], tgt)

            idx_train_in_batch = train_mask_full[batch_nid].nonzero().flatten()
            if idx_train_in_batch.numel() > 0:
                y_train_in_batch = self.labels[batch_nid[idx_train_in_batch]]
            else:
                # No training nodes included in this mini-batch subgraph union
                y_train_in_batch = torch.empty((0,), dtype=torch.long, device=self.device)
                loss_clean = torch.tensor(0.0, device=self.device)

            loss_sim = self.homo_loss(
                trojan_edge[:, :int(trojan_edge.shape[1] / 2)],
                trojan_weights,
                update_feat,
                self.args.homo_boost_thrd,
            )

            loss_con = self.con_loss(
                all_features[idx_attach],
                all_features[idx_train_in_batch],
                y_train_in_batch,
                output=None,
            )
            loss_final = 0.0
            loss_final = loss_final + self.args.target_loss_weight * loss_bd
            loss_final = loss_final + self.args.homo_loss_weight * loss_sim
            loss_final = loss_final + self.args.weight_targetclass * (loss_con + 1/args.con_tau)

            loss_final.backward()
            optimizer_trigger.step()

            if idx_train_in_batch.numel() > 0:
                acc_train_clean = utils.accuracy(ensemble_logprob[idx_train_in_batch], y_train_in_batch)
            else:
                acc_train_clean = float("nan")
            acc_train_outter = (ensemble_logprob[idx_attach].argmax(dim=1) == args.target_class).float().mean()


            if loss_final < loss_best:
                self.weights = deepcopy(self.trojan.state_dict())
                loss_best = float(loss_final)

            if args.debug and i % 20 == 0:
                print('Epoch {}, loss_bd: {:.5f}, loss_sim: {:.5f}, loss_target: {:.5f}, loss_final: {:.5f}'\
                        .format(i, loss_bd, loss_sim, loss_con, loss_final))
                print("Acc_train_clean: {:.4f}, ASR_train_outter: {:.4f}"\
                        .format(acc_train_clean, acc_train_outter))

