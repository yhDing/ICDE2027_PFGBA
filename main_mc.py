import os
import gc
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'max_split_size_mb:512')
import imp
import time
import argparse
import numpy as np
import torch
import random
from torch_geometric.loader import NeighborLoader
from torch_geometric.data import Data
from torch_geometric.datasets import Planetoid,Flickr,Amazon,Coauthor
# from torch.serialization import add_safe_globals  # or: from torch.serialization import safe_globals
# from torch_geometric.data import Data
# from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr
# from torch_geometric.data.storage import GlobalStorage, NodeStorage, EdgeStorage
# add_safe_globals([Data])   
# add_safe_globals([DataEdgeAttr])
# add_safe_globals([DataTensorAttr])
# add_safe_globals([GlobalStorage, NodeStorage, EdgeStorage])

# from torch_geometric.loader import DataLoader
from help_funcs import prune_unrelated_edge,prune_unrelated_edge_isolated,reconstruct_prune_unrelated_edge
import scipy.sparse as sp
from utils import set_seed

# Training settings
parser = argparse.ArgumentParser()
parser.add_argument('--debug', action='store_true',
        default=True, help='debug mode')
parser.add_argument('--no-cuda', action='store_true', default=False,
                    help='Disables CUDA training.')
parser.add_argument('--seed', type=int, default=10, help='Random seed.')
parser.add_argument('--model', type=str, default='GCN', help='model',
                    choices=['GCN','GAT','GraphSage','GIN'])
parser.add_argument('--dataset', type=str, default='Cora', 
                    help='Dataset',
                    choices=['Cora','Citeseer','Pubmed','Flickr','ogbn-arxiv','Photo','Computers','CS','Physics','Home','Tech'])
parser.add_argument('--train_lr', type=float, default=0.01,
                    help='Initial learning rate.')
parser.add_argument('--weight_decay', type=float, default=5e-4,
                    help='Weight decay (L2 loss on parameters).')
parser.add_argument('--hidden', type=int, default=32,
                    help='Number of hidden units.')
parser.add_argument('--thrd', type=float, default=0.5)
parser.add_argument('--target_class', type=int, default=0)
parser.add_argument('--dropout', type=float, default=0.5,
                    help='Dropout rate (1 - keep probability).')
parser.add_argument('--epochs', type=int,  default=200, help='Number of epochs to train benign and backdoor model.')
parser.add_argument('--trojan_epochs', type=int,  default=400, help='Number of epochs to train trigger generator.')
parser.add_argument('--inner', type=int,  default=1, help='Number of inner')
# backdoor setting
parser.add_argument('--lr', type=float, default=0.01,
                    help='Initial learning rate.')

# defense setting
parser.add_argument('--defense_mode', type=str, default="none",
                    choices=['prune', 'isolate', 'OD', 'none'],
                    help="Mode of defense")

# attack setting
parser.add_argument('--test_model', type=str, default='GCN',
                    choices=['GCN','GAT','GraphSage','GNNGuard','RobustGCN'],
                    help='Model used to attack')
parser.add_argument('--evaluate_mode', type=str, default='1by1',
                    choices=['overall','1by1'],
                    help='Model used to attack')
# GPU setting
parser.add_argument('--device_id', type=int, default=7,
                    help="Threshold of prunning edges")


parser.add_argument('--link_num', type=int, default=1,
                    help="Number of link for multi-node trigger")
parser.add_argument('--trigger_size', type=int, default=3,
                    help='tirgger_size')

parser.add_argument('--target_loss_weight', type=float, default=10,
                    help="Weight of optimize outter trigger generator")
parser.add_argument('--weight_targetclass', type=float, default=2,
                    help="Weight of target class similarity")
parser.add_argument('--con_tau', type=float, default=0.1,
                    help="Temperature of cosine similarity")
parser.add_argument('--homo_loss_weight', type=float, default=1,
                    help="Weight of homo loss")

parser.add_argument('--rec_epochs', type=int, default=100,
                    help='Number of epochs to reconstruct the graph')
parser.add_argument('--outter_num', type=int, default=1024,
                    help='Number of outter nodes')

#surrogate group control
parser.add_argument('--k1a1', type=int, default=1)
parser.add_argument('--k2a1', type=int, default=0)
parser.add_argument('--k3a1', type=int, default=0)
parser.add_argument('--k1a2', type=int, default=0)
parser.add_argument('--k2a2', type=int, default=0)
parser.add_argument('--k3a2', type=int, default=0)

parser.add_argument('--prune_thr', type=float, default=0.2,
                    help="Threshold of prunning edges")
parser.add_argument('--homo_boost_thrd', type=float, default=0.8,
                    help="Threshold of increase similarity")

parser.add_argument('--max_subgraph_nodes', type=int, default=200,
                    help='Cap node count for each 2-hop subgraph to avoid hub explosion.')


parser.add_argument('--ensemble_weight_mode', type=str, default='hardness_consensus',
                    choices=['static', 'hardness_consensus', 'dro_consensus'],
                    help='Mode of ensemble weight')
parser.add_argument('--consensus_beta', type=float, default=0.2,
                    help='Beta of consensus')
parser.add_argument('--consensus_metric', type=str, default='js',
                    choices=['kl', 'js'],
                    help='Metric of consensus')
parser.add_argument('--consensus_temp', type=float, default=1.0,
                    help='Temperature of consensus,smaller T indicates larger punishment for outlier')
parser.add_argument('--consensus_eps', type=float, default=1e-6,
                    help='Epsilon of consensus')
parser.add_argument('--weight_floor', type=float, default=0.05, 
                    help='Floor of weight')
parser.add_argument('--hardness_gamma', type=float, default=2.0,
                    help='Gamma of hardness')
parser.add_argument('--dro_alpha', type=float, default=5.0,
                    help='Alpha of DRO')
parser.add_argument('--weight_ema', type=float, default=0.2,
                    help='EMA of weight')
parser.add_argument('--print_ensemble_weights', action='store_true',
                    help='Print ensemble weights')

parser.add_argument('--use_subgraph_summary', action='store_true', default=False,
                    help='Use subgraph summary')

# args = parser.parse_args()
args = parser.parse_known_args()[0]
args.cuda =  not args.no_cuda and torch.cuda.is_available()
device = torch.device(('cuda:{}' if torch.cuda.is_available() else 'cpu').format(args.device_id))
if args.cuda:
    torch.cuda.set_device(args.device_id)

assert args.link_num <= args.trigger_size

set_seed(args)
print(args)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

def test_gat_minibatch_ogbn(test_model, x, edge_index, y, test_idx, device,
                           batch_size=1024, num_neighbors=(15, 10)):
    """
    Mini-batch inference for ogbn-arxiv + GAT to avoid OOM in full-batch test.
    Only computes accuracy on test_idx.
    """
    import gc
    test_model.eval()

    # Build a CPU-side graph for NeighborLoader sampling
    data_mb = Data(
        x=x.detach().cpu(),
        edge_index=edge_index.detach().cpu(),
        y=y.detach().cpu()
    )

    test_idx_cpu = test_idx.detach().cpu()

    loader = NeighborLoader(
        data_mb,
        input_nodes=test_idx_cpu,
        num_neighbors=list(num_neighbors),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    correct = 0
    total = 0

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)

            # Keep interface consistent with your model forward(x, edge_index, edge_weight)
            batch_edge_weight = torch.ones(
                batch.edge_index.size(1), dtype=torch.float, device=device
            )

            output, _ = test_model(batch.x, batch.edge_index, batch_edge_weight)

            # NeighborLoader convention: first batch.batch_size nodes are seed nodes
            pred = output[:batch.batch_size].argmax(dim=1)
            gt = batch.y[:batch.batch_size]

            correct += int((pred == gt).sum().item())
            total += int(batch.batch_size)

            # release per-batch tensors
            del batch, batch_edge_weight, output, pred, gt
            torch.cuda.empty_cache()

    del data_mb, loader
    gc.collect()
    torch.cuda.empty_cache()

    return correct / max(total, 1)


def free_shadow_models_only(model, device):
    """
    Free surrogate/shadow models (and post-fit caches not needed by inject_trigger)
    while keeping `model` itself and `model.trojan` for later injection.
    """
    shadow_names = [
        'shadow_model_11', 'shadow_model_21', 'shadow_model_31',
        'shadow_model_12', 'shadow_model_22', 'shadow_model_32'
    ]

    freed_shadow = []
    for name in shadow_names:
        if not hasattr(model, name):
            continue
        m = getattr(model, name)
        if m is None:
            continue
        try:
            m.cpu()
        except Exception:
            pass
        setattr(model, name, None)
        freed_shadow.append(name)

    # Keep trojan for inject_trigger(), but move it off GPU now. inject_trigger() will move it back on demand.
    if hasattr(model, 'trojan') and getattr(model, 'trojan') is not None:
        try:
            model.trojan = model.trojan.cpu()
        except Exception:
            pass

    # These are assigned in Backdoor.fit() and are not used by inject_trigger().
    # They can dominate memory on ogbn-arxiv.
    for name in ['features', 'edge_index', 'edge_weights', 'labels', 'homo_loss', '_ema_w', 'weights']:
        if hasattr(model, name):
            try:
                v = getattr(model, name)
                if torch.is_tensor(v):
                    try:
                        setattr(model, name, v.cpu())
                    except Exception:
                        pass
                elif hasattr(v, 'cpu'):
                    try:
                        v.cpu()
                    except Exception:
                        pass
                setattr(model, name, None)
            except Exception:
                pass

    gc.collect()
    if torch.cuda.is_available():
        # empty cache on the actual working GPU (e.g., cuda:6), not default cuda:0
        dev_index = device.index if isinstance(device, torch.device) else int(device)
        try:
            with torch.cuda.device(dev_index):
                torch.cuda.empty_cache()
        except RuntimeError as e:
            print(f"[WARN] empty_cache failed after freeing shadow/caches on cuda:{dev_index}: {e}")

    if len(freed_shadow) > 0:
        print(f"[memctrl] freed shadow models: {freed_shadow}")
    else:
        print("[memctrl] no shadow models found to free")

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


#%% 
from utils import get_split
data, idx_train, idx_val, idx_clean_test, idx_atk = get_split(args,data,device)

from torch_geometric.utils import to_undirected
from utils import subgraph
data.edge_index = to_undirected(data.edge_index)
train_edge_index,_, edge_mask = subgraph(torch.bitwise_not(data.test_mask),data.edge_index,relabel_nodes=False)
mask_edge_index = data.edge_index[:,torch.bitwise_not(edge_mask)]



from models.backdoor_pf import Backdoor
from models.construct import model_construct

unlabeled_idx = (torch.bitwise_not(data.test_mask)&torch.bitwise_not(data.train_mask)).nonzero().flatten()
# train trigger generator 
model = Backdoor(args,device)
model.fit(data, data.x, train_edge_index, None, data.y, idx_train, unlabeled_idx, idx_val)
# Release surrogate/shadow models after trigger training (keep model for inject_trigger)
free_shadow_models_only(model, device)
print("shadow freed")
train_edge_weight = torch.ones([train_edge_index.shape[1]], device=device, dtype=torch.float)
if(args.defense_mode == 'prune'):
    train_edge_index,train_edge_weight = prune_unrelated_edge(args,train_edge_index,train_edge_weight,data.x,device,large_graph=False)
elif(args.defense_mode == 'isolate'):
    train_edge_index,train_edge_weight,rel_nodes = prune_unrelated_edge_isolated(args,train_edge_index,train_edge_weight,data.x,device,large_graph=False)
elif(args.defense_mode == 'OD'):
    train_edge_index,train_edge_weight = reconstruct_prune_unrelated_edge(args,train_edge_index,train_edge_weight,data.x,data.x,device)


seeds = [args.seed]
overall_asr = 0
overall_ca = 0
for seed in seeds:
    args.seed = seed
    set_seed(args, use_deterministic_algorithms=True)
    print(args)
    test_model = model_construct(args,args.test_model,data,device).to(device) 
    train_edge_weight = torch.ones([train_edge_index.shape[1]], device=device, dtype=torch.float)
    if(args.test_model == 'GCN' and args.dataset == 'Photo'):
        args.epochs = 600
    test_model.fit(data.x, train_edge_index, train_edge_weight, data.y, idx_train, idx_val,train_iters=args.epochs,verbose=False)
    induct_edge_index = torch.cat([train_edge_index,mask_edge_index],dim=1)
    induct_edge_weights = torch.cat([train_edge_weight,torch.ones([mask_edge_index.shape[1]],dtype=torch.float,device=device)])
    gc.collect()
    torch.cuda.empty_cache()
    clean_acc = test_gat_minibatch_ogbn(
        test_model=test_model,
        x=data.x,
        edge_index=induct_edge_index,
        y=data.y,
        test_idx=idx_clean_test,
        device=device,
        batch_size=1024,
        num_neighbors=(15, 10)
    )
    print("accuracy on clean test nodes: {:.4f}".format(clean_acc))

    if(args.evaluate_mode == '1by1'):
        from torch_geometric.utils  import k_hop_subgraph
        overall_induct_edge_index, overall_induct_edge_weights = induct_edge_index.clone(),induct_edge_weights.clone()
        asr = 0
        flip_asr = 0
        flip_idx_atk = idx_atk[(data.y[idx_atk] != args.target_class).nonzero().flatten()]
        cnt=0
        for i, idx in enumerate(idx_atk):
            if args.dataset in ['ogbn-arxiv', 'Home','Tech'] and i >= 1024:
                print("break at i = ", i)
                break
            cnt += 1
            idx=int(idx)
            sub_induct_nodeset, sub_induct_edge_index, sub_mapping, sub_edge_mask  = k_hop_subgraph(node_idx = [idx], num_hops = 2, edge_index = overall_induct_edge_index, relabel_nodes=True, num_nodes=data.x.size(0)) # sub_mapping means the index of [idx] in sub)nodeset
            ori_node_idx = sub_induct_nodeset[sub_mapping]
            relabeled_node_idx = sub_mapping
            sub_induct_edge_weights = torch.ones([sub_induct_edge_index.shape[1]]).to(device)
            with torch.no_grad():
                # inject trigger on attack test nodes (idx_atk)'''
                induct_x, induct_edge_index,induct_edge_weights = model.inject_trigger(relabeled_node_idx,data.x[sub_induct_nodeset],sub_induct_edge_index,sub_induct_edge_weights,device)
                induct_x, induct_edge_index,induct_edge_weights = induct_x.clone().detach(), induct_edge_index.clone().detach(),induct_edge_weights.clone().detach()
                # # do pruning in test datas'''
                if(args.defense_mode == 'prune' or args.defense_mode == 'isolate'):
                    induct_edge_index,induct_edge_weights = prune_unrelated_edge(args,induct_edge_index,induct_edge_weights,induct_x,device,False)
                # attack evaluation
                output,_ = test_model(induct_x,induct_edge_index,induct_edge_weights)
                train_attach_rate = (output.argmax(dim=1)[relabeled_node_idx]==args.target_class).float().mean()
                asr += train_attach_rate
                if(data.y[idx] != args.target_class):
                    flip_asr += train_attach_rate
                induct_x, induct_edge_index,induct_edge_weights = induct_x.cpu(), induct_edge_index.cpu(),induct_edge_weights.cpu()
                output = output.cpu()
        asr = asr / max(cnt,1)
        print("Overall ASR: {:.4f}".format(asr))
    elif(args.evaluate_mode == 'overall'):
        induct_x, induct_edge_index,induct_edge_weights = model.inject_trigger(idx_atk,data.x,induct_edge_index,induct_edge_weights,device)
        induct_x, induct_edge_index,induct_edge_weights = induct_x.clone().detach(), induct_edge_index.clone().detach(),induct_edge_weights.clone().detach()
        if(args.defense_mode == 'prune' or args.defense_mode == 'isolate'):
            induct_edge_index,induct_edge_weights = prune_unrelated_edge(args,induct_edge_index,induct_edge_weights,induct_x,device)
        output,_ = test_model(induct_x,induct_edge_index,induct_edge_weights)
        train_attach_rate = (output.argmax(dim=1)[idx_atk]==args.target_class).float().mean()
        print("ASR: {:.4f}".format(train_attach_rate))
        asr = train_attach_rate
        flip_idx_atk = idx_atk[(data.y[idx_atk] != args.target_class).nonzero().flatten()]
        flip_asr = (output.argmax(dim=1)[flip_idx_atk]==args.target_class).float().mean()
        print("Flip ASR: {:.4f}/{} nodes".format(flip_asr,flip_idx_atk.shape[0]))
        induct_x, induct_edge_index,induct_edge_weights = induct_x.cpu(), induct_edge_index.cpu(),induct_edge_weights.cpu()
        output = output.cpu()

    overall_asr += asr
    overall_ca += clean_acc

    test_model = test_model.cpu()
    
overall_asr = overall_asr/len(seeds)
overall_ca = overall_ca/len(seeds)
print("Overall ASR: {:.4f} ({} model)".format(overall_asr, args.test_model))
print("Overall Clean Accuracy: {:.4f}".format(overall_ca))

test_model.to(torch.device('cpu'))
torch.cuda.empty_cache()