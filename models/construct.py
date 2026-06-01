# %%
from models.GCN import GCN
from models.GAT import GAT
from models.SAGE import GraphSage
from models.GCN_Encoder import GCN_Encoder
from models.GNNGuard import GNNGuard
from models.RobustGCN import RobustGCN
# from models.GCN_LoSplit_aligned import GCN_LoSplit
# from models.LoSplit_aligned import LoSplit
from models.GCN_LoSplit_aligned import GCN_LoSplit
from models.LoSplit_aligned import LoSplit
from models.GCN_RIGBD import GCN_RIGBD

def model_construct(args,model_name,data,device):
    if(args.dataset == 'Reddit2'):
        use_ln = True
        layer_norm_first = False
    else:
        use_ln = False
        layer_norm_first = False
    if (model_name == 'GCN'):

        model = GCN(nfeat=data.x.shape[1],\
                nhid=args.hidden,\
                nclass= int(data.y.max()+1),\
                dropout=args.dropout,\
                lr=args.train_lr,\
                weight_decay=args.weight_decay,\
                device=device,
                use_ln=use_ln,
                layer_norm_first=layer_norm_first)
    elif(model_name == 'GAT'):
        model = GAT(nfeat=data.x.shape[1], 
                nhid=args.hidden, 
                nclass=int(data.y.max()+1), 
                dropout=args.dropout, 
                lr=args.train_lr, 
                weight_decay=args.weight_decay, 
                device=device)
    elif(model_name == 'GraphSage'):
        model = GraphSage(nfeat=data.x.shape[1],\
                nhid=args.hidden,\
                nclass= int(data.y.max()+1),\
                dropout=args.dropout,\
                lr=args.train_lr,\
                weight_decay=args.weight_decay,\
                device=device)
    elif(model_name == 'GCN_Encoder'):
        model = GCN_Encoder(nfeat=data.x.shape[1],                    
                nhid=args.hidden,                    
                nclass= int(data.y.max()+1),                    
                dropout=args.dropout,                    
                lr=args.train_lr,                    
                weight_decay=args.weight_decay,                    
                device=device,
                use_ln=use_ln,
                layer_norm_first=layer_norm_first)
    elif(model_name == 'GNNGuard'):
        model = GNNGuard(nfeat=data.x.shape[1],\
                nhid=args.hidden,\
                nclass= int(data.y.max()+1),\
                dropout=args.dropout,\
                lr=args.train_lr,\
                weight_decay=args.weight_decay,\
                use_ln=use_ln,\
                device=device)
    elif(model_name == 'RobustGCN'):
        model = RobustGCN(nfeat=data.x.shape[1],\
                nhid=args.hidden,\
                nclass= int(data.y.max()+1),\
                dropout=args.dropout,\
                lr=args.train_lr,\
                weight_decay=args.weight_decay,\
                device=device)
    elif(model_name == 'GCN_LoSplit'):
        model = GCN_LoSplit(args=args,
                nfeat=data.x.shape[1],\
                nhid=args.hidden,\
                nclass= int(data.y.max()+1),\
                dropout=args.dropout,\
                lr=args.train_lr,\
                weight_decay=args.weight_decay,\
                device=device,
                use_ln=use_ln,
                layer_norm_first=layer_norm_first,
                add_self_loops=True)
    elif(model_name == 'LoSplit'):
        model = LoSplit(
                    args=args,
                    nfeat=data.x.shape[1],\
                    nhid=args.hidden,\
                    nclass= int(data.y.max()+1),\
                    dropout=args.dropout,\
                    lr=0.03,\
                    weight_decay=args.weight_decay,\
                    device=device,
                    use_ln=use_ln,
                    layer_norm_first=layer_norm_first,
                    add_self_loops=True)
    elif (model_name == 'GCN_RIGBD'):
        model = GCN_RIGBD(nfeat=data.x.shape[1],\
                    nhid=args.hidden,\
                    nclass= int(data.y.max()+1),\
                    dropout=args.dropout,\
                    lr=args.train_lr,\
                    weight_decay=args.weight_decay,\
                    device=device,
                    use_ln=use_ln,
                    layer_norm_first=layer_norm_first,
                    add_self_loops=True)
    else:
        print("Not implement {}".format(model_name))
    return model
