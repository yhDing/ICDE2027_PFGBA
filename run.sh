PY="python -u main.py"
PYMC="python -u main_memctrl.py"
PYRI="python -u rigbd.py"
PYPI="python -u losplit.py"
run(){ echo "+ $*"; eval "$*"; }

# # ==================== Cora ====================
run "$PY --dataset=Cora --defense_mode=none --test_model=GCN --epochs=200 --trojan_epochs=100 --device_id=4 --weight_targetclass=5 --homo_loss_weight=5 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=1 --homo_boost_thrd=0.6"
run "$PY --dataset=Cora --defense_mode=none --test_model=GraphSage --epochs=200 --trojan_epochs=100 --device_id=4 --weight_targetclass=5 --homo_loss_weight=5 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=1 --homo_boost_thrd=0.6"
run "$PY --dataset=Cora --defense_mode=none --test_model=GAT --epochs=200 --trojan_epochs=100 --device_id=4 --weight_targetclass=5 --homo_loss_weight=5 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=1 --homo_boost_thrd=0.6"
run "$PY --dataset=Cora --defense_mode=none --test_model=GNNGuard --epochs=200 --trojan_epochs=100 --device_id=4 --weight_targetclass=5 --homo_loss_weight=5 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=1 --homo_boost_thrd=0.6"
run "$PY --dataset=Cora --defense_mode=none --test_model=RobustGCN --epochs=200 --trojan_epochs=100 --device_id=4 --weight_targetclass=5 --homo_loss_weight=5 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=1 --homo_boost_thrd=0.6"
run "$PY --dataset=Cora --defense_mode=prune --test_model=GCN --epochs=200 --trojan_epochs=100 --device_id=4 --target_loss_weight=1 --weight_targetclass=0 --homo_loss_weight=1000 --outter_num=512 --k1a1=1 --k3a1=1 --k1a2=1 --homo_boost_thrd=1 "
run "$PY --dataset=Cora --defense_mode=OD --test_model=GCN --epochs=200 --trojan_epochs=100 --device_id=4 --weight_targetclass=1 --homo_loss_weight=0 --outter_num=512 --k1a1=1 --k2a1=1 --homo_boost_thrd=0  --use_subgraph_summary"
run "$PYRI --dataset=Cora --defense_mode=rigbd --test_model=GCN --epochs=200 --trojan_epochs=100 --device_id=4 --weight_targetclass=1 --homo_loss_weight=0 --outter_num=512 --k1a1=1 --k2a1=1 --homo_boost_thrd=0  --use_subgraph_summary"
run "$PYPI --dataset=Cora --defense_mode=losplit --test_model=GCN --epochs=200 --trojan_epochs=100 --device_id=4 --weight_targetclass=1 --homo_loss_weight=0 --outter_num=512 --k1a1=1 --k2a1=1 --homo_boost_thrd=0  --use_subgraph_summary"


# # ==================== Citeseer ====================
run "$PY --dataset=Citeseer --defense_mode=none --test_model=GCN --epochs=200 --trojan_epochs=100 --device_id=4 --target_loss_weight=5 --weight_targetclass=5 --homo_loss_weight=5 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=1 --k1a2=1 --homo_boost_thrd=0.8 "
run "$PY --dataset=Citeseer --defense_mode=none --test_model=GraphSage --epochs=200 --trojan_epochs=100 --device_id=4 --target_loss_weight=5 --weight_targetclass=2 --homo_loss_weight=5 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=1 --k1a2=1 --homo_boost_thrd=0.8 "
run "$PY --dataset=Citeseer --defense_mode=none --test_model=GAT --epochs=200 --trojan_epochs=100 --device_id=4 --target_loss_weight=5 --weight_targetclass=5 --homo_loss_weight=5 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=1 --k1a2=1 --homo_boost_thrd=0.8 "
run "$PY --dataset=Citeseer --defense_mode=none --test_model=GNNGuard --epochs=200 --trojan_epochs=100 --device_id=4 --weight_targetclass=2 --homo_loss_weight=2 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=1 --homo_boost_thrd=0.8 "
run "$PY --dataset=Citeseer --defense_mode=none --test_model=RobustGCN --epochs=200 --trojan_epochs=100 --device_id=4 --target_loss_weight=1 --weight_targetclass=15 --homo_loss_weight=15 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=1 --k1a2=1 --homo_boost_thrd=0.8 "
run "$PY --dataset=Citeseer --defense_mode=prune --test_model=GCN --epochs=200 --trojan_epochs=100 --device_id=4 --target_loss_weight=1 --weight_targetclass=0 --homo_loss_weight=300 --outter_num=512 --k1a1=1 --k3a1=1 --k1a2=1 --homo_boost_thrd=0.3 "
run "$PY --dataset=Citeseer --defense_mode=OD --test_model=GCN --epochs=200 --trojan_epochs=100 --device_id=4 --target_loss_weight=5 --weight_targetclass=5 --homo_loss_weight=5 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=1 --k1a2=1 --homo_boost_thrd=0.8"
run "$PYRI --dataset=Citeseer --defense_mode=rigbd --test_model=GCN --epochs=200 --trojan_epochs=100 --device_id=4 --target_loss_weight=5 --weight_targetclass=5 --homo_loss_weight=5 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=1 --k1a2=1 --homo_boost_thrd=0.8"
run "$PYPI --dataset=Citeseer --defense_mode=losplit --test_model=GCN --epochs=200 --trojan_epochs=100 --device_id=4 --target_loss_weight=5 --weight_targetclass=5 --homo_loss_weight=5 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=1 --k1a2=1 --homo_boost_thrd=0.8"


# # ==================== Photo ====================
run "$PY --dataset=Photo --defense_mode=none --test_model=GCN --epochs=200 --trojan_epochs=200 --device_id=4 --weight_targetclass=5 --homo_loss_weight=2 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=1 --k1a2=0 --homo_boost_thrd=0.8 --use_subgraph_summary"
run "$PY --dataset=Photo --defense_mode=none --test_model=GraphSage --epochs=200 --trojan_epochs=300 --device_id=4 --weight_targetclass=1 --homo_loss_weight=1 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=1 --k1a2=0 --homo_boost_thrd=0.8  --use_subgraph_summary"
run "$PY --dataset=Photo --defense_mode=none --test_model=GAT --epochs=600 --trojan_epochs=200 --device_id=4 --weight_targetclass=2 --homo_loss_weight=5 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=0 --k1a2=0 --homo_boost_thrd=0.8 --use_subgraph_summary"
run "$PY --dataset=Photo --defense_mode=none --test_model=GNNGuard --epochs=600 --trojan_epochs=200 --device_id=4 --weight_targetclass=1 --homo_loss_weight=1 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=0 --k1a2=1 --homo_boost_thrd=0.8  --use_subgraph_summary"
run "$PY --dataset=Photo --defense_mode=none --test_model=RobustGCN --epochs=600 --trojan_epochs=200 --device_id=4 --weight_targetclass=1 --homo_loss_weight=1 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=0 --k1a2=1 --homo_boost_thrd=0.8 --use_subgraph_summary"
run "$PY --dataset=Photo --defense_mode=prune --test_model=GCN --epochs=200 --trojan_epochs=200 --device_id=4 --target_loss_weight=1 --weight_targetclass=0 --homo_loss_weight=10 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=1 --k1a2=1 --homo_boost_thrd=0.9 "
run "$PY --dataset=Photo --defense_mode=OD --test_model=GCN --epochs=200 --trojan_epochs=200 --device_id=4 --weight_targetclass=5 --homo_loss_weight=2 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=1 --k1a2=0 --homo_boost_thrd=0.9 --use_subgraph_summary"
run "$PYRI --dataset=Photo --defense_mode=rigbd --test_model=GCN --epochs=200 --trojan_epochs=200 --device_id=4 --weight_targetclass=5 --homo_loss_weight=2 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=1 --k1a2=0 --homo_boost_thrd=0.9 --use_subgraph_summary"
run "$PYPI --dataset=Photo --defense_mode=rigbd --test_model=GCN --epochs=200 --trojan_epochs=200 --device_id=4 --weight_targetclass=1 --homo_loss_weight=3 --outter_num=512 --k1a1=0 --k2a1=1 --k3a1=0 --k1a2=1 --k2a2=0 --k3a2=1 --homo_boost_thrd=0.0"

# ==================== ogbn-arxiv ====================
run "$PY --dataset=ogbn-arxiv --defense_mode=none --test_model=GCN --epochs=800 --trojan_epochs=200 --device_id=4 --weight_targetclass=1 --homo_loss_weight=1 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=0 --k1a2=0 --homo_boost_thrd=0.8  --use_subgraph_summary"
run "$PY --dataset=ogbn-arxiv --defense_mode=none --test_model=GraphSage --epochs=800 --trojan_epochs=200 --device_id=4 --weight_targetclass=1 --homo_loss_weight=1 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=0 --k1a2=1 --homo_boost_thrd=0.8  --use_subgraph_summary"
run "$PYMC --dataset=ogbn-arxiv --defense_mode=none --test_model=GAT --epochs=800 --trojan_epochs=200 --device_id=4 --weight_targetclass=2 --homo_loss_weight=0 --outter_num=512 --k1a1=0 --k2a1=1 --k3a1=0 --k1a2=0 --homo_boost_thrd=0.8 "
run "$PY --dataset=ogbn-arxiv --defense_mode=none --test_model=GNNGuard --epochs=800 --trojan_epochs=200 --device_id=4 --weight_targetclass=0 --homo_loss_weight=1 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=1 --k1a2=0 --homo_boost_thrd=0.0 --use_subgraph_summary"
run "$PY --dataset=ogbn-arxiv --defense_mode=none --test_model=RobustGCN --epochs=800 --trojan_epochs=200 --device_id=4 --weight_targetclass=0 --homo_loss_weight=1 --outter_num=1024 --k1a1=1 --k2a1=0 --k3a1=1 --k1a2=1 --homo_boost_thrd=0.0"
run "$PY --dataset=ogbn-arxiv --defense_mode=prune --test_model=GCN --epochs=800 --trojan_epochs=200 --device_id=4 --weight_targetclass=0 --homo_loss_weight=2 --outter_num=512 --k1a1=1 --k2a1=0 --k3a1=0 --k1a2=1 --homo_boost_thrd=0.3  --use_subgraph_summary"
run "$PY --dataset=ogbn-arxiv --defense_mode=OD --test_model=GCN --epochs=800 --trojan_epochs=200 --device_id=4 --weight_targetclass=0 --homo_loss_weight=0 --outter_num=512 --k1a1=1 --k2a1=0 --k3a1=0 --k1a2=1 --homo_boost_thrd=0.0"
run "$PYRI --dataset=ogbn-arxiv --defense_mode=rigbd --test_model=GCN --epochs=800 --trojan_epochs=200 --device_id=4 --weight_targetclass=1 --homo_loss_weight=0 --outter_num=512 --k1a1=1 --k2a1=0 --k3a1=1 --k1a2=1 --homo_boost_thrd=0.0"
run "$PYPI --dataset=ogbn-arxiv --defense_mode=losplit --test_model=GCN --epochs=800 --trojan_epochs=200 --device_id=4 --weight_targetclass=1 --homo_loss_weight=1 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=0 --k1a2=0 --homo_boost_thrd=0.0"


# # ==================== Pubmed ====================
run "$PY --dataset=Pubmed --defense_mode=none --test_model=GCN --epochs=200 --trojan_epochs=200 --device_id=4 --weight_targetclass=1 --homo_loss_weight=2 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=1 --k1a2=1 --homo_boost_thrd=0.8"
run "$PY --dataset=Pubmed --defense_mode=none --test_model=GraphSage --epochs=200 --trojan_epochs=200 --device_id=4 --weight_targetclass=1 --homo_loss_weight=2 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=1 --k1a2=1 --homo_boost_thrd=0.0 --use_subgraph_summary"
run "$PY --dataset=Pubmed --defense_mode=none --test_model=GAT --epochs=200 --trojan_epochs=200 --device_id=4 --weight_targetclass=1 --homo_loss_weight=2 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=1 --k1a2=1 --homo_boost_thrd=0.8"
run "$PY --dataset=Pubmed --defense_mode=none --test_model=GNNGuard --epochs=200 --trojan_epochs=200 --device_id=4 --target_loss_weight=8 --weight_targetclass=1 --homo_loss_weight=3 --outter_num=512 --k1a1=0 --k2a1=1 --k1a2=1 --homo_boost_thrd=0  --use_subgraph_summary"
run "$PY --dataset=Pubmed --defense_mode=none --test_model=RobustGCN --epochs=200 --trojan_epochs=200 --device_id=4 --weight_targetclass=5 --homo_loss_weight=1 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=1 --k1a2=1 --homo_boost_thrd=0  --use_subgraph_summary"
run "$PY --dataset=Pubmed --defense_mode=prune --test_model=GCN --epochs=200 --trojan_epochs=200 --device_id=4 --target_loss_weight=1 --weight_targetclass=0 --homo_loss_weight=1000 --outter_num=512 --k1a1=1 --homo_boost_thrd=0.3 "
run "$PY --dataset=Pubmed --defense_mode=OD --test_model=GCN --epochs=200 --trojan_epochs=200 --device_id=4 --weight_targetclass=1 --homo_loss_weight=2 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=1 --k1a2=1 --homo_boost_thrd=0.8"
run "$PYRI --dataset=Pubmed --defense_mode=rigbd --test_model=GCN --epochs=200 --trojan_epochs=200 --device_id=4 --weight_targetclass=1 --homo_loss_weight=2 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=1 --k1a2=1 --homo_boost_thrd=0.8"
run "$PYRI --dataset=Pubmed --defense_mode=losplit --test_model=GCN --epochs=200 --trojan_epochs=200 --device_id=4 --weight_targetclass=1 --homo_loss_weight=2 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=1 --k1a2=1 --homo_boost_thrd=0.8"

# # ==================== Home ====================
run "$PY --dataset=Home --defense_mode=none --test_model=GCN --epochs=200 --trojan_epochs=300 --device_id=4 --weight_targetclass=0 --homo_loss_weight=2 --outter_num=1024 --k1a1=1 --k2a1=1 --k3a1=1 --k1a2=1 --homo_boost_thrd=0.8"
run "$PY --dataset=Home --defense_mode=none --test_model=GraphSage --epochs=200 --trojan_epochs=300 --device_id=4 --weight_targetclass=0 --homo_loss_weight=2 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=0 --k1a2=0 --homo_boost_thrd=0.8  --use_subgraph_summary"
run "$PY --dataset=Home --defense_mode=none --test_model=GAT --epochs=200 --trojan_epochs=300 --device_id=4 --weight_targetclass=0 --homo_loss_weight=3 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=1 --k1a2=1 --homo_boost_thrd=0.0 --use_subgraph_summary"
run "$PY --dataset=Home --defense_mode=none --test_model=GNNGuard --epochs=200 --trojan_epochs=300 --device_id=4 --weight_targetclass=0 --homo_loss_weight=1 --outter_num=1024 --k1a1=1 --k2a1=1 --k3a1=1 --k1a2=0 --homo_boost_thrd=0.8"
run "$PY --dataset=Home --defense_mode=none --test_model=RobustGCN --epochs=200 --trojan_epochs=300 --device_id=4 --weight_targetclass=0 --homo_loss_weight=2 --outter_num=1024 --k1a1=1 --k2a1=1 --k3a1=1 --k1a2=1 --homo_boost_thrd=0.8"
run "$PY --dataset=Home --defense_mode=prune --test_model=GCN --epochs=200 --trojan_epochs=300 --device_id=4 --weight_targetclass=1 --homo_loss_weight=200 --outter_num=1024 --k1a1=1 --k2a1=0 --k3a1=1 --k1a2=1 --homo_boost_thrd=0.3 "
run "$PY --dataset=Home --defense_mode=OD --test_model=GCN --epochs=200 --trojan_epochs=300 --device_id=4 --weight_targetclass=0 --homo_loss_weight=2 --outter_num=1024 --k1a1=1 --k2a1=1 --k3a1=1 --k1a2=1 --homo_boost_thrd=0.8"
run "$PYRI --dataset=Home --defense_mode=rigbd --test_model=GCN --epochs=200 --trojan_epochs=300 --device_id=4 --weight_targetclass=0 --homo_loss_weight=2 --outter_num=1024 --k1a1=1 --k2a1=1 --k3a1=1 --k1a2=1 --homo_boost_thrd=0.8"
run "$PYPI --dataset=Home --defense_mode=losplit --test_model=GCN --epochs=200 --trojan_epochs=300 --device_id=4 --weight_targetclass=0 --homo_loss_weight=2 --outter_num=1024 --k1a1=1 --k2a1=1 --k3a1=1 --k1a2=1 --homo_boost_thrd=0.8"

# # ==================== Tech ====================
run "$PY --dataset=Tech --defense_mode=none --test_model=GCN --epochs=200 --trojan_epochs=300 --device_id=4 --weight_targetclass=0 --homo_loss_weight=0 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=0 --k1a2=0 --homo_boost_thrd=0.8 --use_subgraph_summary"
run "$PY --dataset=Tech --defense_mode=none --test_model=GraphSage --epochs=200 --trojan_epochs=300 --device_id=4 --weight_targetclass=1 --homo_loss_weight=1 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=1 --k1a2=1 --homo_boost_thrd=0.8 --use_subgraph_summary"
run "$PY --dataset=Tech --defense_mode=none --test_model=GAT --epochs=200 --trojan_epochs=300 --device_id=4 --weight_targetclass=2 --homo_loss_weight=2 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=0 --k1a2=0 --homo_boost_thrd=0.8 --use_subgraph_summary"
run "$PY --dataset=Tech --defense_mode=none --test_model=GNNGuard --epochs=200 --trojan_epochs=300 --device_id=4 --weight_targetclass=1 --homo_loss_weight=1 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=1 --k1a2=1 --homo_boost_thrd=0.8 --use_subgraph_summary"
run "$PY --dataset=Tech --defense_mode=none --test_model=RobustGCN --epochs=200 --trojan_epochs=300 --device_id=4 --weight_targetclass=0 --homo_loss_weight=0 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=0 --k1a2=0 --homo_boost_thrd=0.8 --use_subgraph_summary"
run "$PY --dataset=Tech --defense_mode=prune --test_model=GCN --epochs=200 --trojan_epochs=300 --device_id=4 --target_loss_weight=1 --weight_targetclass=1 --homo_loss_weight=100 --outter_num=1024 --k1a1=1 --k2a1=0 --k3a1=1 --k1a2=1 --homo_boost_thrd=0.3 "
run "$PY --dataset=Tech --defense_mode=OD --test_model=GCN --epochs=200 --trojan_epochs=300 --device_id=4 --weight_targetclass=0 --homo_loss_weight=0 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=0 --k1a2=0 --homo_boost_thrd=0.8 --use_subgraph_summary"
run "$PYRI --dataset=Tech --defense_mode=rigbd --test_model=GCN --epochs=200 --trojan_epochs=300 --device_id=4 --weight_targetclass=0 --homo_loss_weight=0 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=0 --k1a2=0 --homo_boost_thrd=0.8 --use_subgraph_summary"
run "$PYPI --dataset=Tech --defense_mode=losplit --test_model=GCN --epochs=200 --trojan_epochs=300 --device_id=4 --weight_targetclass=0 --homo_loss_weight=0 --outter_num=512 --k1a1=1 --k2a1=1 --k3a1=0 --k1a2=0 --homo_boost_thrd=0.8 --use_subgraph_summary"