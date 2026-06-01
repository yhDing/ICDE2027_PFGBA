# PFGBA

Official implementation of **No Poisoning, Still Effective: Exploring Backdoor Manipulation on GNNs Trained on Clean Data**.

---

## 1. Overview

* `./models`: This directory contains and defense model of PFGBA and models used in experiments.
* `./data`: This directory contains the original and processed data.
* `./selected`: This directory stores coreset selected by gradient matching.
* `./coreset.py`: Algorithm for coreset selection.
* `./install.sh`: Environment installation script.
* `./main.py`: The program to run our attack.
* `./run.sh`: Shell script to reproduce the major experimental results.

The major experiments can be reproduced with:

```shell
bash run.sh
```

---



## 2. Requirements

The project is developed with PyTorch and PyG.  

The versions recorded in `install.sh`.

```bash
torch==2.2.1
torchvision==0.17.1
torchaudio==2.2.1
pytorch-cuda=11.8
torch-geometric==2.7.0
torch-scatter==2.1.2 
torch-sparse==0.6.18 
torch-cluster==1.6.3 
torch-spline-conv==1.2.2
scikit-learn==1.8.0
scikit-learn-extra==0.3.0
```

## 3. Data Availability

We use P-Home and P-Tech released by the published work **"ZeroG: Investigating Cross-dataset Zero-shot Transferability in Graphs"**.

Download link (publicly available):
\- https://drive.google.com/drive/folders/1kifRUaZ9JzcjByj47FeANfXEeEZd4sJk

