# ProGMLP: A Progressive Framework for GNN-to-MLP Knowledge Distillation with Efficient Trade-offs

![AAAI 2026](https://img.shields.io/badge/AAAI-2026-blue?style=for-the-badge) 
![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white) 
![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54) 
![Graph Neural Networks](https://img.shields.io/badge/Graph_Neural_Networks-GNN-4ECF4F?style=for-the-badge) 
![License](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)

This repository contains the official implementation of ProGMLP, a novel framework designed to provide flexible and on-demand trade-offs between inference cost and accuracy in GNN-to-MLP knowledge distillation.

## 🌟 Overview

ProGMLP addresses a critical limitation in existing GNN-to-MLP (G2M) methods: their inability to flexibly adjust inference cost and accuracy dynamically. Traditional approaches result in static models that cannot adapt to the varying demands of different application scenarios. ProGMLP enables on-demand inference by providing a spectrum of operating points along the accuracy-latency curve, allowing it to satisfy diverse requirements such as low-latency inference for edge devices or high-accuracy predictions on servers.

### 🚀 Key Contributions

- **ProGMLP**: The first framework to address flexible trade-offs between accuracy and inference cost in the G2M paradigm, allowing dynamic runtime adjustments based on application needs.
- **Novel Design**: Features Progressive Training Structure (PTS), Progressive Knowledge Distillation (PKD), and Progressive Mixup Augmentation (PMA) to refine each student model for improved task performance.
- **Comprehensive Evaluation**: Validated on eight real-world graph datasets, demonstrating high accuracy while enabling flexible control over inference costs.

### ⚙️ Methodology

ProGMLP employs a progressive training structure where multiple MLP students are trained in sequence, each building on the previous one. The framework incorporates:

1. **Progressive Training Structure (PTS)**: A sequence of student MLPs, each initialized with the parameters of the previously trained model, allowing knowledge to be gradually refined.
2. **Progressive Knowledge Distillation (PKD)**: A combination of cross-entropy loss and KL divergence that allows each student model to refine its predictions based on both true labels and the predictions of the previous model.
3. **Progressive Mixup Augmentation (PMA)**: A data augmentation technique that generates progressively harder mixed samples to enhance generalization and push models to learn more complex patterns.

## 📦 Dependencies

The code is implemented using PyTorch and PyTorch Geometric. Install the required dependencies using:

```bash
pip install -r requirements.txt
```

The main dependencies are:

- torch==2.0.1+cu118
- torch-geometric==2.3.1
- ogb==1.3.6

## 🚀 Usage

To run ProGMLP, use the main.py script with the following arguments:

```bash
python main.py --dataset cora --teacher GCN --student_number 3 --runs 10
```

#### Key Arguments:

- `--dataset`: Dataset name (default: 'cora', options: 'cora', 'citeseer', 'pubmed', 'coauthor', 'physics', 'photo', 'computers', 'ogbn-arxiv', 'ogbn-products')
- `--teacher`: Teacher model type (default: 'GCN', options: 'GCN', 'GAT', 'SAGE')
- `--student`: Student model type (default: 'ProGMLP')
- `--student_number`: Number of student models in the progressive sequence (default: 3)
- `--runs`: Number of experiment runs (default: 10)
- `--training_mode`: Training mode ('T' for teacher only, 'S' for student only, 'T+S' for both)
- `--alpha`: Weighting factor balancing distillation loss and cross-entropy loss (default: 0.5)
- `--beta`: Factor increasing loss weight for later models in sequence (default: 0.8)
- `--conf_tau`: Confidence threshold for student models (default: 0.9)
- `--device_id`: GPU device ID (default: 0)

### 📝 Example Commands

Train on Cora dataset with a GCN teacher and 5 progressive student models:

```bash
python main.py --dataset cora --teacher GCN --student_number 5 --training_mode T+S
```

Train student models only (assuming teacher models are pre-trained):

```bash
python main.py --dataset cora --teacher GCN --student_number 3 --training_mode S
```


## 📊 Experiments

The framework was evaluated on eight real-world graph datasets:
- **Citation networks**: Cora, Citeseer, Pubmed
- **Co-authorship networks**: Coauthor CS, Coauthor Physics
- **E-commerce networks**: Amazon Photo, Amazon Computers
- **Large-scale networks**: OGBN-arxiv, OGBN-products


## 📁 File Structure

```
ProGMLP/
├── main.py                 # Main execution script
├── config.py              # Configuration and argument parsing
├── models.py              # Model definitions (teacher and student)
├── teacher_trainer.py     # Training code for teacher models
├── student_trainer.py     # Training code for student models (ProGMLP)
├── graph.py               # Graph data loading and processing
├── utils.py               # Utility functions
├── param.json             # Hyperparameter configurations
├── requirements.txt       # Dependencies
└── README.md              # This file
```

## 📝 Citation

If you find this work useful in your research, please cite:

```
@article{lu2025progmlp,
  title={ProGMLP: A Progressive Framework for GNN-to-MLP Knowledge Distillation with Efficient Trade-offs},
  author={Lu, Weigang and Guan, Ziyu and Zhao, Wei and Yang, Yaming and Sun, Yujie and Liang, Zheng and Zhan, Yibing and Tao, Dapeng},
  journal={arXiv preprint arXiv:2507.19031},
  year={2025}
}
```

## 🏆 License

This project is licensed under the MIT License.

## 🙏 Acknowledgments

This research was supported by the Department of Civil and Environmental Engineering at The Hong Kong University of Science and Technology, School of Computer Science and Technology at Xidian University, JD Explore Academy, and School of Information Science and Engineering at Yunnan University.