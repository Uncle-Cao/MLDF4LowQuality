# QADM-Net: Quality-Aware Dynamic Multi-modal Network

PyTorch implementation of QADM-Net framework for reliable multi-modal classification.

## Project Structure

```
QADM-Net/
├── README.md
├── requirements.txt
├── config.py                 # Configuration settings
├── train.py                 # Main training script
├── test.py                  # Testing and evaluation script
├── models/
│   ├── __init__.py
│   ├── qadm_net.py         # Main QADM-Net model
│   ├── nfce.py             # Noise-free Confidence Estimation module
│   ├── gcnd.py             # Global Confidence Normalized Depth module
│   ├── lgp.py              # Layer-wise Greedy Parameters module
│   └── network_blocks.py    # Network building blocks
├── data/
│   ├── __init__.py
│   ├── dataset.py          # Multi-modal dataset loader
│   └── preprocessing.py    # Data preprocessing utilities
├── utils/
│   ├── __init__.py
│   ├── metrics.py          # Evaluation metrics
│   ├── losses.py           # Loss functions
│   └── visualization.py    # Visualization tools
└── experiments/
    └── logs/               # Training logs and checkpoints
```

## Features

- **NFCE Module**: Noise-free prototype-based quality estimation at both modality and feature levels
- **GCND Module**: Global normalization for dynamic depth assignment
- **LGP Module**: LSTM-based layer-wise parameter prediction for quality-aware feature enhancement
- **Dynamic Architecture**: Sample-adaptive network depth and parameters
- **Multi-modal Support**: Handles multiple input modalities with different quality levels

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Training

```bash
python train.py --dataset [dataset_name] --epochs 100 --batch_size 32
```

### Testing

```bash
python test.py --checkpoint [path_to_checkpoint] --dataset [dataset_name]
```

## Key Components

1. **Noise-free Prototype Confidence Estimation (NFCE)**: Pre-optimizes noise-free prototypes and provides quality assessment
2. **Global Confidence Normalized Depth (GCND)**: Maps quality scores to dynamic network depths
3. **Layer-wise Greedy Parameters (LGP)**: Predicts optimal parameters for each network layer

## Requirements

- Python 3.8+
- PyTorch 1.9+
- NumPy
- scikit-learn
- tqdm