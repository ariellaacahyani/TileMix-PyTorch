# TileMix: Grid-Based Patch Replacement for Spatially Distributed Data Augmentation 

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-1.10+-red.svg)

Official PyTorch implementation of **TileMix**, a regularization strategy that creates spatially distributed augmented samples using a grid-based patch replacement mechanism.

---

## 📊 Experimental Results

TileMix demonstrates superior generalization performance, particularly on fine-grained visual classification tasks. Below are the Top-1 validation errors (%) across various datasets.

### ResNet-18 Performance
| Model | CIFAR-100 | Tiny ImageNet | CUB-200 | Stanford Cars |
|-------|-----------|---------------|---------|---------------|
| Baseline | 37.24 | 48.48 | 27.08 | 23.28 |
| CutOut | 37.59 | 48.59 | 28.64 | 22.41 |
| MixUp | 35.63 | 47.75 | 25.55 | 23.34 |
| CutMix | 33.97 | 43.09 | 27.03 | 17.97 |
| **TileMix (Ours)** | 34.19 | **42.71** | **24.28** | **16.78** |

### ResNet-50 Performance
| Model | CIFAR-100 | Tiny ImageNet | CUB-200 | Stanford Cars |
|-------|-----------|---------------|---------|---------------|
| Baseline | 36.55 | 47.82 | 30.00 | 25.28 |
| CutMix | 31.78 | 41.48 | 30.76 | 28.37 |
| **TileMix (Ours)** | 33.22 | **39.49** | **29.75** | **24.64** |

### Ablation Study: Grid Size (Tiny ImageNet, ResNet-18)
| Grid Size | Top-1 Error (%) |
|-----------|-----------------|
| 2 × 2 | 44.20 |
| 3 × 3 | 43.53 |
| **4 × 4** | **43.35** |
| 8 × 8 | 45.53 |

---

## 📦 Requirements

* Python 3.8+
* PyTorch >= 1.10
* torchvision
* numpy, scipy, Pillow

Install dependencies:
```bash
pip install torch torchvision numpy scipy Pillow
