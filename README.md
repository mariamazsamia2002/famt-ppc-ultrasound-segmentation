

# FAMT-PPC: Frequency-Aware Mean Teacher with Probabilistic Prototype Classifier

Semi-supervised multi-organ ultrasound tumor segmentation using a Haar DWT front-end, Attention U-Net backbone, and Probabilistic Prototype Classifier within a Mean Teacher framework.

## Overview

This repository contains the implementation of the **FAMT-PPC** framework for semi-supervised medical image segmentation across multiple ultrasound domains. The method addresses the challenge of limited labeled data in medical imaging by combining:

- **Haar Discrete Wavelet Transform (DWT)** front-end for frequency-aware feature extraction
- **Attention U-Net** backbone with attention gates for spatial feature refinement
- **Probabilistic Prototype Classifier (PPC)** for uncertainty-aware pseudo-label generation
- **Mean Teacher** semi-supervised learning with exponential moving average (EMA)
- **Aligned CutMix** augmentation that correctly handles labeled/unlabeled mixing

## Datasets

The framework is evaluated on three publicly available ultrasound datasets:

| Dataset | Organ | Images | Source |
|---------|-------|--------|--------|
| **BUSI_WHU** | Breast | 927 | [Kaggle](https://www.kaggle.com/datasets/jihad000/newbusi) |
| **MMOTU** | Ovarian | ~1,469 | [Kaggle](https://www.kaggle.com/datasets/orvile/mmotu-ovarian-ultrasound-images-dataset) |
| **TN3K** | Thyroid | ~3,493 | [Kaggle](https://www.kaggle.com/datasets/tjahan/tn3k-thyroid-nodule-region-segmentation-dataset) |

## Training Protocol

- **Mixed-domain split**: All three datasets are pooled with a stratified 80/20 train/test split
- **Semi-supervised**: Only 20% of training images are labeled; the remaining 80% are unlabeled
- **Domain-balanced sampling**: Training batches are equally weighted across domains
- **Post-processing**: Test-time augmentation (4-way flip TTA) and morphological cleanup

## Architecture

```
Input Image
    │
    ├─── Haar DWT ──→ [LL, LH, HL, HH] ──→ Concat ──→ Attention U-Net Encoder
    │                        │
    │                        └─── Frequency Energy ──→ Uncertainty Head
    │
    ├─── Attention U-Net Decoder (with Attention Gates on skip connections)
    │         │
    │         ├─── Segmentation Head (linear classifier)
    │         ├─── Representation Head (mean embeddings)
    │         └─── Uncertainty Head (inverse variance, frequency-conditioned)
    │
    └─── PPC: Bayesian prototype matching ──→ Probabilistic predictions
              │
              └─── Mean Teacher (EMA) ──→ Pseudo-labels + Confidence masks
```

## Key Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| Image size | 256×256 | Input resolution |
| Base channels | 32 | U-Net base channel width |
| Embedding dim | 64 | PPC embedding dimension |
| EMA decay | 0.99 | Teacher update rate |
| Learning rate | 1e-2 | SGD with cosine annealing |
| Batch size | 8 | Per-iteration batch size |
| Epochs | 250 | Maximum training epochs |
| Early stopping | 35 | Patience (epochs) |
| Labeled ratio | 20% | Fraction of labeled training data |

## How to Run

1. **Upload datasets** to Kaggle and add them to the notebook
2. **Update dataset paths** in Cell 1 to match your Kaggle dataset locations
3. **Run all cells** sequentially — the notebook handles preprocessing, training, evaluation, and result archiving
4. **GPU required** — select GPU accelerator in Kaggle Settings

## Requirements

- Python 3.8+
- PyTorch 1.12+
- torchvision
- numpy, PIL, tqdm, scipy, matplotlib

## Authors

- **Mariam Az Samia** — Daffodil International University
- **Tasnim Khan Tithi** — Daffodil International University
- **Dr. Md. Zahid Hasan** (Supervisor) — Daffodil International University

## Citation

```
@misc{famt-ppc-2026,
  title={FAMT-PPC: Frequency-Aware Mean Teacher with Probabilistic Prototype Classifier for Semi-Supervised Multi-Organ Ultrasound Tumor Segmentation},
  author={Mariam Az Samia and Tasnim Khan Tithi and Md. Zahid Hasan},
  year={2026},
  url={https://github.com/mariamazsamia2002/famt-ppc-ultrasound-segmentation}
}
```

