# CR-QA

**No-reference Image Quality Assessment Using Counterfactual Restoration Differences**

## Introduction

CR-QA is a no-reference image quality assessment (NR-IQA) framework
that integrates counterfactual image restoration, restoration-induced
differences and semantic consistency to predict perceptual image
quality without requiring a pristine reference image.

## Model Overview

The CR-QA framework consists of the following main components:

- **Real-ESRGAN**: Counterfactual image restoration.
- **ConvNeXt-Tiny**: Visual feature extraction.
- **ResNet-18**: Restoration-induced difference encoding.
- **CLIP ViT-B/32**: Semantic consistency modeling.
- **Transformer Encoder**: Multi-feature fusion with a learnable quality token.
- **MLP**: Image quality regression.

Further architectural details and experimental settings are
described in the paper.

## Environment

- Python 3.10
- PyTorch >= 2.1.0
- Torchvision >= 0.16.0
- CUDA-compatible GPU (recommended)

### Dependencies

```txt
torch>=2.1.0
torchvision>=0.16.0
timm>=0.9.12
einops>=0.7.0
opencv-python
numpy
scipy
pandas
pyyaml
tqdm
Pillow
```

### Installation

```bash
conda create -n crqa python=3.10
conda activate crqa
pip install -r requirements.txt
```

Additional dependencies for Real-ESRGAN and CLIP:

```bash
pip install open_clip_torch basicsr realesrgan facexlib
```

## Datasets

CR-QA is evaluated on eight publicly available IQA datasets.

| Dataset | Distortion Type | Usage | Download |
|---------|-----------------|-------|----------|
| LIVE | Synthetic | Joint training and evaluation | [Link](https://live.ece.utexas.edu/research/quality/) |
| KADID-10k | Synthetic | Joint training and evaluation | [Link](https://database.mmsp-kn.de/kadid-10k-database.html) |
| KonIQ-10k | Authentic | Joint training and evaluation | [Link](https://database.mmsp-kn.de/koniq-10k-database.html) |
| BID | Authentic | Joint training and evaluation | [Link](https://drive.google.com/drive/folders/1Qmtp-Fo1iiQiyf-9uRUpO-YAAM0mcIey?usp=sharing) |
| CSIQ | Synthetic | Evaluation only | [Link](https://s2.smu.edu/~eclarson/csiq.html) |
| CLIVE | Authentic | Evaluation only | [Link](https://live.ece.utexas.edu/research/ChallengeDB/index.html) |
| TID2013 | Synthetic | Cross-dataset evaluation | [Link](https://qualinet.github.io/databases/image/tampere_image_database_tid2013/) |
| PIPAL | Perceptual restoration and other distortions | Cross-dataset evaluation | [Link](https://github.com/HaomingCai/PIPAL-dataset) |

All datasets are subject to their respective licenses and terms
of use. Please obtain them from their original providers and
cite the corresponding publications.

## Code and Data Availability

This repository provides an overview of the CR-QA framework,
environment configurations and dataset acquisition instructions.

The complete implementation, trained model weights and
image-level prediction results are not publicly available
at this stage.

Third-party datasets are not redistributed in this repository.
