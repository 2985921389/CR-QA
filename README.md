# CR-QA

**No-reference Image Quality Assessment Using Counterfactual Restoration Differences**

## Introduction

CR-QA is a no-reference image quality assessment (NR-IQA)
framework based on counterfactual image restoration and
multi-feature fusion.

The proposed framework utilizes a pretrained image restoration
model to generate a counterfactual view of the distorted image.
By jointly analyzing the original image, restored image,
restoration-induced differences and semantic consistency,
CR-QA predicts perceptual image quality without requiring
a pristine reference image.

## Model Architecture

The proposed CR-QA framework consists of five main components.

### 1. Counterfactual Image Restoration

A pretrained Real-ESRGAN model is employed to generate a
restored image from the distorted input.

The restoration model remains frozen during quality assessment
training and provides an auxiliary view for perceptual quality
prediction.

### 2. Visual Feature Extraction

ConvNeXt-Tiny is used to extract visual features from both
the original distorted image and its restored counterpart.

The extracted features are projected into a common embedding
space for subsequent feature fusion.

### 3. Difference Feature Encoding

The absolute pixel-wise difference between the original
and restored images is computed to capture restoration-induced
changes.

A ResNet-18-based difference encoder extracts spatial features
from the difference map, providing complementary information
about image distortions.

### 4. CLIP-based Semantic Consistency

A frozen CLIP ViT-B/32 model is employed to measure the
semantic consistency between image representations and
quality-related textual prompts.

The semantic branch considers three complementary signals:

- Original image-text similarity
- Restored image-text similarity
- Signed similarity difference

These signals are projected into a semantic feature token
through a trainable projection layer.

### 5. Transformer-based Feature Fusion

A learnable quality token is introduced to aggregate
multi-source visual and semantic features through a
Transformer encoder.

The input sequence consists of five tokens:

- Learnable quality token
- Original image feature token
- Restored image feature token
- Difference feature token
- Semantic consistency token

The final quality token is passed through an MLP regression
head to predict a scalar image quality score.

### Model Configuration

| Component | Configuration |
|-----------|---------------|
| Restoration model | Real-ESRGAN |
| Visual backbone | ConvNeXt-Tiny |
| Difference encoder | ResNet-18 |
| Vision-language model | CLIP ViT-B/32 |
| Fusion module | Transformer Encoder |
| Embedding dimension | 512 |
| Transformer layers | 4 |
| Attention heads | 8 |
| Feed-forward dimension | 2048 |
| Dropout | 0.1 |
| Input resolution | 224 × 224 |
| Regression head | MLP |
| Output | Image quality score |

## Environment

The implementation is based on Python 3.10 and PyTorch.

### Requirements

- Python 3.10
- PyTorch >= 2.1.0
- Torchvision >= 0.16.0
- CUDA-compatible GPU (recommended)

### Dependencies

The main Python dependencies are listed below.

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

Create a Python 3.10 environment using Conda.

```bash
conda create -n crqa python=3.10
conda activate crqa
```

Install the required dependencies.

```bash
pip install -r requirements.txt
```

Additional dependencies are required for the Real-ESRGAN
restoration module and the CLIP semantic consistency branch.

```bash
pip install open_clip_torch basicsr realesrgan facexlib
```

Please ensure that the installed PyTorch, Torchvision and
CUDA versions are compatible with your local environment.

## Code and Data Availability

This repository provides selected implementation components
of the CR-QA framework, model architecture descriptions,
environment configurations and dataset acquisition instructions.

The original benchmark datasets are maintained by their
respective providers and are subject to their original
licensing terms.

The complete experimental pipeline, trained model weights
and image-level prediction results are not publicly released
at this stage.



## Datasets

The proposed CR-QA framework is evaluated on eight publicly
available image quality assessment (IQA) datasets.

### Dataset acquisition

Please obtain the datasets from their respective providers
using the links below.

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

### Dataset usage

CR-QA is jointly trained on LIVE, KADID-10k, KonIQ-10k
and BID. Each of these four datasets is divided into
training, validation and test subsets using an
80%/10%/10% split.

CSIQ and CLIVE are used exclusively for evaluation.

TID2013 and PIPAL are used for cross-dataset evaluation
without target-specific training or hyperparameter tuning.

For PIPAL, the official training partition is used solely
for evaluation because its subjective quality scores
are publicly available.

### Copyright and licensing

All datasets remain the property of their respective
owners and are subject to their original licenses and
terms of use.

This repository does not redistribute third-party
dataset images. Users should obtain the datasets directly
from their respective providers and cite the original
publications when using them.
