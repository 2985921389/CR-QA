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
