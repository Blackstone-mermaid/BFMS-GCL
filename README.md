# GCMACL

Global Context Cross-Modal Adaptive Contrastive Learning for Multimodal Sentiment Analysis

---

## Overview

This repository contains a research-oriented implementation of the GCMACL framework for Multimodal Sentiment Analysis using the MSED dataset.

The implementation follows the methodology proposed in the research paper while maintaining a modular architecture suitable for experimentation and future extensions.

---

## Features

- DeBERTa-v3 Text Encoder
- Swin Transformer Image Encoder
- Global Context Cross-Modal Module (GCCM)
- Sentiment Feature Refinement (SFR)
- Adaptive Contrastive Learning (ACL)
- Modular PyTorch implementation
- Automatic checkpoint saving
- Resume training
- TensorBoard logging
- Experiment management
- Reproducible training

---

## Project Structure

GCMACL/

├── configs/

├── datasets/

├── models/

├── losses/

├── trainers/

├── utils/

├── scripts/

├── checkpoints/

├── outputs/

├── logs/

└── notebooks/

---

## Installation

Create a virtual environment

```bash
python -m venv venv
```

Activate environment

Windows

```bash
venv\Scripts\activate
```

Linux

```bash
source venv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## Dataset

Place the MSED dataset inside

```
data/
    MSED/
```

or run

```bash
python scripts/download_dataset.py
```

---

## Training

```bash
python scripts/train.py
```

---

## Resume Training

```bash
python scripts/train.py --resume checkpoints/latest.pt
```

---

## Evaluation

```bash
python scripts/test.py
```

---

## Inference

```bash
python scripts/inference.py
```

---

## Outputs

Training automatically saves

- Best Model
- Latest Checkpoint
- TensorBoard Logs
- Predictions
- Confusion Matrix
- Metrics

---

## Author

Research implementation of GCMACL.