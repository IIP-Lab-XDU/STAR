# STAR: Incremental Predictive Quantization for Style-conditioned Test-time Adaptive Refinement

[![Pytorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?e=1&logo=PyTorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> This is the official PyTorch implementation for the paper **"STAR: Style-conditioned Test-time Adaptive Refinement"**.

## 📖 Introduction
STAR is a plug-and-play, test-time refinement framework that enhances existing artistic style transfer pipelines using an expandable target-domain style memory, achieving high-fidelity and scalable stylization without modifying the frozen base generator.

## 🚀 News & Updates
- **[2026.05]** The official codebase of STAR is released!

## 🛠️ Installation

### 1. Clone the repository
```bash
git clone https://github.com/IIP-Lab-XDU/STAR.git
cd STAR
````

### 2. Environment Setup

We provide an `environment.yaml` file for easy reproduction. We recommend using Conda:

```bash
conda env create -f environment.yaml
conda activate STAR
```

## 📂 Datasets

### Face Style Transfer Datasets

Our face stylization experiments are conducted on the following publicly available datasets:

* **MetFaces**
  [https://github.com/NVlabs/metfaces-dataset](https://github.com/NVlabs/metfaces-dataset)

* **APDrawing**
  [https://github.com/yiranran/APDrawingGAN2](https://github.com/yiranran/APDrawingGAN2)

* **FS2K**
  [https://github.com/DengPingFan/FS2K](https://github.com/DengPingFan/FS2K)

### Scene Style Transfer Datasets

For scene stylization, the artistic style images are collected from **WikiArt**:

* **WikiArt**
  [https://www.wikiart.org/](https://www.wikiart.org/)

## 🏋️ Training

You can start training the STAR model by running the provided shell script. Configuration details can be modified in the `configs/` directory.

```bash
bash train.sh
```

## 🧪 Testing & Evaluation

To test the model with test-time adaptive refinement:

```bash
# Use the full checkpoint saved immediately after training the requested style.
python style_export.py logs/run/checkpoints/last.ckpt sketch sketch.pt
bash test.sh sketch.pt sketch
```

```
```

The export reads a trusted full checkpoint once and copies only the final
1024 codebook rows plus inference layers including LoRA. The default base
size is 1024. For a different initial size use --base-size. The style name
labels the export, it does not select rows. Use the corresponding stage
checkpoint for each style. Adapter-only files are insufficient. Set the
input list in configs/STAR.yaml. Match the LoRA rank and alpha in test.sh
to training. Inference never loads the original cumulative checkpoint.
