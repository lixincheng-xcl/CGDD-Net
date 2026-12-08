# CGDD-Net: Context-Guided Dynamic Detail Modeling for Retinal Vessel Segmentation

<p align="center">
  <a href="assets/challenge.pdf"><img src="assets/challenge.png" width="760" alt="Fundus crops and manual tracings show branching, changes in vessel width and faint vessels. The diagram shows how three decoder stages receive detail guidance."></a>
</p>

<p align="center">
  <a href="https://github.com/lixincheng-xcl"><strong>Xincheng Li</strong></a><sup>1</sup> ·
  <strong>Xiaoqi Sheng</strong><sup>2</sup> ·
  <a href="https://github.com/zhangxinyu-xyz"><strong>Xinyu Zhang</strong></a><sup>1</sup><br>
  <sup>1</sup> School of Computer Science, The University of Auckland<br>
  <sup>2</sup> School of Future Technology, South China University of Technology
</p>
<p align="center">
  <a href="https://arxiv.org/abs/2610.05078"><img src="https://img.shields.io/badge/arXiv-2610.05078-b31b1b" alt="Read the arXiv preprint"></a>
  <a href="https://github.com/lixincheng-xcl/CGDD-Net/actions/workflows/ci.yml"><img src="https://github.com/lixincheng-xcl/CGDD-Net/actions/workflows/ci.yml/badge.svg?branch=main" alt="CPU checks on main"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue" alt="Apache 2.0 license"></a>
</p>
<p align="center">
  <a href="README_zh.md">简体中文</a> · <a href="#results">Results</a> · <a href="#quick-start">Quick start</a> · <a href="docs/figures.md">Figure gallery</a> · <a href="#citation">Citation</a>
</p>

## News

- **9 December 2026** — The figure gallery includes the network diagrams and a ten-method comparison on DRIVE. Each links to its original PDF.
- **4 October 2026** — The CGDD-Net preprint appeared on arXiv. [Read the paper](https://arxiv.org/abs/2610.05078)

## Abstract

Small retinal vessels can fade into the background or change width over a few pixels. CGDD-Net learns where to sample around a vessel and which receptive field to use at each location. It combines features from three encoder resolutions into a single eight-channel detail map. Three decoder stages project this map independently as they reconstruct the vessel mask. The full model has **1,956,802 trainable parameters**.

[![CGDD-Net architecture. Three encoder features feed a shared detail map, which connects to decoder stages D3, D2 and D1.](assets/architecture.png)](assets/architecture.pdf)

| Module | Role |
| --- | --- |
| [CSDE](assets/csde.pdf) · Context-Guided Scale-Adaptive Deformable Encoding | Combines fixed-grid convolution with attention at learned sampling locations. |
| [SAMG](assets/samg.pdf) · Spatially Adaptive Multi-Kernel Gating | Weights 1×1, 3×3, 5×5 and 7×7 filters independently at each location. |
| [DCDF](assets/dcdf.pdf) · Dynamic Cross-Scale Detail Fusion | Aligns features from E2, E3 and E4 at the E3 resolution and fuses them into the shared detail map. |

[Architecture and PyTorch API](docs/architecture.md)

## Results

The reported in-domain scores are means over test images. F1, sensitivity, specificity and accuracy use a vessel threshold of 0.5 inside the field of view. ROC AUC uses the vessel probabilities. [Dataset-level records](results/paper_results.csv) · [Metric definitions](docs/results.md)

| Dataset | F1 | ROC AUC | Sensitivity | Specificity | Accuracy |
| :--- | ---: | ---: | ---: | ---: | ---: |
| DRIVE | 0.8323 | 0.9824 | 0.8421 | 0.9768 | 0.9704 |
| CHASE_DB1 | 0.8102 | 0.9938 | 0.8600 | 0.9815 | 0.9752 |
| STARE | 0.8510 | 0.9895 | 0.8661 | 0.9812 | 0.9775 |
| HRF | 0.8157 | 0.9874 | 0.8362 | 0.9823 | 0.9711 |

[![Ten methods on one DRIVE image, with two enlarged vessel regions for each prediction. CGDD-Net is at bottom right.](assets/qualitative_drive.png)](assets/qualitative_drive.pdf)

**One image from DRIVE.** Green marks correctly detected vessel pixels, red marks missed vessels and yellow marks false positives. The printed scores describe this image. The two magnified regions show how predictions differ near branches.

In the cumulative ablation, giving D2 and D1 direct access to the detail map alongside D3 raised F1 by **0.43, 1.11, 0.61 and 0.51 percentage points** on DRIVE, CHASE_DB1, STARE and HRF, respectively. Across the twelve source-only transfers, F1 fell by **1.85–14.29 points** relative to training on the target dataset. [Ablation results](results/paper_ablation.csv) · [Transfer matrix](assets/transfer_f1.png) · [All comparisons](results/paper_comparisons.csv)

## Quick start

### 1. Install and check the environment

Use Python 3.10+ and PyTorch 2.2+. The smoke test runs a short training, checkpoint resume and evaluation on synthetic images using the CPU.

```bash
git clone https://github.com/lixincheng-xcl/CGDD-Net.git
cd CGDD-Net
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python scripts/smoke_test.py
```

### 2. Prepare HRF

On the **High-Resolution Fundus (HRF) Image Database** page, choose “Download the whole dataset” under *Segmentation Dataset*. Extract `all.zip` to the directory shown below. Its 45 cases already use the filenames expected by the loader. [HRF dataset](https://www5.cs.fau.de/research/data/fundus-images/) · [All supported datasets](docs/data_protocol.md)

```bash
python -m zipfile -e ~/Downloads/all.zip ../datasets/HRF
```

```text
../datasets/HRF/
├── images/     01_h.jpg, …
├── manual1/    01_h.tif, …
└── mask/       01_h_mask.tif, …
```

Generate a new split stratified by the three HRF groups. This example uses 27 training, 9 validation and 9 test images. The reported HRF benchmark used a 25/20 train/test split.

```bash
python scripts/prepare_data.py generate --dataset HRF --strategy holdout \
  --data-root ../datasets --output splits/new_hrf --ratios 0.6 0.2 0.2 --seed 42
python scripts/prepare_data.py validate --data-root ../datasets \
  --train splits/new_hrf/train.json --val splits/new_hrf/val.json --test splits/new_hrf/test.json
```

### 3. Train and evaluate

Train with the reference configuration, then evaluate the best validation checkpoint. Dataset-specific pretrained weights have not been released. [Reference configuration](configs/default.json)

```bash
python train.py --config configs/default.json --data-root ../datasets \
  --train-manifest splits/new_hrf/train.json --val-manifest splits/new_hrf/val.json \
  --output runs/hrf

python evaluate.py --checkpoint runs/hrf/best.pt --manifest splits/new_hrf/test.json \
  --data-root ../datasets --output runs/hrf/test
```

Inference averages probabilities from overlapping 64×64 patches with stride 16. The evaluation directory contains `predictions/` (probability maps and binary masks), `per_image.csv` and `summary.json`.

## Acknowledgements and license

The training and evaluation workflow builds on VesselSeg-Pytorch. The software is released under Apache 2.0. Fundus images and manual vessel annotations retain their dataset-specific terms. [VesselSeg-Pytorch](https://github.com/lee-zq/VesselSeg-Pytorch) · [License](LICENSE) · [Dataset and figure credits](NOTICE)

## Citation

```bibtex
@misc{li2026cgddnet,
  title         = {{CGDD-Net}: Context-Guided Dynamic Detail Modeling for Retinal Vessel Segmentation},
  author        = {Xincheng Li and Xiaoqi Sheng and Xinyu Zhang},
  year          = {2026},
  eprint        = {2610.05078},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2610.05078}
}
```
