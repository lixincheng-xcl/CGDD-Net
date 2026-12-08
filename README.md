# CGDD-Net: Context-Guided Dynamic Detail Modeling for Retinal Vessel Segmentation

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
  <a href="README_zh.md">简体中文</a> · <a href="#author-contributions">Author contributions</a> · <a href="#research-contributions">Method</a> · <a href="#results">Results</a> · <a href="#quick-start">Quick start</a> · <a href="docs/figures.md">Figure gallery</a> · <a href="#citation">Citation</a>
</p>

## Author contributions

**Xincheng Li (first author)** conceived CGDD-Net. For his University of Auckland dissertation, he independently designed and implemented the network, conducted the experiments and analysed the results. For the joint preprint, he also curated the data, validated the method, prepared the figures and wrote the first draft.

**Xiaoqi Sheng** supervised the research reported in the preprint and contributed to methodology and validation. **Xinyu Zhang**, Li’s dissertation supervisor, contributed to the preprint’s investigation, validation and formal analysis. All three authors reviewed and revised the manuscript. Sheng and Zhang are the corresponding authors. [Published CRediT statement](https://arxiv.org/html/2610.05078v1#Sx1)

## Abstract

At a retinal vessel junction, a thick trunk and a faint side branch can lie just a few pixels apart. CGDD-Net asks how a decoder can retain the evidence for both as it restores image resolution. The network learns where to sample and which spatial scales to combine, then delivers the resulting detail map directly to three decoder stages. The full model has **1,956,802 trainable parameters**. [Preprint](https://arxiv.org/abs/2610.05078)

<p align="center">
  <a href="assets/challenge.pdf"><img src="assets/challenge.png" width="760" alt="Fundus crops and manual tracings show branching, changes in vessel width and faint vessels. The diagram shows how three decoder stages receive detail guidance."></a>
</p>

## Research contributions

**1. Select vessel features by geometry and scale.** Context-Guided Scale-Adaptive Deformable Encoding (CSDE) combines a fixed convolution grid with attention at learned offsets, so a feature can draw on neighbouring pixels along a bend or fork. Spatially Adaptive Multi-Kernel Gating (SAMG) then assigns weights to its 1×1, 3×3, 5×5 and 7×7 branches at each location. [CSDE diagram](assets/csde.pdf) · [SAMG diagram](assets/samg.pdf) · [Encoder and gates in PyTorch](cgddnet/model.py#L113)

**2. Build one detail map and reuse it at three resolutions.** Dynamic Cross-Scale Detail Fusion (DCDF) aligns the gated E2, E3 and E4 features at quarter resolution and fuses them into eight channels. D3, D2 and D1 each learn their own projection of that same map for quarter-, half- and full-resolution reconstruction. The decoder also retains a deep E4 skip for context and a shallow E1 skip for localization. [DCDF diagram](assets/dcdf.pdf) · [Fusion and decoder implementation](cgddnet/model.py#L189)

[![CGDD-Net architecture. Three encoder features feed a shared detail map, which connects to decoder stages D3, D2 and D1.](assets/architecture.png)](assets/architecture.pdf)

**3. Test where the decoder needs direct access to detail.** The central ablation keeps the encoder and the construction of the detail map fixed. One configuration sends the map only to D3. The next also supplies D2 and D1, adding 560 trainable parameters in the released implementation. This comparison measures the combined effect of the extra paths, projections and fusion inputs. Separate source-only transfer experiments test how well a model trained on one collection performs on each of the other three. [Ablation configurations](docs/architecture.md#cumulative-ablations) · [Experimental results](#results)

## Results

### In-domain retinal vessel segmentation

The reported in-domain scores are means over test images. F1, sensitivity, specificity and accuracy use a vessel threshold of 0.5 inside the field of view. ROC AUC uses the vessel probabilities. [Dataset-level records](results/paper_results.csv) · [Metric definitions](docs/results.md)

| Dataset | F1 | ROC AUC | Sensitivity | Specificity | Accuracy |
| :--- | ---: | ---: | ---: | ---: | ---: |
| DRIVE | 0.8323 | 0.9824 | 0.8421 | 0.9768 | 0.9704 |
| CHASE_DB1 | 0.8102 | 0.9938 | 0.8600 | 0.9815 | 0.9752 |
| STARE | 0.8510 | 0.9895 | 0.8661 | 0.9812 | 0.9775 |
| HRF | 0.8157 | 0.9874 | 0.8362 | 0.9823 | 0.9711 |

In the four tables comparing CGDD-Net with 13 published methods, it had the highest reported F1 on DRIVE, STARE and HRF. On CHASE_DB1 it ranked third (0.8102), behind DSAE-Net (0.8146) and AttUKAN (0.8134). The source studies used their own evaluation protocols. [Comparison tables and sources](results/paper_comparisons.csv)

[![Ten methods on one DRIVE image, with two enlarged vessel regions for each prediction. CGDD-Net is at bottom right.](assets/qualitative_drive.png)](assets/qualitative_drive.pdf)

**One image from DRIVE.** Green marks correctly detected vessel pixels, red marks missed vessels and yellow marks false positives. The printed scores describe this image. The two magnified regions show how predictions differ near branches.

### Which decoder stages benefit from direct detail guidance?

The table gives F1 at each step of the cumulative ablation. Comparing the fourth and fifth rows, direct guidance at D2 and D1 increased F1 by **0.43, 1.11, 0.61 and 0.51 percentage points** on DRIVE, CHASE_DB1, STARE and HRF, respectively. [Full ablation records](results/paper_ablation.csv)

| Cumulative configuration | DRIVE | CHASE_DB1 | STARE | HRF |
| :--- | ---: | ---: | ---: | ---: |
| Convolutional baseline | 0.8075 | 0.8041 | 0.8161 | 0.7755 |
| CSDE encoder | 0.8139 | 0.8059 | 0.8271 | 0.7862 |
| SAMG at E3, guidance to D3 | 0.8201 | 0.8063 | 0.8373 | 0.7945 |
| DCDF across E2–E4, guidance to D3 | 0.8258 | 0.8086 | 0.8363 | 0.7972 |
| Extend guidance to D2 and D1 | 0.8301 | **0.8197** | 0.8424 | 0.8023 |
| Retain the E4 and E1 direct skips | 0.8314 | 0.8138 | 0.8507 | 0.8105 |
| Full model with criss-cross attention at D3 | **0.8323** | 0.8102 | **0.8510** | **0.8157** |

Bold marks the highest F1 in each column. On CHASE_DB1, F1 peaked at **0.8197** when all three stages first received guidance. The final two changes increased sensitivity from 0.8532 to 0.8600 and reduced F1 to 0.8102. The reported gains are image-level averages. Their variability across training seeds and their distribution across vessel widths remain open questions.

### How well does the model transfer to a new dataset?

Each source-trained model kept its weights, preprocessing and threshold of 0.5 for all three target datasets. Entries are F1 **as a percentage**. Each bold diagonal value gives the target-trained reference on the same test images. [Transfer scores and differences](results/paper_transfer.csv) · [Selected-image comparisons](results/paper_transfer_cases.csv)

| Train ↓ / Test → | DRIVE | CHASE_DB1 | STARE | HRF |
| :--- | ---: | ---: | ---: | ---: |
| DRIVE | **83.23** | 71.44 | 82.49 | 77.61 |
| CHASE_DB1 | 68.94 | **81.02** | 76.61 | 79.06 |
| STARE | 78.35 | 72.08 | **85.10** | 78.58 |
| HRF | 79.96 | 74.28 | 83.25 | **81.57** |

The smallest loss was **1.85 percentage points** from HRF to STARE (83.25% versus 85.10% in-domain). The largest was **14.29 points** from CHASE_DB1 to DRIVE, where sensitivity fell from 84.21% to 55.39%.

### Further experiments

- **Detection at the operating threshold.** At 0.5, CGDD-Net detected 83.62–86.61% of vessel pixels on average across images in each dataset. The corresponding false-positive rates ranged from 1.77% to 2.32%. The repository also records reported ROC and precision–recall areas for eight methods on the four datasets. [Reported areas](results/paper_curve_areas.csv) · [Metric notes](docs/results.md)
- **Sensitivity to training settings.** On CHASE_DB1, accuracy ranged from 0.9722 to 0.9752 when varying dropout, patch batch size or learning rate one at a time. The reference settings were 0.1, 64 and 0.001. [Sweep results](results/paper_sensitivity.csv)
- **Computational cost.** The full network has 1.96M trainable parameters. The dissertation reports 29.96 GFLOPs for CGDD-Net from a separate profiling run. The comparison table identifies the source of each cost estimate. [Model profiles](results/paper_complexity.csv)
- **Other segmentation tasks.** The dissertation also reports task-specific experiments on Chest-Xray, ISIC-2018 and CVC-ClinicDB. The accompanying table lists mIoU and mDice for five methods. The original task splits and metric averaging rules are unavailable. [Additional task results](results/paper_other_tasks.csv) · [Metric notes](docs/results.md)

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

### Inspect the implementation and reproduce the result summaries

The release includes split checks for duplicate images and overlapping subjects, field-of-view masked training, and full-image reconstruction from patch probabilities. An evaluation saves the checkpoint and manifest hashes with its per-image results. [Data protocol](docs/data_protocol.md) · [Training](train.py) · [Inference](cgddnet/inference.py) · [Evaluation](evaluate.py)

The first command checks the reported result tables and derives the F1 changes between ablations. The second counts parameters for the released model. The last runs the software tests.

```bash
python scripts/validate_results.py --output-dir reports
python scripts/profile_model.py --batch-size 1 --height 64 --width 64
python -m pytest -q
```

## News

- **9 December 2026** — The figure gallery includes the network diagrams and a ten-method comparison on DRIVE. Each links to its original PDF.
- **4 October 2026** — The CGDD-Net preprint appeared on arXiv. [Read the paper](https://arxiv.org/abs/2610.05078)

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
