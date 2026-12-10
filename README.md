# Adaptive Context Modelling and Detail-Guided Reconstruction for Retinal Vessel Segmentation

<p align="center">
  <a href="https://github.com/lixincheng-xcl"><strong>Xincheng Li</strong></a><br>
  Supervised by <a href="https://github.com/zhangxinyu-xyz">Dr. Xinyu Zhang</a><br>
  School of Computer Science, University of Auckland<br>
  Master of Artificial Intelligence in Computer Science · COMPSCI 792 dissertation · Semester 2, 2026
</p>
<p align="center">
  <a href="https://arxiv.org/abs/2610.05078"><img src="https://img.shields.io/badge/Related_preprint-arXiv_2610.05078-b31b1b" alt="Related three-author preprint on arXiv"></a>
  <a href="https://github.com/lixincheng-xcl/CGDD-Net/actions/workflows/ci.yml"><img src="https://github.com/lixincheng-xcl/CGDD-Net/actions/workflows/ci.yml/badge.svg?branch=main" alt="CPU checks on main"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue" alt="Apache 2.0 license"></a>
</p>
<p align="center">
  <a href="README_zh.md">简体中文</a> · <a href="#dissertation-guide">Dissertation guide</a> · <a href="#author-contributions">Author contributions</a> · <a href="#research-contributions">Method</a> · <a href="#results">Results</a> · <a href="#quick-start">Quick start</a> · <a href="docs/figures.md">Figure gallery</a> · <a href="#citation">Citation</a>
</p>

This repository accompanies Xincheng Li’s dissertation. It contains the PyTorch implementation of the **Context-Guided Dynamic Detail Modelling Network (CGDD-Net)** developed in Chapter 3, together with the figures and numerical results used to evaluate it.

## Author contributions

**Dissertation.** Xincheng Li conceived CGDD-Net, independently designed and implemented the network, ran the experiments and analysed the results. Dr. Xinyu Zhang supervised the dissertation. Li describes this work in Section 1.5, *Contributions and scope*.

**Related preprint.** The dissertation research also forms the basis of *CGDD-Net: Context-Guided Dynamic Detail Modeling for Retinal Vessel Segmentation*, by Xincheng Li, Xiaoqi Sheng and Xinyu Zhang. As first author, Li also curated the data, validated the method, prepared the figures and wrote the first draft. Sheng contributed supervision, methodology and validation. Zhang contributed investigation, validation and formal analysis. All three revised the preprint. Sheng and Zhang are its corresponding authors. [Preprint](https://arxiv.org/abs/2610.05078) · [CRediT statement](https://arxiv.org/html/2610.05078v1#Sx1)

## Dissertation overview

A faint retinal vessel can disappear from a segmentation mask even when its course is visible on either side of the gap. The dissertation asks whether the decoder can recover vessel structure more accurately when it can read intermediate encoder features directly at finer resolutions. CGDD-Net learns where to sample and which filter sizes to use, fuses three encoder scales into one eight-channel detail map, and supplies that map to three decoder stages. Extending direct access from one stage to three improved F1 on all four test datasets. The full model has **1,956,802 trainable parameters**. [Ablation records](results/paper_ablation.csv)

<p align="center">
  <a href="assets/challenge.pdf"><img src="assets/challenge.png" width="760" alt="Fundus crops and manual tracings show branching, changes in vessel width and faint vessels. The diagram shows how three decoder stages receive detail guidance."></a>
</p>

## Dissertation guide

Page numbers follow the dissertation’s printed pagination.

| Where to look in the dissertation | What to inspect in this repository |
| --- | --- |
| Chapter 1, Figure 1.1 and Section 1.5 (pp. 4–6) | [Vessel examples and the motivation for shared detail guidance](docs/figures.md#retinal-vessel-challenges) |
| Chapter 3, Sections 3.2–3.6 (pp. 18–24) | [Architecture and module diagrams, Figures 3.1–3.4](docs/figures.md#architecture) · [PyTorch model](cgddnet/model.py) |
| Chapter 4, Table 4.4 (p. 35) and Figures 4.3–4.6 (pp. 37–40) | [In-domain metrics](results/paper_results.csv) · [Four qualitative comparisons](docs/figures.md#segmentation-comparisons) |
| Chapter 4, Tables 4.10–4.14 (pp. 44–48) and Table 4.16 (p. 50) | [Seven-stage ablation and the one-to-three-stage comparison](results/paper_ablation.csv) · [Twelve cross-dataset transfers](results/paper_transfer.csv) |
| Chapter 5, Table 5.2 (p. 67) | [Additional segmentation tasks and their reported metrics](results/paper_other_tasks.csv) |

## Research contributions

The full model encodes a fundus patch at five resolutions. E2, E3 and E4 supply a shared detail map to three decoder stages. Two direct skips complement this pathway. E4 supplies deeper context and E1 carries full-resolution features for localization. [Encoder–decoder implementation](cgddnet/model.py#L347)

[![Overall CGDD-Net architecture. The three middle encoder stages feed a shared detail map, and the deep and shallow skips connect E4 and E1 to the decoder.](assets/architecture.png)](assets/architecture.pdf)

### CSDE · Adapt sampling to vessel geometry

Context-Guided Scale-Adaptive Deformable Encoding uses two parallel branches. Fixed-grid convolutions capture nearby edges. In the second branch, four attention heads learn offsets from grids with different spacings, allowing them to draw on features along a bend or around a fork. CSDE fuses the two branches and adds their output back to the input. [CSDE implementation](cgddnet/model.py#L113)

[![CSDE splits the input into a local convolution branch and a deformable-attention branch. Their outputs are concatenated, projected and added to the input.](assets/csde.png)](assets/csde.pdf)

### SAMG · Select a receptive field at each location

Spatially Adaptive Multi-Kernel Gating filters each intermediate feature map with 1×1, 3×3, 5×5 and 7×7 kernels. A patch-wide gate and a local gate jointly set the four mixing weights at each location. A thin side branch and its neighbouring trunk can therefore draw on different mixtures of the same filters. [SAMG implementation](cgddnet/model.py#L162)

[![SAMG sends one feature map through four kernel branches. Global and local gates produce four softmax weights at each position for the weighted sum.](assets/samg.png)](assets/samg.pdf)

### DCDF · Share detail across three decoder resolutions

Dynamic Cross-Scale Detail Fusion downsamples the gated E2 features and upsamples E4 to match the E3 grid. It projects all three inputs separately, concatenates them and fuses them into one eight-channel map at quarter resolution. D3, D2 and D1 each learn a projection of that map for quarter-, half- and full-resolution reconstruction. [DCDF implementation](cgddnet/model.py#L189) · [Decoder projections](cgddnet/model.py#L318)

[![DCDF aligns E2, E3 and E4 by downsampling, retaining the original grid and upsampling, respectively. Channel projections and fusion produce one shared detail map.](assets/dcdf.png)](assets/dcdf.pdf)

### Test where the decoder needs direct access to detail

The central ablation keeps the encoder and the construction of the detail map fixed. One configuration sends the map only to D3. The next also supplies D2 and D1, adding 560 trainable parameters in the released implementation. This comparison measures the combined effect of the extra paths, projections and fusion inputs. Separate source-only transfer experiments test how well a model trained on one collection performs on each of the other three. [Ablation configurations](docs/architecture.md#cumulative-ablations) · [Experimental results](#results)

## Results

[Segmentation examples](#qualitative-comparisons) · [Ablation curves](#which-decoder-stages-benefit-from-direct-detail-guidance) · [Transfer heatmap](#how-well-does-the-model-transfer-to-a-new-dataset)

### In-domain retinal vessel segmentation

The seven metrics below reproduce dissertation Table 4.4. F1, sensitivity, specificity and accuracy use a threshold of 0.5 within the retinal field of view. ROC AUC uses continuous vessel probabilities. Each test image has equal weight for these five metrics. Arrows indicate the preferred direction. [Dataset-level results](results/paper_results.csv)

| Metric | DRIVE | CHASE_DB1 | STARE | HRF |
| :--- | ---: | ---: | ---: | ---: |
| Vessel F1 (Dice) ↑ | 0.8323 | 0.8102 | 0.8510 | 0.8157 |
| Mean IoU (mIoU) ↑ | 0.7128 | 0.6810 | 0.7406 | 0.6888 |
| Sensitivity (recall) ↑ | 0.8421 | 0.8600 | 0.8661 | 0.8362 |
| Specificity ↑ | 0.9768 | 0.9815 | 0.9812 | 0.9823 |
| Accuracy ↑ | 0.9704 | 0.9752 | 0.9775 | 0.9711 |
| ROC AUC ↑ | 0.9824 | 0.9938 | 0.9895 | 0.9874 |
| HD95 ↓ (mean ± SD) | 3.48 ± 1.88 | 10.40 ± 3.70 | 3.52 ± 2.49 | 3.76 ± 1.93 |

HD95 measures the 95th-percentile distance between predicted and reference vessel boundaries. The historical records leave the HD95 distance unit and directional convention unspecified, as well as the class set and image weighting used for mIoU. [Metric definitions](docs/results.md)

**Error rates and precision–recall area**

| Derived metric | DRIVE | CHASE_DB1 | STARE | HRF |
| :--- | ---: | ---: | ---: | ---: |
| False-positive rate ↓ (1 − specificity) | 0.0232 | 0.0185 | 0.0188 | 0.0177 |
| False-negative rate ↓ (1 − sensitivity) | 0.1579 | 0.1400 | 0.1339 | 0.1638 |
| AUPRC ↑ (fitted estimate) | 0.9231 | 0.9504 | 0.9369 | 0.9084 |

At the 0.5 threshold, the false-positive rate is the fraction of background pixels marked as vessels, and the false-negative rate is the fraction of vessel pixels missed. The AUPRC values in Table 4.9 were estimated from fitted ROC curves and dataset-specific vessel prevalence. Average precision (AP) from a new checkpoint can be computed from its saved probabilities. [Curve-area records](results/paper_curve_areas.csv) · [Evaluation outputs](docs/results.md#metrics-for-new-evaluations)

In the four tables comparing CGDD-Net with 13 published methods, it had the highest reported F1 on DRIVE, STARE and HRF. On CHASE_DB1 it ranked third (0.8102), behind DSAE-Net (0.8146) and AttUKAN (0.8134). The source studies used their own evaluation protocols. [Comparison tables and sources](results/paper_comparisons.csv)

### Qualitative comparisons

Each figure shows ten methods on one image, with the same two regions magnified for every method. In the enlarged error maps, **green** marks correctly detected vessels, **yellow** false positives, **red** missed vessels and **black** true background. Each printed MIoU is the mean of vessel and background IoU on that image. Select a figure to open the full-resolution PDF.

**Model labels.** The figures reproduce the dissertation panels. In all four, the bottom-right panel is labelled “CGDD-Net (Ours)”. Its mask and both crops match archived files named `FSGNet`; the checkpoint that generated them remains unverified. [Figure provenance](docs/figures.md#segmentation-comparisons)

[DRIVE](#drive) · [CHASE_DB1](#chase_db1) · [STARE](#stare) · [HRF](#hrf)

#### DRIVE

Case `01`. The left crop shows a fork. On the right, a thin branch joins a larger trunk. Follow the red pixels to see where a branch drops out of a prediction.

[![DRIVE case 01. Ten vessel masks with magnified error maps of a fork and a thin branch joining a trunk.](assets/qualitative_drive.png)](assets/qualitative_drive.pdf)

#### CHASE_DB1

Case `Image_08L`. The first crop follows a broad, oblique vessel. The second shows a junction between vessels of different widths, where the methods differ along the vessel margins.

[![CHASE_DB1 case Image_08L. Ten vessel masks with the same oblique vessel and mixed-width junction enlarged.](assets/qualitative_chase.png)](assets/qualitative_chase.pdf)

#### STARE

Case `im0162`. The left crop follows a curved vessel. The right crop separates several fine branches, making breaks in their paths easier to see.

[![STARE case im0162. Ten vessel masks with close-ups of a curved vessel and neighbouring fine branches.](assets/qualitative_stare.png)](assets/qualitative_stare.pdf)

#### HRF

Case `09_dr`. The left crop follows a fine branch beside a larger vessel. The right crop shows small offshoots from a main vessel, where red pixels trace missed segments.

[![HRF case 09_dr. Ten vessel masks with two magnified regions showing fine branches adjacent to larger vessels.](assets/qualitative_hrf.png)](assets/qualitative_hrf.pdf)

### Which decoder stages benefit from direct detail guidance?

[![F1 across seven cumulative configurations. CHASE_DB1 peaks at 81.97% with three-stage guidance. DRIVE, STARE and HRF peak at the full model.](assets/ablation_f1.png)](assets/ablation_f1.png)

Each line follows one dataset. The vertical axis shows F1 as a percentage. Between the fourth point (DCDF) and the fifth (three-stage guidance), D2 and D1 gain direct access to the shared detail map. F1 rises by **0.43, 1.11, 0.61 and 0.51 percentage points** on DRIVE, CHASE_DB1, STARE and HRF, respectively. [Full ablation records](results/paper_ablation.csv)

<details>
<summary>F1 for all seven configurations (0–1 scale, column maxima in bold)</summary>

| Cumulative configuration | DRIVE | CHASE_DB1 | STARE | HRF |
| :--- | ---: | ---: | ---: | ---: |
| Convolutional baseline | 0.8075 | 0.8041 | 0.8161 | 0.7755 |
| CSDE encoder | 0.8139 | 0.8059 | 0.8271 | 0.7862 |
| SAMG at E3, guidance to D3 | 0.8201 | 0.8063 | 0.8373 | 0.7945 |
| DCDF across E2–E4, guidance to D3 | 0.8258 | 0.8086 | 0.8363 | 0.7972 |
| Extend guidance to D2 and D1 | 0.8301 | **0.8197** | 0.8424 | 0.8023 |
| Retain the E4 and E1 direct skips | 0.8314 | 0.8138 | 0.8507 | 0.8105 |
| Full model with criss-cross attention at D3 | **0.8323** | 0.8102 | **0.8510** | **0.8157** |

</details>

On CHASE_DB1, F1 peaked at 0.8197 when all three stages first received guidance. The final two changes increased sensitivity from 0.8532 to 0.8600 and reduced F1 to 0.8102. The reported gains are image-level averages. Their variability across training seeds and their distribution across vessel widths remain open questions.

### How well does the model transfer to a new dataset?

[![Cross-dataset F1 heatmap with training datasets on rows and test datasets on columns. Outlined cells are in-domain references. Training on CHASE_DB1 and testing on DRIVE gives 68.94% F1.](assets/transfer_f1.png)](assets/transfer_f1.png)

Read across a row to follow one trained model. Its weights, preprocessing and threshold of 0.5 stay fixed for all three targets. Each cell gives F1 as a percentage. Compare an off-diagonal cell with the outlined diagonal cell in the **same column** to measure the transfer loss on the same test images. [Transfer scores and differences](results/paper_transfer.csv) · [Selected-image comparisons](results/paper_transfer_cases.csv)

<details>
<summary>F1 for all twelve transfer directions and four in-domain references (%)</summary>

| Train ↓ / Test → | DRIVE | CHASE_DB1 | STARE | HRF |
| :--- | ---: | ---: | ---: | ---: |
| DRIVE | **83.23** | 71.44 | 82.49 | 77.61 |
| CHASE_DB1 | 68.94 | **81.02** | 76.61 | 79.06 |
| STARE | 78.35 | 72.08 | **85.10** | 78.58 |
| HRF | 79.96 | 74.28 | 83.25 | **81.57** |

</details>

The smallest loss was **1.85 percentage points** from HRF to STARE (83.25% versus 85.10% in-domain). The largest was **14.29 points** from CHASE_DB1 to DRIVE, where sensitivity fell from 84.21% to 55.39%.

### Further experiments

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

- **9 December 2026** — The README now shows the CSDE, SAMG and DCDF diagrams, ten-method segmentation examples on all four retinal datasets, the ablation F1 curves and the cross-dataset transfer matrix.
- **4 October 2026** — The CGDD-Net preprint appeared on arXiv. [Read the related preprint](https://arxiv.org/abs/2610.05078)

## Acknowledgements and license

The training and evaluation workflow builds on VesselSeg-Pytorch. The software is released under Apache 2.0. Fundus images and manual vessel annotations retain their dataset-specific terms. [VesselSeg-Pytorch](https://github.com/lee-zq/VesselSeg-Pytorch) · [License](LICENSE) · [Dataset and figure credits](NOTICE)

## Citation

Use the dissertation entry for the results and chapter references on this page. The related three-author preprint has its own entry below. [Repository citation metadata](CITATION.cff)

### Dissertation

```bibtex
@mastersthesis{li2026adaptive,
  author = {Li, Xincheng},
  title  = {Adaptive Context Modelling and Detail-Guided Reconstruction for Retinal Vessel Segmentation},
  school = {University of Auckland},
  type   = {Master of Artificial Intelligence dissertation},
  year   = {2026},
  note   = {School of Computer Science, Semester 2}
}
```

### Related arXiv preprint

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
