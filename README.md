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
  <a href="README_zh.md">简体中文</a> · <a href="#dissertation-guide">Dissertation guide</a> · <a href="#author-contributions">Author contributions</a> · <a href="#research-contributions">Method</a> · <a href="#training-setup">Training setup</a> · <a href="#results">Results</a> · <a href="#quick-start">Quick start</a> · <a href="docs/figures.md">Figure gallery</a> · <a href="#citation">Citation</a>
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
| Chapter 4, Tables 4.5–4.8 (pp. 37–40) | [CGDD-Net and 13 published methods on DRIVE, CHASE_DB1, STARE and HRF](#comparisons-with-published-methods) |
| Chapter 4, Tables 4.10–4.14 (pp. 44–48) and Table 4.16 (p. 50) | [Seven-stage ablation and the one-to-three-stage comparison](results/paper_ablation.csv) · [Twelve cross-dataset transfers](results/paper_transfer.csv) |
| Chapter 5, Table 5.2 (p. 67) | [Additional segmentation tasks and their reported metrics](results/paper_other_tasks.csv) |

## Research contributions

The full model encodes a fundus patch at five resolutions. E2, E3 and E4 supply a shared detail map to three decoder stages. Two direct skips complement this pathway. E4 supplies deeper context and E1 carries full-resolution features for localization. [Encoder–decoder implementation](cgddnet/model.py#L347)

[![Overall CGDD-Net architecture. The three middle encoder stages feed a shared detail map, and the deep and shallow skips connect E4 and E1 to the decoder.](assets/architecture.png)](assets/architecture.pdf)

### CSDE · Adapt sampling to vessel geometry

Context-Guided Scale-Adaptive Deformable Encoding uses two parallel branches. Fixed-grid convolutions capture nearby edges. In the second branch, four attention heads learn offsets from grids with different spacings, allowing them to draw on features along a bend or around a fork. CSDE fuses the two branches and adds their output back to the input. [CSDE implementation](cgddnet/model.py#L113)

[![CSDE splits the input into a local convolution branch and a deformable-attention branch. Their outputs are concatenated, projected and added to the input.](assets/csde.png)](assets/csde.pdf)

Replacing the convolutional encoder blocks with CSDE raised F1 on all four datasets. On DRIVE, sensitivity rose from 0.7537 to 0.7974 (+4.37 percentage points). On HRF, F1 rose from 0.7755 to 0.7862 even as sensitivity fell from 0.8071 to 0.7999. [Per-dataset F1 changes](#module-ablation-results)

### SAMG · Select a receptive field at each location

Spatially Adaptive Multi-Kernel Gating filters each intermediate feature map with 1×1, 3×3, 5×5 and 7×7 kernels. A patch-wide gate and a local gate jointly set the four mixing weights at each location. A thin side branch and its neighbouring trunk can therefore draw on different mixtures of the same filters. [SAMG implementation](cgddnet/model.py#L162)

[![SAMG sends one feature map through four kernel branches. Global and local gates produce four softmax weights at each position for the weighted sum.](assets/samg.png)](assets/samg.pdf)

The first SAMG configuration gated E3 alone and projected its features into D3. This combination recovered a larger fraction of vessel pixels on every dataset. STARE showed the largest sensitivity gain, from 0.7965 to 0.8431 (+4.66 points), along with a 1.02-point F1 gain and a 0.71-point drop in specificity. [Per-dataset F1 changes](#module-ablation-results)

### DCDF · Share detail across three decoder resolutions

Dynamic Cross-Scale Detail Fusion downsamples the gated E2 features and upsamples E4 to match the E3 grid. It projects all three inputs separately, concatenates them and fuses them into one eight-channel map at quarter resolution. D3, D2 and D1 each learn a projection of that map for quarter-, half- and full-resolution reconstruction. [DCDF implementation](cgddnet/model.py#L189) · [Decoder projections](cgddnet/model.py#L318)

[![DCDF aligns E2, E3 and E4 by downsampling, retaining the original grid and upsampling, respectively. Channel projections and fusion produce one shared detail map.](assets/dcdf.png)](assets/dcdf.pdf)

Adding the gated E2 and E4 features and fusing them with E3 raised ROC AUC on every dataset while D3 was still the only decoder stage receiving guidance. F1 rose on DRIVE, CHASE_DB1 and HRF. On STARE, ROC AUC rose from 0.9817 to 0.9859, while F1 at the 0.5 threshold fell from 0.8373 to 0.8363. [Per-dataset F1 changes](#module-ablation-results)

### Test where the decoder needs direct access to detail

The central ablation keeps the encoder and the construction of the detail map fixed. One configuration sends the map only to D3. The next also supplies D2 and D1, adding 560 trainable parameters in the released implementation. This comparison measures the combined effect of the extra paths, projections and fusion inputs. Separate source-only transfer experiments test how well a model trained on one collection performs on each of the other three. [Ablation configurations](docs/architecture.md#cumulative-ablations) · [Experimental results](#results)

### Module ablation results

Each row gives the change in vessel F1 from the preceding configuration, in **percentage points**. Within a dataset, all configurations used the same partition, training procedure and evaluation rule. Each difference therefore describes the changes introduced together at that step. [Dissertation Tables 4.10–4.14](results/paper_ablation.csv)

| Change from the preceding configuration | DRIVE | CHASE_DB1 | STARE | HRF |
| :--- | ---: | ---: | ---: | ---: |
| Convolutional encoder → CSDE | +0.64 | +0.18 | +1.10 | +1.07 |
| Gate E3 with SAMG and project it into D3 | +0.62 | +0.04 | +1.02 | +0.83 |
| Add gated E2 and E4 and use DCDF to fuse three scales for D3 | +0.57 | +0.23 | −0.10 | +0.27 |
| Also send the shared detail map to D2 and D1 | +0.43 | +1.11 | +0.61 | +0.51 |

## Training setup

Table 4.3 (p. 32) gives the settings for the retinal experiments. The same Adam optimiser trained the full network for 100 epochs. The two phases below describe how its learning rate changed during that run.

| Setting | CGDD-Net |
| :--- | :--- |
| GPU | NVIDIA H200 |
| GPU memory capacity | 141 GB |
| Training input | 64 × 64 grayscale patches, 64 patches per batch, 150,000 patches per epoch |
| Test input | 64 × 64 grayscale windows, stride 16 pixels, 8 windows per batch. Overlapping probabilities are averaged to reconstruct the prediction at the original image size. |
| Optimiser | Adam with zero weight decay |
| Phase 1 | Epochs 1–5 (linear warm-up) |
| Phase 1 learning rate | Starts at 0.0001 and rises to the base rate of 0.001 |
| Phase 2 | Epochs 6–100 (cosine annealing with warm restarts) |
| Phase 2 learning rate | Starts each cycle at 0.001 and decays towards zero. The first cycle lasts 20 epochs and the cycle length doubles at each restart. |
| Trainable parameters | 1,956,802 (1.96M) |
| FLOPs | 29.96 GFLOPs in the separate profiling run reported in Table 4.18 (p. 57). The archive does not specify the input shape or counting convention. |

[Reference configuration](configs/default.json) · [Learning-rate schedule](cgddnet/schedule.py) · [Reported model costs](results/paper_complexity.csv)

## Results

[Published-method comparisons](#comparisons-with-published-methods) · [Segmentation examples](#qualitative-comparisons) · [Module ablation results](#module-ablation-results) · [Ablation curves](#which-decoder-stages-benefit-from-direct-detail-guidance) · [Transfer heatmap](#how-well-does-the-model-transfer-to-a-new-dataset)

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

### Comparisons with published methods

Dissertation Tables 4.5–4.8 compare CGDD-Net with 13 published methods. The U-Net through AttUKAN rows come from the AttUKAN study, the DSAE-Net row from its original study (Table 3), and the CGDD-Net row from dissertation Table 4.4. [AttUKAN study](https://doi.org/10.1016/j.imavis.2025.105729) · [DSAE-Net study](https://doi.org/10.3390/jimaging11090306) · [Scores and source table for each row](results/paper_comparisons.csv)

The studies used different test sets. On CHASE_DB1, CGDD-Net, AttUKAN and DSAE-Net used 8, 14 and 6 test images, respectively. On HRF, CGDD-Net used 20 and AttUKAN used 15. DSAE-Net used five-fold cross-validation on DRIVE. The rankings below use the scores reported under those protocols.

ACC, SE and SP denote accuracy, sensitivity and specificity. As in the dissertation, rankings cover ACC, SE, SP, F1 and ROC AUC. Bold marks the highest reported score in each of these five columns. The tables also give the reported mIoU and HD95 values. Lower HD95 is better, and ± gives the reported standard deviation. A dash (—) marks a value the source did not report.

[DRIVE](#drive-table-45) · [CHASE_DB1](#chase_db1-table-46) · [STARE](#stare-table-47) · [HRF](#hrf-table-48)

#### DRIVE (Table 4.5)

CGDD-Net ranked first on vessel F1 (0.8323), 0.73 percentage points ahead of AttUKAN (0.8250).

| Method | Year | ACC ↑ | SE ↑ | SP ↑ | F1 ↑ | mIoU ↑ | HD95 ↓ | ROC AUC ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| U-Net | 2015 | 0.9548 | 0.7751 | **0.9812** | 0.8125 | 0.6848 | 4.85 | 0.9764 |
| AttU-Net | 2018 | 0.9533 | 0.8342 | 0.9710 | 0.8188 | 0.6935 | 4.30 | 0.9653 |
| U-Net++ | 2018 | 0.9550 | 0.8251 | 0.9743 | 0.8228 | 0.6992 | 4.45 | 0.9779 |
| DUNet | 2019 | 0.9558 | 0.7970 | 0.9792 | 0.8202 | 0.6956 | 5.68 | 0.9793 |
| BCDU-Net | 2019 | 0.9539 | 0.7785 | 0.9798 | 0.8104 | 0.6815 | 4.69 | 0.9761 |
| IterNet | 2020 | 0.9548 | 0.7834 | 0.9801 | 0.8144 | 0.6873 | 4.22 | 0.9754 |
| CTF-Net | 2020 | 0.9511 | 0.8228 | 0.9701 | 0.8098 | 0.6808 | 4.91 | 0.9755 |
| DSCNet | 2023 | 0.9511 | 0.8309 | 0.9690 | 0.8114 | 0.6829 | 6.34 | 0.9659 |
| RollingUNet | 2024 | 0.9549 | 0.8003 | 0.9778 | 0.8178 | 0.6922 | 4.51 | 0.9784 |
| Mamba-UNet | 2024 | 0.9551 | 0.8048 | 0.9773 | 0.8192 | 0.6941 | 5.57 | 0.9777 |
| U-KAN | 2024 | 0.9543 | 0.8296 | 0.9728 | 0.8213 | 0.6970 | 5.40 | 0.9779 |
| AttUKAN | 2025 | 0.9549 | 0.8393 | 0.9721 | 0.8250 | 0.7024 | 4.21 | 0.9795 |
| DSAE-Net | 2025 | 0.9548 | — | — | 0.8244 | — | 12.12 | 0.9800 |
| **CGDD-Net** | 2026 | **0.9704** | **0.8421** | 0.9768 | **0.8323** | 0.7128 | 3.48 ± 1.88 | **0.9824** |

#### CHASE_DB1 (Table 4.6)

CGDD-Net ranked third on vessel F1 (0.8102), 0.44 percentage points behind DSAE-Net (0.8146) and 0.32 behind AttUKAN (0.8134). It had the highest reported sensitivity (0.8600) and ROC AUC (0.9938).

| Method | Year | ACC ↑ | SE ↑ | SP ↑ | F1 ↑ | mIoU ↑ | HD95 ↓ | ROC AUC ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| U-Net | 2015 | 0.9627 | 0.7691 | 0.9847 | 0.8048 | 0.6738 | 13.81 | 0.9804 |
| AttU-Net | 2018 | 0.9630 | 0.7704 | 0.9849 | 0.8060 | 0.6758 | 13.43 | 0.9760 |
| U-Net++ | 2018 | 0.9616 | 0.7918 | 0.9809 | 0.8046 | 0.6736 | 12.75 | 0.9796 |
| DUNet | 2019 | 0.9570 | 0.7625 | 0.9790 | 0.7794 | 0.6390 | 23.08 | 0.9632 |
| BCDU-Net | 2019 | 0.9614 | 0.7674 | 0.9834 | 0.7988 | 0.6654 | 14.43 | 0.9792 |
| IterNet | 2020 | 0.9634 | 0.7711 | 0.9852 | 0.8080 | 0.6783 | 14.09 | 0.9816 |
| CTF-Net | 2020 | 0.9549 | 0.6331 | **0.9910** | 0.7365 | 0.5838 | 49.30 | 0.9734 |
| DSCNet | 2023 | 0.9558 | 0.7975 | 0.9767 | 0.7928 | 0.6572 | 20.73 | 0.9656 |
| RollingUNet | 2024 | 0.9601 | 0.8000 | 0.9794 | 0.8035 | 0.6722 | 14.79 | 0.9783 |
| Mamba-UNet | 2024 | 0.9544 | 0.7248 | 0.9803 | 0.7603 | 0.6138 | 23.41 | 0.9625 |
| U-KAN | 2024 | 0.9620 | 0.7592 | 0.9850 | 0.7996 | 0.6662 | 16.10 | 0.9784 |
| AttUKAN | 2025 | 0.9631 | 0.8061 | 0.9811 | 0.8134 | 0.6859 | 12.70 | 0.9821 |
| DSAE-Net | 2025 | 0.9625 | — | — | **0.8146** | — | 22.65 | 0.9856 |
| **CGDD-Net** | 2026 | **0.9752** | **0.8600** | 0.9815 | 0.8102 | 0.6810 | 10.40 ± 3.70 | **0.9938** |

#### STARE (Table 4.7)

CGDD-Net ranked first on vessel F1 (0.8510), 3.18 percentage points ahead of DSAE-Net (0.8192), the largest F1 lead among the four tables.

| Method | Year | ACC ↑ | SE ↑ | SP ↑ | F1 ↑ | mIoU ↑ | HD95 ↓ | ROC AUC ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| U-Net | 2015 | 0.9620 | 0.7071 | **0.9912** | 0.7874 | 0.6549 | 8.22 | 0.9762 |
| AttU-Net | 2018 | 0.9641 | 0.7620 | 0.9874 | 0.8099 | 0.6837 | 7.79 | 0.9667 |
| U-Net++ | 2018 | 0.9628 | 0.7683 | 0.9851 | 0.8036 | 0.6763 | 9.04 | 0.9742 |
| DUNet | 2019 | 0.9617 | 0.7370 | 0.9881 | 0.7929 | 0.6623 | 8.90 | 0.9780 |
| BCDU-Net | 2019 | 0.9620 | 0.7257 | 0.9891 | 0.7919 | 0.6605 | 8.00 | 0.9763 |
| IterNet | 2020 | 0.9620 | 0.7129 | 0.9906 | 0.7895 | 0.6570 | 7.92 | 0.9747 |
| CTF-Net | 2020 | 0.9592 | 0.7320 | 0.9845 | 0.7793 | 0.6441 | 9.76 | 0.9726 |
| DSCNet | 2023 | 0.9585 | 0.7784 | 0.9797 | 0.7915 | 0.6573 | 9.97 | 0.9647 |
| RollingUNet | 2024 | 0.9621 | 0.7401 | 0.9876 | 0.7952 | 0.6648 | 10.71 | 0.9762 |
| Mamba-UNet | 2024 | 0.9611 | 0.7319 | 0.9875 | 0.7896 | 0.6566 | 9.23 | 0.9787 |
| U-KAN | 2024 | 0.9617 | 0.7358 | 0.9879 | 0.7926 | 0.6613 | 10.81 | 0.9773 |
| AttUKAN | 2025 | 0.9643 | 0.7688 | 0.9868 | 0.8114 | 0.6864 | 7.98 | 0.9796 |
| DSAE-Net | 2025 | 0.9668 | — | — | 0.8192 | — | 27.25 | 0.9873 |
| **CGDD-Net** | 2026 | **0.9775** | **0.8661** | 0.9812 | **0.8510** | 0.7406 | 3.52 ± 2.49 | **0.9895** |

#### HRF (Table 4.8)

CGDD-Net ranked first on vessel F1 (0.8157), 1.36 percentage points ahead of AttUKAN (0.8021).

| Method | Year | ACC ↑ | SE ↑ | SP ↑ | F1 ↑ | mIoU ↑ | HD95 ↓ | ROC AUC ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| U-Net | 2015 | 0.9645 | 0.7459 | 0.9864 | 0.7919 | 0.6579 | 35.73 | 0.9797 |
| AttU-Net | 2018 | 0.9642 | 0.7551 | 0.9803 | 0.7934 | 0.6596 | 33.23 | 0.9780 |
| U-Net++ | 2018 | 0.9639 | 0.7981 | 0.9806 | 0.8013 | 0.6709 | 29.82 | 0.9752 |
| DUNet | 2019 | 0.9646 | 0.7618 | 0.9849 | 0.7957 | 0.6635 | 33.97 | 0.9799 |
| BCDU-Net | 2019 | 0.9636 | 0.7510 | 0.9850 | 0.7893 | 0.6543 | 37.56 | 0.9783 |
| IterNet | 2020 | 0.9639 | 0.7386 | **0.9866** | 0.7882 | 0.6525 | 35.87 | 0.9774 |
| CTF-Net | 2020 | 0.9549 | 0.6716 | 0.9835 | 0.7301 | 0.5786 | 54.31 | 0.9597 |
| DSCNet | 2023 | 0.9621 | 0.7673 | 0.9817 | 0.7867 | 0.6513 | 38.27 | 0.9598 |
| RollingUNet | 2024 | 0.9633 | 0.7950 | 0.9803 | 0.7984 | 0.6667 | 31.69 | 0.9728 |
| Mamba-UNet | 2024 | 0.9612 | 0.7495 | 0.9827 | 0.7790 | 0.6408 | 41.59 | 0.9638 |
| U-KAN | 2024 | 0.9640 | 0.7966 | 0.9809 | 0.8014 | 0.6711 | 27.87 | 0.9759 |
| AttUKAN | 2025 | 0.9645 | 0.7902 | 0.9817 | 0.8021 | 0.6721 | 26.92 | 0.9789 |
| DSAE-Net | 2025 | 0.9631 | — | — | 0.8012 | — | 126.25 | 0.9790 |
| **CGDD-Net** | 2026 | **0.9711** | **0.8362** | 0.9823 | **0.8157** | 0.6888 | 3.76 ± 1.93 | **0.9874** |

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

Each line follows one dataset through seven configurations. The vertical axis shows F1 as a percentage. The fourth and fifth points compare one-stage and three-stage guidance. CHASE_DB1 showed the largest gain at this step, from 0.8086 to 0.8197. [Full ablation records](results/paper_ablation.csv)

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
