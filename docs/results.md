# Results and metrics

## Reported result files

The CSVs below transcribe Chapters 4 and 5 of Xincheng Li’s University of Auckland dissertation,
*Adaptive Context Modelling and Detail-Guided Reconstruction for Retinal Vessel Segmentation* (2026). `results/provenance.json`
records the source archive, source-file checksums, units and table references.
New checkpoint evaluations are written to the chosen run directory.

| File | Scope | Records |
|---|---|---:|
| `paper_results.csv` | Table 4.4, in-domain dataset summaries | 4 |
| `paper_comparisons.csv` | Tables 4.5–4.8, comparison methods and source studies | 56 |
| `paper_curve_areas.csv` | Table 4.9 / Figure 4.7, reported ROC AUC and AUPRC | 32 |
| `paper_ablation.csv` | Tables 4.10–4.13, cumulative ablation summaries | 28 |
| `paper_ablation_cases.csv` | Figures 4.9–4.12, displayed single-case MIoU labels | 4 × 7 |
| `paper_transfer.csv` | Table 4.16, source-only dataset summaries | 12 |
| `paper_transfer_cases.csv` | Figures 4.13–4.16, selected-image IoUs | 60 |
| `paper_sensitivity.csv` | Table 4.17, one-variable CHASE_DB1 sweeps | 16 |
| `paper_complexity.csv` | Table 4.18, score and computational-cost sources | 10 |
| `paper_other_tasks.csv` | Table 5.2 / Figure 5.2, additional segmentation tasks | 5 × 6 |

Run `python scripts/validate_results.py` to check dataset coverage, unique keys,
full-model/ablation agreement, transfer deltas and numeric ranges. Add
`--output-dir reports` to derive the 52 operating points, baseline-to-full gains
and single-to-three-stage F1 changes. These views use the source CSVs rather than
independent copies of the same values.

### Interpretation of the supplied records

Dataset summaries and selected-image scores are separate evaluation units.
The 60 cross-domain image values do not replace the twelve dataset means. Eight
of the twelve displayed transfer cases have the largest IoU for CGDD-Net; the
other four favour U-Net or UNet3+. This is a description of the shown cases.

Table 4.4 reports unweighted image means for vessel F1 (equivalent to vessel
Dice), sensitivity, specificity, accuracy and ROC AUC. The README derives the
false-positive and false-negative rates by subtracting the reported specificity
and sensitivity, respectively, from one. The historical records omit the class
set and image weighting for mIoU, and the distance unit and directional convention
for HD95. The table gives HD95 as mean ± standard deviation.

The ROC and PR curves in Figure 4.7 were constructed to illustrate the reported
operating points and ROC AUC values. The source archive
(`Fig.9_ROC_Curve_Figures.drawio`, page `拟合说明`, and
`Curve_Figures_fitted_points.csv`) identifies the curve points as simulated.
It estimates precision from the fitted true- and false-positive rates and vessel
prevalence, then integrates over recall. All 32 AUPRC entries in
[the curve-area table](../results/paper_curve_areas.csv) match that derived area
to four decimal places. For a new checkpoint, the evaluator computes AP and
trapezoidal PR area from its per-pixel probabilities.

Table 5.2 contains results for Chest-Xray, ISIC-2018 and CVC-ClinicDB, rather than
zero-shot retinal transfer. Task-specific split/training records and the mIoU/
mDice averaging rule are not supplied. All thirty entries are preserved,
including CVC-ClinicDB mIoU 0.8501 and mDice 0.8409 for CGDD-Net. These two values
cannot be interpreted as same-mask foreground IoU and Dice, since foreground
Dice cannot be lower than foreground IoU. No replacement score is inferred.

## Metrics for new evaluations

All metrics operate on the reconstructed image inside its FOV. The threshold is
read from the checkpoint configuration. Labels and masks must be finite binary
arrays with values 0/1 or 0/255. Invalid predictions, empty FOVs and incompatible
shapes raise an error.

| Output | Definition |
|---|---|
| `SE`, `SP`, `ACC`, `F1`, `AUC` | Sensitivity, specificity, accuracy, foreground F1 and ROC AUC |
| `Precision`, `FPR` | TP/(TP+FP) and FP/(FP+TN) |
| `IoU_foreground` | TP/(TP+FP+FN) |
| `IoU_background` | TN/(TN+FP+FN) |
| `mIoU_binary` | Equal mean of the two class IoUs, when both are defined |
| `AP` | Noninterpolated `sklearn.metrics.average_precision_score` |
| `AUPRC_trapz` | Trapezoidal area of `precision_recall_curve` |
| `HD95_pixels` | Larger directional boundary-distance 95th percentile, in evaluated-image pixels |

AP and trapezoidal PR area are distinct calculations; see the
[scikit-learn definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html).
HD95 is enabled by `evaluate.py --boundary-metrics`. It uses four-neighbour
mask boundaries and Euclidean distances after pixels outside the FOV are set to
background. The default leaves it uncomputed during repeated validation.

Zero denominators, missing boundaries and ROC AUC with only one class return
`null`. AP/PR area is undefined when there is no positive reference pixel. Each
metric is averaged over images on which it is defined; the summary reports that
count and the count of undefined images. Between-image standard deviation uses
`ddof=1` and does not represent training-seed variation.

Each prediction NPZ contains probabilities, target and FOV. The per-image CSV
records image identities, original/evaluated dimensions, confusion counts and
scores. The summary JSON records metric definitions and threshold. The separate
evaluation-context JSON identifies the checkpoint, manifest, configuration and
runtime environment.
