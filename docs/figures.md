# CGDD-Net figures

The numbered figures come from Xincheng Li’s dissertation, *Adaptive Context Modelling and Detail-Guided Reconstruction for Retinal Vessel Segmentation*. Select a preview to open the original PDF.

## Retinal vessel challenges

[![Three fundus photographs with enlarged crops and manual tracings, beside diagrams of single-stage and three-stage detail guidance](../assets/challenge.png)](../assets/challenge.pdf)

**Figure 1.1.** The yellow boxes locate a branching vessel, vessels of different widths and a faint segment. The diagrams trace how a single fused feature map reaches one or three decoder stages.

## Architecture

[![Five encoder stages feeding the decoder through two direct skips and a shared detail map](../assets/architecture.png)](../assets/architecture.pdf)

**Figure 3.1.** SAMG processes the intermediate encoder features E2, E3 and E4. DCDF aligns them on the E3 grid. Three independent projections carry the resulting map to D3, D2 and D1.

| Module | How to read the diagram | Figure |
| --- | --- | --- |
| CSDE | Follow the convolution branch and the deformable-attention branch to their fusion. | [Figure 3.2 · PDF](../assets/csde.pdf) · [PNG](../assets/csde.png) |
| SAMG | Four kernel branches feed a weighted sum. The global and local gates set the weights for each position. | [Figure 3.3 · PDF](../assets/samg.pdf) · [PNG](../assets/samg.png) |
| DCDF | Follow the downsample, identity and upsample paths to the channel concatenation and final projection. | [Figure 3.4 · PDF](../assets/dcdf.pdf) · [PNG](../assets/dcdf.png) |

## DRIVE comparison

[![Ten vessel masks for one DRIVE image with the same two junctions enlarged below each mask](../assets/qualitative_drive.png)](../assets/qualitative_drive.pdf)

**Figure 4.3.** The left crop shows a fork. The right crop follows a thin vessel into a larger trunk. The `MIoU` values printed on the masks describe this image. The dissertation’s dataset-level comparison is available in the [benchmark table](../results/paper_comparisons.csv).

## Ablation, transfer and model size

| Figure | What it shows | Source data |
| --- | --- | --- |
| [Cumulative ablation](../assets/ablation_f1.png) | F1 for each of seven model configurations on four datasets. | [Ablation results](../results/paper_ablation.csv) |
| [Cross-dataset transfer](../assets/transfer_f1.png) | F1 by training dataset (rows) and test dataset (columns). Diagonal cells show in-domain results. | [Source-only transfers](../results/paper_transfer.csv) · [In-domain results](../results/paper_results.csv) |
| [Parameters and FLOPs](../assets/parameters_flops.pdf) | Ten models plotted by their reported parameter and operation counts. The CGDD-Net estimate comes from a separate profiling record. | [Model complexity](../results/paper_complexity.csv) |
| [CHASE_DB1 and HRF mask crops](../assets/qualitative_examples.png) | Selected CGDD-Net predictions paired with their manual reference masks. | [Image credits](../NOTICE) |
