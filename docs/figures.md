# CGDD-Net dissertation figures

The figures use the numbering in Xincheng Li’s 2026 University of Auckland dissertation, *Adaptive Context Modelling and Detail-Guided Reconstruction for Retinal Vessel Segmentation*. Select a preview to open the original PDF.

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

<a id="drive-comparison"></a>

## Segmentation comparisons

Figures 4.3–4.6 show one image per dataset. The README previews reproduce the dissertation’s two-row layout. The PDFs retain the original single-row figures. In each enlarged region, green, yellow, red and black denote true vessel, false vessel, missed vessel and true background, respectively.

| Figure | Dataset and case | What to inspect | Original figure |
| --- | --- | --- | --- |
| 4.3 | DRIVE · `01` | A fork and a thin branch joining a larger trunk | [PDF](../assets/qualitative_drive.pdf) · [PNG](../assets/qualitative_drive.png) |
| 4.4 | CHASE_DB1 · `Image_08L` | An oblique vessel and a junction between vessels of different widths | [PDF](../assets/qualitative_chase.pdf) · [PNG](../assets/qualitative_chase.png) |
| 4.5 | STARE · `im0162` | A curved vessel and neighbouring fine branches | [PDF](../assets/qualitative_stare.pdf) · [PNG](../assets/qualitative_stare.png) |
| 4.6 | HRF · `09_dr` | A fine branch alongside a larger vessel and offshoots from a major vessel | [PDF](../assets/qualitative_hrf.pdf) · [PNG](../assets/qualitative_hrf.png) |

**Panel provenance.** The dissertation labels the last method “CGDD-Net (Ours)”. For each of the four cases, the decoded pixels of this method’s full-field mask and its two crops match the archived `FSGNet` source images. The accompanying case record, `metrics_shown_images.md`, labels that method “FSG-Net (Ours)”. The generating checkpoint remains unverified. MIoU labels in these panels describe the individual image. The dataset-level benchmark has a separate [results record](../results/paper_results.csv).

## Ablation, transfer and model size

| Figure | What it shows | Source data |
| --- | --- | --- |
| [Cumulative ablation](../assets/ablation_f1.png) | F1 for each of seven model configurations on four datasets. | [Ablation results](../results/paper_ablation.csv) |
| [Cross-dataset transfer](../assets/transfer_f1.png) | F1 by training dataset (rows) and test dataset (columns). Diagonal cells show in-domain results. | [Source-only transfers](../results/paper_transfer.csv) · [In-domain results](../results/paper_results.csv) |
| [Parameters and FLOPs](../assets/parameters_flops.pdf) | Ten models plotted by their reported parameter and operation counts. The CGDD-Net estimate comes from a separate profiling record. | [Model complexity](../results/paper_complexity.csv) |
| [CHASE_DB1 and HRF mask crops](../assets/qualitative_examples.png) | Selected prediction crops paired with manual reference masks. | [Image credits](../NOTICE) |
