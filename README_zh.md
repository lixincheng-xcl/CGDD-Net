# CGDD-Net 论文代码

**Context-Guided Dynamic Detail Modeling for Retinal Vessel Segmentation**

作者：**Xincheng Li, Xiaoqi Sheng, Xinyu Zhang**。

本仓库提供与当前论文结构对应的 PyTorch 实现，包括：

- Context-Guided Scale-Adaptive Deformable Encoding（CSDE）；
- Spatially Adaptive Multi-Kernel Gating（SAMG）；
- Dynamic Cross-Scale Detail Fusion（DCDF）；
- 共享细节引导解码与选择性跳跃连接；
- D3 融合后的单个 Criss-Cross Attention（CCA）模块。

完整使用说明见 [英文 README](README.md)，结构细节见 [architecture.md](docs/architecture.md)，数据协议见 [data_protocol.md](docs/data_protocol.md)。

[![CGDD-Net 编码器、共享细节图、解码器与直接跳跃连接](assets/architecture.png)](assets/architecture.png)

## 与论文一致的默认结构

- 输入：单通道灰度图；
- 五级编码通道：`8 / 16 / 32 / 64 / 128`；
- 共享细节通道：`8`；
- 完整模型参数量：**1,956,802（约 1.96 M）**；
- CSDE 注意力尺度：`1 / 3 / 5 / 7`，每个头使用 3×3 九点参考采样；
- SAMG 卷积核：`1 / 3 / 5 / 7`；
- SAMG 在 E2、E3、E4 的每个空间位置为四种卷积核分配权重。DCDF 将三层特征对齐到 E3 的分辨率，融合成一张八通道细节图。D3、D2、D1 各自学习如何将这张图用于当前分辨率的血管重建；
- 直接编码器跳跃连接保留 E4 和 E1；
- 下采样和主路径上采样后的通道投影均采用 `1×1 Conv-BN-ReLU`；
- 最终预测头为裸 `1×1 Conv`，输出 logits。

<details>
<summary>展开 CSDE、SAMG 和 DCDF 模块结构图</summary>

CSDE 将固定网格卷积分支与局部可变形注意力分支的输出融合。

[![CSDE 的并行卷积与可变形注意力分支](assets/csde.png)](assets/csde.png)

SAMG 结合全局和局部特征，在每个位置为 1×1、3×3、5×5 和 7×7 四种卷积核的响应分配权重。

[![SAMG 的四个卷积分支及全局和局部权重](assets/samg.png)](assets/samg.png)

DCDF 将加权后的 E2、E3、E4 特征对齐到 E3 的分辨率，沿通道拼接，再投影为八通道细节图。

[![DCDF 将三层编码特征对齐到同一网格](assets/dcdf.png)](assets/dcdf.png)

</details>

七组累积消融为：

`baseline -> csde -> samg -> dcdf -> detail_decoder -> selective_skip -> full`

## 训练与推理

默认参考配置：

- Adam；
- 基础学习率 `0.001`；
- 训练 batch size `64`；
- 固定 `100` 轮，默认关闭 early stopping；
- 训练 patch `64×64`；
- 每轮采样 `150000` 个 patch；
- weight decay `0`；
- 5 轮线性 warmup，之后使用带重启的余弦调度；
- Dropout 为 `0.1`。在 [CHASE_DB1 超参数实验](results/paper_sensitivity.csv)中，分别改变 dropout、批大小和学习率，记录每种设置下的准确率；
- 推理 patch `64×64`，stride `16`，推理 mini-batch 默认 `8`；
- patch logits 经 sigmoid 后，在重叠位置平均概率并重构整图，再以 `0.5` 二值化。

损失函数为 FOV 掩码加权的 BCEWithLogits：

```python
loss = (
    F.binary_cross_entropy_with_logits(logits, target, reduction="none") * fov
).sum() / fov.sum()
```

没有额外 Dice、边界、拓扑、类别重加权或深监督损失。

## 论文结果

| 数据集 | SE | SP | ACC | F1 | AUC |
|---|---:|---:|---:|---:|---:|
| DRIVE | 0.8421 | 0.9768 | 0.9704 | 0.8323 | 0.9824 |
| CHASE_DB1 | 0.8600 | 0.9815 | 0.9752 | 0.8102 | 0.9938 |
| STARE | 0.8661 | 0.9812 | 0.9775 | 0.8510 | 0.9895 |
| HRF | 0.8362 | 0.9823 | 0.9711 | 0.8157 | 0.9874 |

上表节选自 Xincheng Li 的学位论文 *Adaptive Context Modelling and Detail-Guided Reconstruction for Retinal Vessel Segmentation*。训练／测试图像数依次为 DRIVE `20/20`、CHASE_DB1 `20/8`、STARE `10/10`、HRF `25/20`，采集视野角度依次为 45°、30°、35°、60°。[完整域内结果](results/paper_results.csv)还列有 mIoU 和 HD95（均值 ± 标准差）。[四个数据集的文献对比表](results/paper_comparisons.csv)逐行注明得分来源和原表编号，各研究的测试集划分有所不同。

<p align="center"><a href="assets/qualitative_examples.png"><img src="assets/qualitative_examples.png" alt="CHASE_DB1 和 HRF 同一区域的 CGDD-Net 预测与人工血管标注" width="590"></a></p>

每行左侧为 CGDD-Net 预测，右侧为同一区域的人工标注。CHASE_DB1 示例中，多条血管在视盘附近汇聚。HRF 示例中，模型分出了近乎垂直的主干，但人工标注中一条连续的细小侧支在预测图中出现了断点。[数据来源与许可](NOTICE)

将细节图从仅送入 D3 改为同时送入 D3、D2、D1 后，DRIVE、CHASE_DB1、STARE 和 HRF 的 F1 分别提高了 0.43、1.11、0.61 和 0.51 个百分点。CHASE_DB1 在这一步取得了[七阶段消融实验](results/paper_ablation.csv)中的最高 F1（0.8197）。

<details>
<summary>展开四个数据集的七阶段 F1 消融曲线</summary>

[![DRIVE、CHASE_DB1、STARE 和 HRF 在七个累积消融阶段的 F1](assets/ablation_f1.png)](assets/ablation_f1.png)

</details>

在[十二个跨数据集迁移方向](results/paper_transfer.csv)上，与在目标数据集训练并在同一批图像上测试的模型相比，F1 下降了 1.85 至 14.29 个百分点。

<p align="center"><a href="assets/transfer_f1.png"><img src="assets/transfer_f1.png" alt="F1 矩阵，行表示训练集，列表示测试集。对角线为域内结果。" width="640"></a></p>

行表示训练集，列表示测试集，带边框的对角线单元格是域内参考值。固定阈值为 0.5 时，DRIVE → CHASE_DB1 的 F1 为 71.44%，反向迁移为 68.94%。

<details>
<summary>展开 ROC/PR 结果与工作点说明</summary>

| 数据集 | ROC AUC | AUPRC |
|---|---:|---:|
| DRIVE | 0.9824 | 0.9231 |
| CHASE_DB1 | 0.9938 | 0.9504 |
| STARE | 0.9895 | 0.9369 |
| HRF | 0.9874 | 0.9084 |

[完整曲线结果](results/paper_curve_areas.csv)包含表 4.9、图 4.7 中的 32 行记录和 64 个面积值。AUPRC 沿用图中定义，不改写为 AP。图 4.8 的 52 个工作点可由对比表的 SE、SP 计算，横纵坐标分别为 `1-SP`、`SE`。

</details>

<details>
<summary>展开跨域案例和其他分割任务结果</summary>

[跨域案例数据](results/paper_transfer_cases.csv)保存图 4.13–4.16 的 60 个单图 IoU，覆盖五种方法和十二个迁移方向。CGDD-Net 在其中八个所示方向取得最高 IoU；STARE → DRIVE 的 UNet3+ 为 0.6417，CGDD-Net 为 0.6158。单图分数不与测试集平均值混用。[消融图内数值](results/paper_ablation_cases.csv)也单独保存。

| 方法 | Chest-Xray mIoU | mDice | ISIC-2018 mIoU | mDice | CVC-ClinicDB mIoU | mDice |
|---|---:|---:|---:|---:|---:|---:|
| U-Net | 0.9303 | 0.9511 | 0.8114 | 0.8298 | 0.7550 | 0.8230 |
| MultiTrans | 0.9274 | 0.9503 | 0.8133 | 0.8321 | 0.7290 | 0.7940 |
| TransUNet | 0.9301 | 0.9535 | 0.8175 | 0.8365 | 0.8160 | 0.8900 |
| DA-TransUNet | 0.9317 | 0.9538 | 0.8278 | 0.8412 | 0.8250 | 0.8950 |
| CGDD-Net | 0.9337 | 0.9552 | 0.8381 | 0.8563 | 0.8501 | 0.8409 |

[表 5.2 数据](results/paper_other_tasks.csv)保留全部 30 个数值。CVC-ClinicDB 的 mDice 最优、次优分别属于 DA-TransUNet 和 TransUNet，CGDD-Net 的 0.8409 保持原值。这些是不同任务的补充结果，不代表眼底模型的零样本跨任务迁移；协议与指标口径见[结果说明](docs/results.md)。

</details>

```bash
python scripts/validate_results.py --output-dir reports
```

该命令校验结果文件，并生成工作点、基线至完整模型增益及单阶段至三阶段 F1 对照，避免重复维护派生表。论文转录数据与本次代码测试、新训练运行的结果分别记录。

## 使用方法

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
python scripts/smoke_test.py
```

训练示例：

```bash
python train.py --config configs/default.json \
  --train-manifest splits/new_drive/train.json \
  --val-manifest splits/new_drive/val.json \
  --data-root ../datasets \
  --output runs/drive_seed42 \
  --device cuda
```

评估示例：

```bash
python evaluate.py \
  --checkpoint runs/drive_seed42/best.pt \
  --manifest splits/new_drive/test.json \
  --data-root ../datasets \
  --output runs/drive_seed42/test \
  --device cuda
```

AUC 使用整图重建后的概率图，SE、SP、ACC 和 F1 使用阈值分割后的二值图。提供视野掩码时，仅评估掩码内的像素。未提供掩码时，评估整张图像。对每项指标，先逐图计算，再对具有有效得分的图像取算术平均。评估还输出精确率、FPR、前景/背景 IoU、二分类 mIoU、AP 和梯形积分 PR 面积。追加 `--boundary-metrics` 可计算以像素为单位的 HD95。NPZ 保存 `probability`、`target` 和 `fov`，同时输出二值预测、逐图 CSV、汇总 JSON 和运行配置。具体定义见[指标说明](docs/results.md#metrics-for-new-evaluations)。

论文实验使用 NVIDIA H200 141 GB。CPU 自动测试覆盖网络、数据流程、检查点和指标计算，最近一次代码验证见 [audit_validation.json](docs/audit_validation.json)。

## 数据与发布

DRIVE、STARE、CHASE_DB1 和 HRF 数据需从原始提供方获取，仓库不重新分发数据。数据划分通过 manifest 明确记录；新生成的实验划分会与论文结果转录区分。

模型参数和当前实现的部分算子统计可通过：

```bash
python scripts/profile_model.py --config configs/default.json --batch-size 64 --height 64 --width 64
```

该命令明确记录 `64×1×64×64` 的前向输入；安装 `.[profile]` 后追加 `--fvcore`，可输出支持算子的计数、每 patch 归一化结果、工具版本及不支持的算子。`--batch-size 1` 用于单 patch。

学位论文表 4.18 报告 CGDD-Net 有 **1.96 M** 个可训练参数，计算量为 **29.96 GFLOPs**。GDF-Net（16.57 M，44.06 G）、MPS-Net（28.63 M，39.69 G）和 WA-Net（29.47 M，38.68 G）采用相同的输入形状和工具测量。CGDD-Net 的 FLOPs 来自另一份记录。详见[十种模型对照表](results/paper_complexity.csv)、[参数量与 FLOPs 散点图](assets/parameters_flops.pdf)和[仓库计算量记录](docs/profile_measured.json)。

[![十种模型的参数量与 FLOPs。CGDD-Net 对应 1.96 M 参数和 29.96 GFLOPs。](assets/parameters_flops.png)](assets/parameters_flops.pdf)

圆点表示 Ma 等人报告的计算量，三角形表示在同一设置下测量的三种模型，菱形表示 CGDD-Net。

`summarize_runs.py` 按数据集和随机种子配对多次训练的结果，默认分析 AUC，使用 `--metric F1` 可分析 F1。输出同时记录所选指标、配对 Wilcoxon 检验和数据集内的 Holm 校正。

仓库许可证、上游工作流归属和第三方许可信息见 `LICENSE`、`NOTICE` 和 `LICENSES/`。
