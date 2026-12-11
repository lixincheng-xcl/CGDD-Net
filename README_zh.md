# Adaptive Context Modelling and Detail-Guided Reconstruction for Retinal Vessel Segmentation

<p align="center"><strong>中文译名</strong> · 面向视网膜血管分割的自适应上下文建模与细节引导重建</p>

<p align="center">
  <a href="https://github.com/lixincheng-xcl"><strong>Xincheng Li</strong></a> 著<br>
  导师 · <a href="https://github.com/zhangxinyu-xyz">Dr. Xinyu Zhang</a><br>
  奥克兰大学计算机科学学院<br>
  人工智能硕士（计算机科学）· COMPSCI 792 学位论文 · 2026 年第二学期
</p>
<p align="center">
  <a href="https://arxiv.org/abs/2610.05078"><img src="https://img.shields.io/badge/Related_preprint-arXiv_2610.05078-b31b1b" alt="相关合著预印本 arXiv:2610.05078"></a>
  <a href="https://github.com/lixincheng-xcl/CGDD-Net/actions/workflows/ci.yml"><img src="https://github.com/lixincheng-xcl/CGDD-Net/actions/workflows/ci.yml/badge.svg?branch=main" alt="主分支 CPU 测试"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue" alt="Apache 2.0 许可证"></a>
</p>
<p align="center">
  <a href="README.md">English</a> · <a href="#论文章节导读">论文章节导读</a> · <a href="#作者贡献">作者贡献</a> · <a href="#研究贡献">研究贡献</a> · <a href="#训练配置">训练配置</a> · <a href="#实验结果">实验结果</a> · <a href="#快速开始">快速开始</a> · <a href="docs/figures.md">论文图集</a> · <a href="#引用">引用</a>
</p>

本仓库是 Xincheng Li 学位论文的配套项目，提供第 3 章提出的上下文引导动态细节建模网络（**CGDD-Net**）的 PyTorch 实现，以及论文用于评估该网络的图件和数值结果。

## 作者贡献

**学位论文。** Xincheng Li 提出 CGDD-Net 的研究构想，独立完成网络设计与实现、实验及结果分析，学位论文导师为 Dr. Xinyu Zhang。论文第 1.5 节“贡献与研究范围”说明了这项分工。

**相关预印本。** 这项学位研究也是三人合著预印本 *CGDD-Net: Context-Guided Dynamic Detail Modeling for Retinal Vessel Segmentation* 的基础。作者依次为 Xincheng Li、Xiaoqi Sheng 和 Xinyu Zhang。第一作者 Xincheng Li 还负责数据整理、方法验证、制图和初稿撰写。Xiaoqi Sheng 负责预印本研究的指导并参与方法设计与验证。Xinyu Zhang 参与研究实施、验证与结果分析。三位作者共同修订稿件，后两位为通讯作者。[公开预印本](https://arxiv.org/abs/2610.05078) · [作者贡献声明](https://arxiv.org/html/2610.05078v1#Sx1)

## 学位论文概述

有些细血管在眼底图像中走向可辨，分割掩膜却会在中间出现断点。学位论文考察解码器在恢复较高分辨率时，直接读取中间编码层的特征能否改善血管重建。CGDD-Net 学习在何处采样和选择多大的卷积核，将三个尺度的编码特征融合为一张八通道细节图，供三个解码阶段分别读取。把直接读取细节图的阶段从一个扩展到三个后，四个数据集的 F1 均有提高。完整模型含 **1,956,802 个可训练参数**。[消融实验记录](results/paper_ablation.csv)

<p align="center">
  <a href="assets/challenge.pdf"><img src="assets/challenge.png" width="760" alt="眼底图像和人工标注展示血管分叉、管径变化与低对比度细血管。右图展示三个解码阶段如何接收细节特征。"></a>
</p>

## 论文章节导读

以下页码采用论文正文的印刷页码。

| 论文位置 | 仓库中的对应材料 |
| --- | --- |
| 第 1 章，图 1.1、第 1.5 节（第 4–6 页） | [血管示例与共享细节引导的研究动机](docs/figures.md#retinal-vessel-challenges) |
| 第 3 章，第 3.2–3.6 节（第 18–24 页） | [图 3.1–3.4：总架构及三个模块](docs/figures.md#architecture) · [PyTorch 网络实现](cgddnet/model.py) |
| 第 4 章，表 4.4（第 35 页）及图 4.3–4.6（第 37–40 页） | [域内评估指标](results/paper_results.csv) · [四个数据集的分割对比](docs/figures.md#segmentation-comparisons) |
| 第 4 章，表 4.5–4.8（第 37–40 页） | [CGDD-Net 与 13 种已发表方法在 DRIVE、CHASE_DB1、STARE、HRF 上的指标对比](#与已发表方法的指标对比) |
| 第 4 章，表 4.10–4.14（第 44–48 页）及表 4.16（第 50 页） | [七阶段消融与一阶段、三阶段引导对比](results/paper_ablation.csv) · [十二个方向的跨域迁移](results/paper_transfer.csv) |
| 第 5 章，表 5.2（第 67 页） | [补充分割任务与评估结果](results/paper_other_tasks.csv) |

## 研究贡献

完整模型在五个分辨率上编码眼底图像块。中间三个编码阶段 E2、E3、E4 提供一张共享细节图，供三个解码阶段读取。解码器还保留两条直接跳跃连接，分别从 E4 获取深层上下文，从 E1 获取原始分辨率的特征以辅助定位。[编码器与解码器实现](cgddnet/model.py#L347)

[![CGDD-Net 整体架构。中间三个编码阶段产生共享细节图，E4 和 E1 则分别通过深层和浅层跳跃连接向解码器传递特征。](assets/architecture.png)](assets/architecture.pdf)

### CSDE · 根据血管形态调整采样位置

上下文引导的尺度自适应可变形编码包含两条并行分支。固定网格卷积提取邻近的边缘信息。另一条分支使用四个注意力头，从不同间距的网格出发学习采样偏移，以利用血管弯曲处或分叉附近的特征。两路结果融合后，再与输入做残差相加。[CSDE 实现](cgddnet/model.py#L113)

[![CSDE 将输入送入局部卷积分支和可变形注意力分支。两路输出拼接、投影后，与输入相加。](assets/csde.png)](assets/csde.pdf)

将卷积编码块替换为 CSDE 后，四个数据集的 F1 均有提高。DRIVE 的敏感度从 0.7537 升至 0.7974，提高 4.37 个百分点。HRF 的 F1 从 0.7755 升至 0.7862，敏感度则从 0.8071 降至 0.7999。[各数据集的 F1 变化](#各模块的消融结果)

### SAMG · 在每个位置选择感受野

空间自适应多核门控用 1×1、3×3、5×5、7×7 四种卷积核处理同一张中间特征图。全局门控利用整个图像块的信息，局部门控利用当前位置的邻域，两者共同确定每个位置的四个混合权重。因此，相邻的细侧支和粗主干可以采用不同的卷积分支组合。[SAMG 实现](cgddnet/model.py#L162)

[![SAMG 将同一特征图送入四个不同大小的卷积分支。全局和局部门控在每个位置生成四个经 softmax 归一化的权重，再对分支输出加权求和。](assets/samg.png)](assets/samg.pdf)

首次引入 SAMG 时，只对 E3 做门控，并将结果投影到 D3。这一步使四个数据集的血管检出率都提高了。STARE 的敏感度增幅最大，从 0.7965 升至 0.8431（提高 4.66 个百分点），F1 提高 1.02 个百分点，特异度下降 0.71 个百分点。[各数据集的 F1 变化](#各模块的消融结果)

### DCDF · 在三个解码分辨率上复用细节

动态跨尺度细节融合将门控后的 E2 特征下采样、E4 特征上采样，使两者与 E3 的网格对齐。三路特征分别投影后拼接，再融合为四分之一分辨率的八通道细节图。D3、D2、D1 各自学习对同一张图的投影，分别用于四分之一、二分之一和原始分辨率的重建。[DCDF 实现](cgddnet/model.py#L189) · [解码器投影](cgddnet/model.py#L318)

[![DCDF 将 E2 下采样、保留 E3 网格并将 E4 上采样。三路特征对齐后经过通道投影与融合，形成一张共享细节图。](assets/dcdf.png)](assets/dcdf.pdf)

加入门控后的 E2、E4 并与 E3 融合后，四个数据集的 ROC AUC 均有提高。此时仍只有 D3 接收细节图。DRIVE、CHASE_DB1 和 HRF 的 F1 随之提高。STARE 的 ROC AUC 从 0.9817 升至 0.9859，在 0.5 阈值下的 F1 则从 0.8373 降至 0.8363。[各数据集的 F1 变化](#各模块的消融结果)

### 检验哪些解码阶段需要直接读取细节

核心消融保持编码器和细节图构建方式一致，先只向 D3 提供细节，再让 D2 和 D1 也直接读取同一张图。后者在公开实现中多出 560 个可训练参数，因此这组对照衡量的是新增路径、投影和融合输入的共同作用。另设的跨域实验在一个数据集上训练，再分别在其余三个数据集上测试，以考察模型的迁移表现。[消融配置](docs/architecture.md#cumulative-ablations) · [实验结果](#实验结果)

### 各模块的消融结果

下表给出每一步相对前一配置的血管 F1 变化，单位为**百分点**。同一数据集的各配置沿用相同的数据划分、训练流程和评估规则。每个差值对应本行所列改动的共同效果。[学位论文表 4.10–4.14 的消融记录](results/paper_ablation.csv)

| 相对前一配置的改动 | DRIVE | CHASE_DB1 | STARE | HRF |
| :--- | ---: | ---: | ---: | ---: |
| 用 CSDE 替换卷积编码块 | +0.64 | +0.18 | +1.10 | +1.07 |
| 用 SAMG 对 E3 做门控，并将结果投影到 D3 | +0.62 | +0.04 | +1.02 | +0.83 |
| 加入门控后的 E2、E4，用 DCDF 融合三个尺度，送入 D3 | +0.57 | +0.23 | −0.10 | +0.27 |
| 让 D2 和 D1 也直接读取同一张细节图 | +0.43 | +1.11 | +0.61 | +0.51 |

## 训练配置

论文表 4.3（第 32 页）给出了视网膜血管分割实验的设置。完整网络使用同一个 Adam 优化器训练 100 轮，下表的两个阶段描述这次训练中学习率的变化。

| 配置项 | CGDD-Net |
| :--- | :--- |
| GPU | NVIDIA H200 |
| 显存容量 | 141 GB |
| 训练输入尺寸 | 64 × 64 像素的灰度图块，每批 64 块，每轮采样 150,000 块 |
| 测试输入尺寸 | 64 × 64 像素的灰度滑窗，步长 16 像素，每批 8 个窗口。将重叠区域的预测概率取平均，重建原始尺寸的分割图。 |
| 优化器 | Adam，权重衰减为 0 |
| 第一阶段训练 | 第 1–5 轮，线性预热 |
| 第一阶段学习率 | 从 0.0001 线性升至基础学习率 0.001 |
| 第二阶段训练 | 第 6–100 轮，采用带热重启的余弦退火 |
| 第二阶段学习率 | 每个周期从 0.001 开始，按余弦曲线向 0 下降。首个周期为 20 轮，每次重启后周期长度翻倍。 |
| 可训练参数量（Params） | 1,956,802（约 196 万） |
| 计算量（FLOPs） | 29.96 GFLOPs，来自论文表 4.18（第 57 页）的独立测量。原始记录未注明该次测量的输入尺寸和计数规则。 |

[默认配置](configs/default.json) · [学习率调度实现](cgddnet/schedule.py) · [论文计算量对比](results/paper_complexity.csv)

## 实验结果

[与已发表方法的指标对比](#与已发表方法的指标对比) · [分割效果对比](#分割效果对比) · [各模块的消融结果](#各模块的消融结果) · [消融曲线](#哪些解码阶段受益于直接细节引导) · [跨域热力图](#模型迁移到新数据集后表现如何)

### 域内视网膜血管分割

下表列出学位论文表 4.4 的七项指标。血管 F1、敏感度、特异度和准确率均在眼底有效视野内按 0.5 阈值计算，ROC AUC 使用连续的血管预测概率。这五项指标均先逐图计算，再对测试图像等权平均。箭头表示指标的优劣方向。[各数据集结果](results/paper_results.csv)

| 评估指标 | DRIVE | CHASE_DB1 | STARE | HRF |
| :--- | ---: | ---: | ---: | ---: |
| 血管 F1（Dice）↑ | 0.8323 | 0.8102 | 0.8510 | 0.8157 |
| 平均交并比（mIoU）↑ | 0.7128 | 0.6810 | 0.7406 | 0.6888 |
| 敏感度（召回率）↑ | 0.8421 | 0.8600 | 0.8661 | 0.8362 |
| 特异度 ↑ | 0.9768 | 0.9815 | 0.9812 | 0.9823 |
| 准确率 ↑ | 0.9704 | 0.9752 | 0.9775 | 0.9711 |
| ROC AUC ↑ | 0.9824 | 0.9938 | 0.9895 | 0.9874 |
| HD95 ↓（均值 ± 标准差） | 3.48 ± 1.88 | 10.40 ± 3.70 | 3.52 ± 2.49 | 3.76 ± 1.93 |

HD95 用边界距离的第 95 百分位数描述预测血管轮廓与人工标注的偏差。历史记录未注明 HD95 的距离单位和两个方向的合并方式，也未注明 mIoU 采用的类别集合和图像权重。[指标定义](docs/results.md)

**误检、漏检与精确率–召回率曲线面积**

| 派生指标 | DRIVE | CHASE_DB1 | STARE | HRF |
| :--- | ---: | ---: | ---: | ---: |
| 误检率 ↓（1 − 特异度） | 0.0232 | 0.0185 | 0.0188 | 0.0177 |
| 漏检率 ↓（1 − 敏感度） | 0.1579 | 0.1400 | 0.1339 | 0.1638 |
| AUPRC ↑（拟合估算） | 0.9231 | 0.9504 | 0.9369 | 0.9084 |

在 0.5 阈值下，误检率表示背景像素中被判为血管的比例，漏检率表示血管像素中未被检出的比例。论文表 4.9 的 AUPRC 由拟合的 ROC 曲线和各数据集估计的血管像素占比推算得到。对新检查点进行评估时，可用保存的预测概率计算平均精确率（AP）。[曲线面积记录](results/paper_curve_areas.csv) · [评估输出](docs/results.md#metrics-for-new-evaluations)

### 与已发表方法的指标对比

学位论文表 4.5–4.8 比较了 CGDD-Net 和 13 种已发表方法。U-Net 至 AttUKAN 的 12 行取自 AttUKAN 研究，DSAE-Net 一行取自其原文表 3，CGDD-Net 一行取自学位论文表 4.4。[AttUKAN 原文](https://doi.org/10.1016/j.imavis.2025.105729) · [DSAE-Net 原文](https://doi.org/10.3390/jimaging11090306) · [逐行数据与来源表号](results/paper_comparisons.csv)

各研究采用的测试集有所不同。CHASE_DB1 上，CGDD-Net、AttUKAN 和 DSAE-Net 分别使用 8、14 和 6 张测试图像。HRF 上，CGDD-Net 使用 20 张，AttUKAN 使用 15 张。DSAE-Net 在 DRIVE 上采用五折交叉验证。下表排名依据各研究在相应协议下报告的分数。

ACC、SE、SP 依次表示准确率、敏感度和特异度。沿用论文的排名范围，仅加粗 ACC、SE、SP、F1、ROC AUC 五列中各自的最高值。mIoU 和 HD95 保留原文数值。HD95 越低越好，± 后为原文报告的标准差。破折号（—）表示原文未报告该项。

[DRIVE](#drive-表-45) · [CHASE_DB1](#chase_db1-表-46) · [STARE](#stare-表-47) · [HRF](#hrf-表-48)

#### DRIVE (表 4.5)

CGDD-Net 的血管 F1 为 0.8323，排名第一，比第二名 AttUKAN（0.8250）高 0.73 个百分点。

| 方法 | 年份 | ACC ↑ | SE ↑ | SP ↑ | F1 ↑ | mIoU ↑ | HD95 ↓ | ROC AUC ↑ |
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

#### CHASE_DB1 (表 4.6)

CGDD-Net 的血管 F1 为 0.8102，排名第三，分别比 DSAE-Net（0.8146）和 AttUKAN（0.8134）低 0.44 和 0.32 个百分点。CGDD-Net 的敏感度（0.8600）和 ROC AUC（0.9938）均为表中最高。

| 方法 | 年份 | ACC ↑ | SE ↑ | SP ↑ | F1 ↑ | mIoU ↑ | HD95 ↓ | ROC AUC ↑ |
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

#### STARE (表 4.7)

CGDD-Net 的血管 F1 为 0.8510，排名第一，比第二名 DSAE-Net（0.8192）高 3.18 个百分点，是 CGDD-Net 在四个数据集上最大的 F1 领先幅度。

| 方法 | 年份 | ACC ↑ | SE ↑ | SP ↑ | F1 ↑ | mIoU ↑ | HD95 ↓ | ROC AUC ↑ |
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

#### HRF (表 4.8)

CGDD-Net 的血管 F1 为 0.8157，排名第一，比第二名 AttUKAN（0.8021）高 1.36 个百分点。

| 方法 | 年份 | ACC ↑ | SE ↑ | SP ↑ | F1 ↑ | mIoU ↑ | HD95 ↓ | ROC AUC ↑ |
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

### 分割效果对比

每张图展示十种方法在同一张眼底图像上的预测，各方法均放大相同的两处区域。局部误差图中，**绿色**表示正确检出的血管，**黄色**表示误检，**红色**表示漏检，**黑色**表示正确识别的背景。图中的 MIoU 是该图像上血管与背景两类 IoU 的平均值。点击图片可查看完整 PDF。

**末栏的模型标注。** 四张图均沿用学位论文原图，右下角标为“CGDD-Net (Ours)”。该栏的掩膜和两幅局部图与归档中名为 `FSGNet` 的源图逐像素一致，目前无法核实生成它们的模型检查点。[图件来源记录](docs/figures.md#segmentation-comparisons)

[DRIVE](#drive) · [CHASE_DB1](#chase_db1) · [STARE](#stare) · [HRF](#hrf)

#### DRIVE

样本 `01`。左侧放大区是血管分叉，右侧是一条细支汇入主干的位置。沿着红色像素可以看到各方法在哪一段漏掉了血管。

[![DRIVE 样本 01。十种方法的血管掩膜，以及分叉和细支汇入主干处的局部误差图。](assets/qualitative_drive.png)](assets/qualitative_drive.pdf)

#### CHASE_DB1

样本 `Image_08L`。第一处放大区沿一条倾斜的粗血管展开，第二处是两条不同管径血管的交汇处。对照同一侧边缘，可以看出各方法对血管宽度的判断差异。

[![CHASE_DB1 样本 Image_08L。十种方法在同一条斜行血管和不同管径血管交汇处的预测对比。](assets/qualitative_chase.png)](assets/qualitative_chase.pdf)

#### STARE

样本 `im0162`。左侧放大区沿一条弯曲血管展开，右侧可辨认出几条相邻的细支，便于观察各方法预测的血管是否连续。

[![STARE 样本 im0162。十种方法的掩膜及弯曲血管、相邻细小分支的局部放大图。](assets/qualitative_stare.png)](assets/qualitative_stare.pdf)

#### HRF

样本 `09_dr`。左侧放大区是一条紧邻粗血管的细支，右侧展示从主干分出的小支。红色像素标出了预测漏掉的血管段。

[![HRF 样本 09_dr。十种方法的掩膜及两处粗血管旁细小分支的局部放大图。](assets/qualitative_hrf.png)](assets/qualitative_hrf.pdf)

### 哪些解码阶段受益于直接细节引导？

[![四个数据集在七个累积配置下的 F1 折线图。CHASE_DB1 在第五步达到 81.97%，其余三个数据集在完整模型处达到峰值。](assets/ablation_f1.png)](assets/ablation_f1.png)

每条线展示一个数据集在七个配置下的表现，纵轴是 F1 百分数。第四个点和第五个点对应单阶段引导和三阶段引导。CHASE_DB1 在这一步的增幅最大，F1 从 0.8086 升至 0.8197。[完整消融记录](results/paper_ablation.csv)

<details>
<summary>查看七个配置的 F1（0–1，粗体为每列最高值）</summary>

| 累积配置 | DRIVE | CHASE_DB1 | STARE | HRF |
| :--- | ---: | ---: | ---: | ---: |
| 卷积编码器–解码器基线 | 0.8075 | 0.8041 | 0.8161 | 0.7755 |
| 引入 CSDE 编码器 | 0.8139 | 0.8059 | 0.8271 | 0.7862 |
| 在 E3 引入 SAMG，向 D3 提供细节 | 0.8201 | 0.8063 | 0.8373 | 0.7945 |
| 用 DCDF 融合 E2 至 E4，向 D3 提供细节 | 0.8258 | 0.8086 | 0.8363 | 0.7972 |
| 将直接引导扩展到 D2 和 D1 | 0.8301 | **0.8197** | 0.8424 | 0.8023 |
| 直接跳跃连接仅保留 E4 和 E1 | 0.8314 | 0.8138 | 0.8507 | 0.8105 |
| 完整模型，在 D3 加入十字交叉注意力 | **0.8323** | 0.8102 | **0.8510** | **0.8157** |

</details>

CHASE_DB1 的曲线在三阶段引导处达到峰值（F1 为 0.8197）。随后两项改动将敏感度从 0.8532 提高到 0.8600，F1 则降至 0.8102。这些增益来自逐图指标的平均值。增益在不同训练随机种子下是否稳定，以及主要来自哪类管径的血管，仍有待验证。

### 模型迁移到新数据集后表现如何？

[![跨数据集 F1 热力图。行是训练集，列是测试集，方框标出域内参考值。CHASE_DB1 训练、DRIVE 测试的 F1 为 68.94%。](assets/transfer_f1.png)](assets/transfer_f1.png)

按行找到训练集，再按列找到测试集。每个模型保持源域训练后的权重、预处理和 0.5 阈值。色块中的数值为 F1 百分数。将非对角单元格与**同一列**带边框的对角单元格比较，可读出相同测试图像上的迁移损失。[迁移结果与差值](results/paper_transfer.csv) · [单图对比记录](results/paper_transfer_cases.csv)

<details>
<summary>查看十二个迁移方向和四个域内参考值（F1，%）</summary>

| 训练集 ↓ / 测试集 → | DRIVE | CHASE_DB1 | STARE | HRF |
| :--- | ---: | ---: | ---: | ---: |
| DRIVE | **83.23** | 71.44 | 82.49 | 77.61 |
| CHASE_DB1 | 68.94 | **81.02** | 76.61 | 79.06 |
| STARE | 78.35 | 72.08 | **85.10** | 78.58 |
| HRF | 79.96 | 74.28 | 83.25 | **81.57** |

</details>

降幅最小的方向是 HRF → STARE，F1 为 83.25%，比域内的 85.10% 低 **1.85 个百分点**。降幅最大的是 CHASE_DB1 → DRIVE，F1 下降 **14.29 个百分点**，敏感度也从 84.21% 降至 55.39%。

### 补充实验

- **训练设置敏感性。** 在 CHASE_DB1 上，分别改变 dropout、图块批大小或学习率时，准确率介于 0.9722 至 0.9752。三项参考设置依次为 0.1、64 和 0.001。[参数扫描结果](results/paper_sensitivity.csv)
- **计算开销。** 完整模型约含 196 万个可训练参数。学位论文记录的 CGDD-Net 计算量为 29.96 GFLOPs，来自单独一次计算量统计。对照表为每种方法注明了数据来源。[模型规模与计算量](results/paper_complexity.csv)
- **其他分割任务。** 学位论文还报告了 Chest-Xray、ISIC-2018 和 CVC-ClinicDB 三项任务上的实验，并保留五种方法的 mIoU 和 mDice。原始任务划分和指标平均方式尚无可用记录。[其他任务结果](results/paper_other_tasks.csv) · [指标说明](docs/results.md)

## 快速开始

### 1. 安装与环境检查

环境要求为 Python 3.10+、PyTorch 2.2+。以下命令使用 CPU 和合成图像进行短程训练、断点恢复和评估，可用于确认安装成功。

```bash
git clone https://github.com/lixincheng-xcl/CGDD-Net.git
cd CGDD-Net
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python scripts/smoke_test.py
```

### 2. 准备 HRF 数据

在 **High-Resolution Fundus（HRF）** 数据集页面的 *Segmentation Dataset* 小节中选择 “Download the whole dataset”。将 `all.zip` 解压到以下目录，包内 45 个病例的文件名可直接用于本项目。[HRF 数据集](https://www5.cs.fau.de/research/data/fundus-images/) · [全部数据集与划分协议](docs/data_protocol.md)

```bash
python -m zipfile -e ~/Downloads/all.zip ../datasets/HRF
```

```text
../datasets/HRF/
├── images/     01_h.jpg, …
├── manual1/    01_h.tif, …
└── mask/       01_h_mask.tif, …
```

以下命令按 HRF 的三个类别分层，生成 27 张训练、9 张验证、9 张测试的新划分。论文报告的 HRF 结果采用 25 张训练、20 张测试的划分。

```bash
python scripts/prepare_data.py generate --dataset HRF --strategy holdout \
  --data-root ../datasets --output splits/new_hrf --ratios 0.6 0.2 0.2 --seed 42
python scripts/prepare_data.py validate --data-root ../datasets \
  --train splits/new_hrf/train.json --val splits/new_hrf/val.json --test splits/new_hrf/test.json
```

### 3. 训练与评估

使用参考配置训练，再用验证集上表现最好的检查点评估测试集。目前尚未发布各数据集的预训练权重。[参考配置](configs/default.json)

```bash
python train.py --config configs/default.json --data-root ../datasets \
  --train-manifest splits/new_hrf/train.json --val-manifest splits/new_hrf/val.json \
  --output runs/hrf

python evaluate.py --checkpoint runs/hrf/best.pt --manifest splits/new_hrf/test.json \
  --data-root ../datasets --output runs/hrf/test
```

推理时以 16 像素为步长滑动 64×64 窗口，对重叠区域的概率取平均。评估目录中的 `predictions/` 保存概率图与二值掩膜，`per_image.csv` 和 `summary.json` 分别保存逐图指标与汇总结果。

### 查看实现与复核实验汇总

公开代码包含重复图像与受试者跨划分重叠检查、眼底有效视野内的掩膜损失，以及从图像块概率重建整幅预测的流程。评估时会保存检查点和数据清单的哈希值，便于追溯逐图结果。[数据协议](docs/data_protocol.md) · [训练代码](train.py) · [推理代码](cgddnet/inference.py) · [评估入口](evaluate.py)

第一条命令核对已报告的结果表并计算各消融阶段间的 F1 变化，第二条统计公开模型的参数量，最后一条运行软件测试。

```bash
python scripts/validate_results.py --output-dir reports
python scripts/profile_model.py --batch-size 1 --height 64 --width 64
python -m pytest -q
```

## 动态

- **2026 年 12 月 9 日**　首页补全了 CSDE、SAMG、DCDF 结构图、四个数据集上的十种方法分割示例、消融 F1 曲线和跨域迁移矩阵。
- **2026 年 10 月 4 日**　CGDD-Net 预印本发布于 arXiv。[阅读相关预印本](https://arxiv.org/abs/2610.05078)

## 致谢与许可

训练和评估流程参考了 VesselSeg-Pytorch。本项目软件采用 Apache 2.0 许可证。眼底图像和人工标注的使用条件由各数据集提供方规定。[VesselSeg-Pytorch](https://github.com/lee-zq/VesselSeg-Pytorch) · [软件许可证](LICENSE) · [数据与图件来源](NOTICE)

## 引用

引用本页的学位研究、图表或章节时，可使用下方的学位论文条目。三人合著预印本另列于其后。[仓库引用信息](CITATION.cff)

### 学位论文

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

### 相关 arXiv 预印本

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
