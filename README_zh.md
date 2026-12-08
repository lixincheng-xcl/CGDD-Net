# CGDD-Net：用于视网膜血管分割的上下文引导动态细节建模网络

<p align="center">
  <a href="https://github.com/lixincheng-xcl"><strong>Xincheng Li</strong></a><sup>1</sup> ·
  <strong>Xiaoqi Sheng</strong><sup>2</sup> ·
  <a href="https://github.com/zhangxinyu-xyz"><strong>Xinyu Zhang</strong></a><sup>1</sup><br>
  <sup>1</sup> 奥克兰大学计算机科学学院<br>
  <sup>2</sup> 华南理工大学未来技术学院
</p>
<p align="center">
  <a href="https://arxiv.org/abs/2610.05078"><img src="https://img.shields.io/badge/arXiv-2610.05078-b31b1b" alt="阅读 arXiv 预印本"></a>
  <a href="https://github.com/lixincheng-xcl/CGDD-Net/actions/workflows/ci.yml"><img src="https://github.com/lixincheng-xcl/CGDD-Net/actions/workflows/ci.yml/badge.svg?branch=main" alt="主分支 CPU 测试"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue" alt="Apache 2.0 许可证"></a>
</p>
<p align="center">
  <a href="README.md">English</a> · <a href="#作者贡献">作者贡献</a> · <a href="#研究贡献">研究贡献</a> · <a href="#实验结果">实验结果</a> · <a href="#快速开始">快速开始</a> · <a href="docs/figures.md">论文图集</a> · <a href="#引用">引用</a>
</p>

## 作者贡献

**Xincheng Li（第一作者）**提出了 CGDD-Net 的研究构想。在奥克兰大学的学位论文研究中，他独立完成了网络设计与实现，开展实验并分析结果。在三人合著的预印本中，他还负责数据整理、方法验证、图表制作和论文初稿撰写。

**Xiaoqi Sheng** 负责预印本研究的指导，并参与方法设计与验证。**Xinyu Zhang** 是 Xincheng Li 的学位论文导师，在预印本中参与研究实施、验证与结果分析。三位作者共同审阅并修订了稿件，Xiaoqi Sheng 和 Xinyu Zhang 为通讯作者。[预印本作者贡献声明（CRediT）](https://arxiv.org/html/2610.05078v1#Sx1)

## 摘要

在眼底图像的血管分叉处，粗大的主干和微弱的侧支可能只相隔几个像素。CGDD-Net 关注的是，解码器在逐步恢复图像分辨率时，怎样同时保留识别这两类血管所需的信息。网络学习采样位置和各尺度特征的权重，将融合后的细节图直接送入三个解码阶段。完整模型含 **1,956,802 个可训练参数**。[公开预印本](https://arxiv.org/abs/2610.05078)

<p align="center">
  <a href="assets/challenge.pdf"><img src="assets/challenge.png" width="760" alt="眼底图像和人工标注展示血管分叉、管径变化与低对比度细血管。右图展示三个解码阶段如何接收细节特征。"></a>
</p>

## 研究贡献

**1. 根据血管形态和局部尺度选择特征。** 上下文引导的尺度自适应可变形编码（CSDE）将固定网格卷积与可学习偏移的注意力采样结合，使特征提取可以利用血管弯曲或分叉处的邻域信息。空间自适应多核门控（SAMG）再为 1×1、3×3、5×5、7×7 四个卷积分支逐位置分配权重。[CSDE 结构图](assets/csde.pdf) · [SAMG 结构图](assets/samg.pdf) · [编码与门控实现](cgddnet/model.py#L113)

**2. 构建一张细节图，供三个分辨率的解码阶段复用。** 动态跨尺度细节融合（DCDF）将门控后的 E2、E3、E4 特征对齐到输入的四分之一分辨率，融合为八通道细节图。D3、D2、D1 各自学习对这张图的投影，分别用于四分之一、二分之一和原始分辨率的重建。解码器还保留 E4 的深层跳跃连接以传递上下文，以及 E1 的浅层跳跃连接以辅助定位。[DCDF 结构图](assets/dcdf.pdf) · [融合与解码器实现](cgddnet/model.py#L189)

[![CGDD-Net 整体架构。三个编码阶段的特征汇入共享细节图，解码阶段 D3、D2 和 D1 分别读取该图。](assets/architecture.png)](assets/architecture.pdf)

**3. 检验哪些解码阶段需要直接读取细节。** 核心消融保持编码器和细节图构建方式一致，先只向 D3 提供细节，再让 D2 和 D1 也直接读取同一张图。后者在公开实现中多出 560 个可训练参数，因此这组对照衡量的是新增路径、投影和融合输入的共同作用。另设的跨域实验在一个数据集上训练，再分别在其余三个数据集上测试，以考察模型的迁移表现。[消融配置](docs/architecture.md#cumulative-ablations) · [实验结果](#实验结果)

## 实验结果

### 域内视网膜血管分割

下表为论文报告的域内分割结果。每个指标先在单张测试图像上计算，再对图像取平均。F1、敏感度、特异度和准确率均在眼底有效视野内按 0.5 阈值计算，ROC AUC 使用血管预测概率。[各数据集结果](results/paper_results.csv) · [指标定义](docs/results.md)

| 数据集 | F1 | ROC AUC | 敏感度 | 特异度 | 准确率 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| DRIVE | 0.8323 | 0.9824 | 0.8421 | 0.9768 | 0.9704 |
| CHASE_DB1 | 0.8102 | 0.9938 | 0.8600 | 0.9815 | 0.9752 |
| STARE | 0.8510 | 0.9895 | 0.8661 | 0.9812 | 0.9775 |
| HRF | 0.8157 | 0.9874 | 0.8362 | 0.9823 | 0.9711 |

每个数据集的文献对照表均收录 13 种对比方法。CGDD-Net 的 F1 在 DRIVE、STARE、HRF 三张表中最高。在 CHASE_DB1 上，CGDD-Net 的 F1 为 0.8102，位列第三，前两位是 DSAE-Net（0.8146）和 AttUKAN（0.8134）。各项对比结果沿用原研究的评估协议。[对比表与数据来源](results/paper_comparisons.csv)

[![十种方法在同一张 DRIVE 图像上的分割结果。每种预测均展示两处放大区域，CGDD-Net 位于右下角。](assets/qualitative_drive.png)](assets/qualitative_drive.pdf)

**DRIVE 单图示例。** 绿色表示正确检出的血管像素，红色表示漏检，黄色表示误检。图中的分数仅对应这张图像。两处放大区域便于观察各方法在血管分叉附近的差异。

### 哪些解码阶段受益于直接细节引导？

下表列出七个累积消融阶段的 F1。比较第四行与第五行，增加 D2 和 D1 的直接细节引导后，DRIVE、CHASE_DB1、STARE 和 HRF 的 F1 分别提高 **0.43、1.11、0.61 和 0.51 个百分点**。[完整消融记录](results/paper_ablation.csv)

| 累积配置 | DRIVE | CHASE_DB1 | STARE | HRF |
| :--- | ---: | ---: | ---: | ---: |
| 卷积编码器–解码器基线 | 0.8075 | 0.8041 | 0.8161 | 0.7755 |
| 引入 CSDE 编码器 | 0.8139 | 0.8059 | 0.8271 | 0.7862 |
| 在 E3 引入 SAMG，向 D3 提供细节 | 0.8201 | 0.8063 | 0.8373 | 0.7945 |
| 用 DCDF 融合 E2 至 E4，向 D3 提供细节 | 0.8258 | 0.8086 | 0.8363 | 0.7972 |
| 将直接引导扩展到 D2 和 D1 | 0.8301 | **0.8197** | 0.8424 | 0.8023 |
| 直接跳跃连接仅保留 E4 和 E1 | 0.8314 | 0.8138 | 0.8507 | 0.8105 |
| 完整模型，在 D3 加入十字交叉注意力 | **0.8323** | 0.8102 | **0.8510** | **0.8157** |

粗体标出每列最高 F1。在 CHASE_DB1 上，三个阶段首次同时接收细节引导时，F1 达到峰值 **0.8197**。随后两项改动将敏感度从 0.8532 提高到 0.8600，F1 则降至 0.8102。这些增益来自逐图指标的平均值。增益在不同训练随机种子下是否稳定，以及主要来自哪类管径的血管，仍有待验证。

### 模型迁移到新数据集后表现如何？

每个模型只在一个源数据集上训练，随后保持权重、预处理和 0.5 阈值，对另外三个数据集逐一测试。表中单位为 **F1 百分数**，粗体对角线给出在同一组测试图像上使用目标域训练所得的参考值。[迁移结果与差值](results/paper_transfer.csv) · [单图对比记录](results/paper_transfer_cases.csv)

| 训练集 ↓ / 测试集 → | DRIVE | CHASE_DB1 | STARE | HRF |
| :--- | ---: | ---: | ---: | ---: |
| DRIVE | **83.23** | 71.44 | 82.49 | 77.61 |
| CHASE_DB1 | 68.94 | **81.02** | 76.61 | 79.06 |
| STARE | 78.35 | 72.08 | **85.10** | 78.58 |
| HRF | 79.96 | 74.28 | 83.25 | **81.57** |

降幅最小的方向是 HRF → STARE，F1 为 83.25%，比域内的 85.10% 低 **1.85 个百分点**。降幅最大的是 CHASE_DB1 → DRIVE，F1 下降 **14.29 个百分点**，敏感度也从 84.21% 降至 55.39%。

### 补充实验

- **固定阈值下的检出与误检。** 在 0.5 阈值下，先对各测试图像计算指标，再在各数据集内取平均，四个数据集的血管检出率为 83.62% 至 86.61%，背景像素误检率为 1.77% 至 2.32%。仓库另收录八种方法在四个数据集上的 ROC 和精确率–召回率曲线面积。[曲线面积记录](results/paper_curve_areas.csv) · [指标定义](docs/results.md)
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

- **2026 年 12 月 9 日**　图集新增网络结构图和十种方法在同一张 DRIVE 图像上的分割对比，均可查看 PDF 原图。
- **2026 年 10 月 4 日**　CGDD-Net 预印本发布于 arXiv。[阅读论文](https://arxiv.org/abs/2610.05078)

## 致谢与许可

训练和评估流程参考了 VesselSeg-Pytorch。本项目软件采用 Apache 2.0 许可证。眼底图像和人工标注的使用条件由各数据集提供方规定。[VesselSeg-Pytorch](https://github.com/lee-zq/VesselSeg-Pytorch) · [软件许可证](LICENSE) · [数据与图件来源](NOTICE)

## 引用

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
