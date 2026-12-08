# CGDD-Net：用于视网膜血管分割的上下文引导动态细节建模网络

<p align="center">
  <a href="assets/challenge.pdf"><img src="assets/challenge.png" width="760" alt="眼底图像和人工标注展示血管分叉、管径变化与低对比度细血管。右图展示三个解码阶段如何接收细节特征。"></a>
</p>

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
  <a href="README.md">English</a> · <a href="#实验结果">实验结果</a> · <a href="#快速开始">快速开始</a> · <a href="docs/figures.md">论文图集</a> · <a href="#引用">引用</a>
</p>

## 动态

- **2026 年 12 月 9 日**　图集新增网络结构图和十种方法在同一张 DRIVE 图像上的分割对比，均可查看 PDF 原图。
- **2026 年 10 月 4 日**　CGDD-Net 预印本发布于 arXiv。[阅读论文](https://arxiv.org/abs/2610.05078)

## 摘要

眼底图像中的细血管与背景对比度低，管径也可能在几个像素内发生变化。CGDD-Net 学习沿血管在哪里采样，以及在每个位置采用多大的感受野。网络将三个编码尺度的特征融合为一张八通道细节特征图，在三个解码阶段分别投影，使模型逐步恢复分割分辨率时仍能直接利用细节。完整模型含 **1,956,802 个可训练参数**。

[![CGDD-Net 整体架构。三个编码阶段的特征汇入共享细节图，解码阶段 D3、D2 和 D1 分别读取该图。](assets/architecture.png)](assets/architecture.pdf)

| 模块 | 作用 |
| --- | --- |
| [CSDE](assets/csde.pdf) · 上下文引导的尺度自适应可变形编码 | 将固定网格卷积与局部注意力结合，由模型学习注意力的采样位置。 |
| [SAMG](assets/samg.pdf) · 空间自适应多核门控 | 在每个空间位置为 1×1、3×3、5×5 和 7×7 四个卷积分支分配权重。 |
| [DCDF](assets/dcdf.pdf) · 动态跨尺度细节融合 | 将 E2、E3、E4 的特征对齐到 E3 的分辨率，再融合为共享细节图。 |

[网络结构与 PyTorch 接口](docs/architecture.md)

## 实验结果

下表为论文报告的域内分割结果。每个指标先在单张测试图像上计算，再对图像取平均。F1、敏感度、特异度和准确率均在眼底有效视野内按 0.5 阈值计算，ROC AUC 使用血管预测概率。[各数据集结果](results/paper_results.csv) · [指标定义](docs/results.md)

| 数据集 | F1 | ROC AUC | 敏感度 | 特异度 | 准确率 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| DRIVE | 0.8323 | 0.9824 | 0.8421 | 0.9768 | 0.9704 |
| CHASE_DB1 | 0.8102 | 0.9938 | 0.8600 | 0.9815 | 0.9752 |
| STARE | 0.8510 | 0.9895 | 0.8661 | 0.9812 | 0.9775 |
| HRF | 0.8157 | 0.9874 | 0.8362 | 0.9823 | 0.9711 |

[![十种方法在同一张 DRIVE 图像上的分割结果。每种预测均展示两处放大区域，CGDD-Net 位于右下角。](assets/qualitative_drive.png)](assets/qualitative_drive.pdf)

**DRIVE 单图示例。** 绿色表示正确检出的血管像素，红色表示漏检，黄色表示误检。图中的分数仅对应这张图像。两处放大区域便于观察各方法在血管分叉附近的差异。

在累积消融实验中，将细节图的直接输入从 D3 扩展到 D3、D2、D1 后，DRIVE、CHASE_DB1、STARE 和 HRF 的 F1 分别提高 **0.43、1.11、0.61 和 0.51 个百分点**。在十二个仅用源域训练的迁移方向上，与使用目标域训练相比，F1 下降了 **1.85 至 14.29 个百分点**。[消融结果](results/paper_ablation.csv) · [跨域迁移矩阵](assets/transfer_f1.png) · [各方法对比](results/paper_comparisons.csv)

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
