# LapStyle-PyTorch

<p align="center">
  <b>面向固定风格艺术图像迁移的 LapStyle PyTorch 重构实现。</b>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.8-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="License" src="https://img.shields.io/badge/License-Apache--2.0-2F855A">
</p>

<p align="center">
  <a href="README.md">English</a> |
  <a href="README.zh-CN.md">简体中文</a>
</p>

本仓库使用 PyTorch 复现 CVPR 2021 论文
**[Drafting and Revision: Laplacian Pyramid Network for Fast High-Quality
Artistic Style Transfer](https://openaccess.thecvf.com/content/CVPR2021/html/Lin_Drafting_and_Revision_Laplacian_Pyramid_Network_for_Fast_High-Quality_Artistic_CVPR_2021_paper.html)**。
实现参考自
[PaddlePaddle/PaddleGAN](https://github.com/PaddlePaddle/PaddleGAN)
中提交 `7d4c61f893fe7a094ff852e2b5a7353edbf24585` 对应的 LapStyle 代码。

<p align="center">
  <img src="docs/assets/circuit_results.png" alt="LapStyle circuit 结果" width="900">
</p>

LapStyle 是一个前馈式、固定风格模型。一张完整权重只对应一种风格，生成过程
按照拉普拉斯金字塔逐级进行：

```text
128 x 128 Draft -> 256 x 256 Revision -> 512 x 512 Revision
```

## 主要特点

- 使用 PyTorch 实现 Encoder、DecoderNet、RevisionNet、AdaIN、
  拉普拉斯金字塔和 PatchGAN 判别器。
- 提供 PaddlePaddle 到 PyTorch 的权重导出、参数映射、转换和校验工具。
- `starrynew` 与 `stars` 转换后均达到 **86/86 个张量完全相等**。
- 完成 8 组 Paddle/PyTorch 推理对比，最小 Gaussian SSIM 为
  **0.99994147**。
- `circuit` 在 PyTorch 中完成三阶段训练，每阶段 30,000 次迭代。
- 最终权重通过 GitHub Release 发布，不写入 Git 历史。

## 模型与权重

| 风格 | PyTorch 权重来源 | Release 文件 |
|---|---|---|
| `starrynew` | PaddleGAN 权重转换 | `starrynew.pt` |
| `stars` | Paddle 训练权重转换 | `stars.pt` |
| `circuit` | PyTorch 原生训练 | `circuit-*.pt` |

全部权重位于
[`v0.1.0` Release](https://github.com/Aurora-coisini/lapstyle-pytorch/releases/tag/v0.1.0)。

## 安装

```bash
git clone https://github.com/Aurora-coisini/lapstyle-pytorch.git
cd lapstyle-pytorch

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

已验证的 CUDA 环境使用 PyTorch `2.8.0+cu128`、torchvision
`0.23.0+cu128`、OpenCV `4.10.0`，测试显卡为 RTX 4090。详细安装方式见
[`docs/INSTALLATION.md`](docs/INSTALLATION.md)。

## 下载权重

从 Release 下载：

```text
lapstyle-pytorch-weights-v0.1.0.tar.gz
SHA256SUMS.release.txt
```

在仓库根目录解压：

```bash
tar -xzf lapstyle-pytorch-weights-v0.1.0.tar.gz
cp -R lapstyle-pytorch-weights-v0.1.0/weights/. weights/
```

期望目录结构：

```text
weights/
├── converted/
│   ├── vgg_normalised.pt
│   ├── starrynew.pt
│   └── stars.pt
└── trained/
    └── circuit/
        ├── draft128/iter_30000_weight.pt
        ├── revision256/iter_30000_weight.pt
        └── revision512/iter_30000_weight.pt
```

校验：

```bash
shasum -a 256 -c weights/SHA256SUMS
```

## 推理

```bash
python infer/infer.py \
  --content examples/content/000000000139.jpg \
  --style examples/style/circuit.jpg \
  --weights weights/trained/circuit/revision512/iter_30000_weight.pt \
  --vgg-weights weights/converted/vgg_normalised.pt \
  --output outputs/circuit/000000000139 \
  --device cuda
```

也可以运行全部示例：

```bash
bash scripts/infer_circuit.sh
```

每个输出目录包含：

```text
content.png
style.png
stylized.png
```

## 三阶段训练

将 COCO 数据放置为：

```text
data/coco/train2017/
```

COCO 数据集不随仓库分发，请从
<https://cocodataset.org/#download> 下载。

```bash
bash scripts/train_circuit.sh
```

训练阶段：

| 阶段 | 分辨率 | 迭代次数 |
|---|---:|---:|
| Draft128 | 128 | 30,000 |
| Revision256 | 256 | 30,000 |
| Revision512 | 512 | 30,000 |

参考实验在单张 RTX 4090 上耗时 8,081 秒。

## Paddle 权重转换

```bash
PADDLE_ROOT=/path/to/LapStyle \
PADDLE_PYTHON=/path/to/paddle/python \
PYTHON=/path/to/torch/python \
bash scripts/convert_weights.sh
```

转换过程不会改变学习到的数值，只重新映射参数名、BatchNorm 缓冲区和框架
元数据。详细说明见：

- [`docs/WEIGHT_CONVERSION.md`](docs/WEIGHT_CONVERSION.md)
- [`docs/PARAMETER_MAPPING.md`](docs/PARAMETER_MAPPING.md)

## 验证结果

| 检查项 | 结果 |
|---|---|
| 网络结构对齐 | 5/5 网络组通过 |
| 权重转换 | `starrynew`、`stars` 均为 86/86 张量相等 |
| 跨框架推理 | 8/8 组通过 |
| 最小 SSIM | `0.99994147` |
| 最大 MAE | `0.0221` 个 uint8 灰度级 |
| `circuit` 训练 | 3 × 30,000 次迭代 |
| `circuit` 输出检查 | 4/4 通过 |

机器可读指标位于 [`validation/`](validation/README.md)。

## 训练曲线

| Draft128 | Revision256 | Revision512 |
|---|---|---|
| [![Draft128](docs/assets/training/draft128.png)](docs/assets/training/draft128.png) | [![Revision256](docs/assets/training/revision256.png)](docs/assets/training/revision256.png) | [![Revision512](docs/assets/training/revision512.png)](docs/assets/training/revision512.png) |

## 目录结构

```text
lapstyle-pytorch/
├── network/            网络模块和金字塔操作
├── model/              训练模型、损失组合和单步训练
├── train/              数据集、训练循环和配置
├── infer/              独立推理入口
├── weight_convert/     Paddle -> PyTorch 权重转换
├── scripts/            推理、训练、转换脚本
├── examples/           示例内容图、风格图和输出
├── docs/               架构和使用文档
├── validation/         验证指标和证据
├── weights/            权重说明和 SHA-256
└── data/               COCO 数据说明
```

## 详细文档

- [网络架构](docs/ARCHITECTURE.md)
- [安装](docs/INSTALLATION.md)
- [推理](docs/INFERENCE.md)
- [训练](docs/TRAINING.md)
- [权重转换](docs/WEIGHT_CONVERSION.md)
- [参数映射](docs/PARAMETER_MAPPING.md)
- [复现实验](docs/REPRODUCIBILITY.md)
- [模型卡](docs/MODEL_CARD.md)

## 限制与后续工作

- 当前模型遵循固定风格设计，一种权重只对应一种风格。
- `v0.1.0` 聚焦原始 128 -> 256 -> 512 金字塔流程。
- 原生 768 Revision 扩展和 CNN/Transformer 架构研究属于后续工作，
  不包含在 `v0.1.0` 权重中。
- PaddlePaddle 与 PyTorch 输出高度接近，但受底层算子和浮点顺序影响，
  不保证逐像素完全一致。
- 当前仓库未提供 Docker 环境和 COCO 自动下载脚本。

## 引用与来源

如果使用本仓库，请引用：

```bibtex
@inproceedings{lin2021drafting,
  title={Drafting and Revision: Laplacian Pyramid Network for Fast High-Quality Artistic Style Transfer},
  author={Lin, Tianwei and Ma, Zhuoqi and Li, Fu and He, Dongliang and Li, Xin and Ding, Errui and Wang, Nannan and Li, Jie and Gao, Xinbo},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2021}
}
```

原始实现来自
[PaddlePaddle/PaddleGAN](https://github.com/PaddlePaddle/PaddleGAN)，
采用 Apache-2.0 许可。转换后的 `starrynew`、`stars` 保留 Paddle 源权重
的学习数值；`circuit` 模型由本仓库的 PyTorch 训练代码生成。

## 许可证

Apache License 2.0，详见 [`LICENSE`](LICENSE)。
