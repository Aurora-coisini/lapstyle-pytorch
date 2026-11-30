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

本仓库使用 PyTorch 重构 CVPR 2021 论文
**[Drafting and Revision: Laplacian Pyramid Network for Fast High-Quality
Artistic Style Transfer](https://openaccess.thecvf.com/content/CVPR2021/html/Lin_Drafting_and_Revision_Laplacian_Pyramid_Network_for_Fast_High-Quality_Artistic_CVPR_2021_paper.html)**。
参考实现来自
[PaddlePaddle/PaddleGAN](https://github.com/PaddlePaddle/PaddleGAN)。

## 结果展示

### 转换权重推理验证

`starrynew` 使用 PaddleGAN 官方权重，`stars` 使用 PaddlePaddle 训练得到的
权重。两者都先转换为 PyTorch，再执行推理验证。

| `starrynew` | `stars` |
|---|---|
| [![starrynew 结果](docs/assets/starrynew_results.png)](docs/assets/starrynew_results.png) | [![stars 结果](docs/assets/stars_results.png)](docs/assets/stars_results.png) |

### PyTorch 原生训练

`circuit` 由本仓库的 PyTorch 训练代码完成训练和推理：

| `circuit` |
|---|
| [![circuit 结果](docs/assets/circuit_results.png)](docs/assets/circuit_results.png) |

展示内容图来自 COCO `val2017`。

## 模型

| 风格 | PyTorch 权重 | 权重来源 |
|---|---|---|
| `starrynew` | `starrynew.pt` | PaddleGAN 官方权重转换 |
| `stars` | `stars.pt` | PaddlePaddle 训练权重转换 |
| `circuit` | `circuit-*.pt` | PyTorch 原生训练 |

所有权重从
[`v0.1.0` Release](https://github.com/Aurora-coisini/lapstyle-pytorch/releases/tag/v0.1.0)
下载。

## 环境依赖

所需依赖：`torch`、`torchvision`、`numpy`、`opencv-python-headless`、
`Pillow` 和 `PyYAML`。

```bash
python -m pip install -r requirements.txt
```

测试环境为 PyTorch `2.8.0+cu128`、torchvision `0.23.0+cu128` 和
RTX 4090。详细环境记录见
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md)。

## 下载权重

从 Release 下载 `lapstyle-pytorch-weights-v0.1.0.tar.gz`，在仓库根目录解压：

```bash
tar -xzf lapstyle-pytorch-weights-v0.1.0.tar.gz
cp -R lapstyle-pytorch-weights-v0.1.0/weights/. weights/
```

期望目录：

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

也可以运行示例脚本：

```bash
bash scripts/infer_circuit.sh
```

每个输出目录包含 `content.png`、`style.png` 和 `stylized.png`。

## 训练

将 COCO 数据放在 `data/coco/train2017/`，然后执行：

```bash
bash scripts/train_circuit.sh
```

| 阶段 | 分辨率 | 迭代次数 |
|---|---:|---:|
| Draft128 | 128 | 30,000 |
| Revision256 | 256 | 30,000 |
| Revision512 | 512 | 30,000 |

参考实验在单张 RTX 4090 上耗时 8,081 秒。详细说明见
[`docs/TRAINING.md`](docs/TRAINING.md)。

## Paddle 权重转换

```bash
PADDLE_ROOT=/path/to/LapStyle \
PADDLE_PYTHON=/path/to/paddle/python \
PYTHON=/path/to/torch/python \
bash scripts/convert_weights.sh
```

转换过程保持学习数值不变，只重映射参数名和 BatchNorm 缓冲区。详见
[`docs/WEIGHT_CONVERSION.md`](docs/WEIGHT_CONVERSION.md) 和
[`docs/PARAMETER_MAPPING.md`](docs/PARAMETER_MAPPING.md)。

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
├── scripts/            精简后的运行脚本
├── examples/           内容图、风格图和输出示例
├── docs/               使用和技术说明
├── validation/         简洁验证指标
├── weights/            权重说明和哈希记录
└── data/               COCO 数据说明
```

## 文档

- [安装](docs/INSTALLATION.md)
- [推理](docs/INFERENCE.md)
- [训练](docs/TRAINING.md)
- [权重转换](docs/WEIGHT_CONVERSION.md)
- [参数映射](docs/PARAMETER_MAPPING.md)
- [复现实验](docs/REPRODUCIBILITY.md)
- [模型卡](docs/MODEL_CARD.md)

## 引用与许可证

```bibtex
@inproceedings{lin2021drafting,
  title={Drafting and Revision: Laplacian Pyramid Network for Fast High-Quality Artistic Style Transfer},
  author={Lin, Tianwei and Ma, Zhuoqi and Li, Fu and He, Dongliang and Li, Xin and Ding, Errui and Wang, Nannan and Li, Jie and Gao, Xinbo},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2021}
}
```

本项目基于 PaddleGAN 的 LapStyle 实现，采用 Apache-2.0 许可。详见
[`LICENSE`](LICENSE)。
