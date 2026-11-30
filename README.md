# LapStyle-PyTorch

<p align="center">
  <b>PyTorch reconstruction of LapStyle for fixed-style artistic image transfer.</b>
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

This repository is a PyTorch reconstruction of
**[Drafting and Revision: Laplacian Pyramid Network for Fast High-Quality
Artistic Style Transfer](https://openaccess.thecvf.com/content/CVPR2021/html/Lin_Drafting_and_Revision_Laplacian_Pyramid_Network_for_Fast_High-Quality_Artistic_CVPR_2021_paper.html)**.
The reference implementation is
[PaddlePaddle/PaddleGAN](https://github.com/PaddlePaddle/PaddleGAN).

## Results

### Converted-weight inference

`starrynew` uses the official PaddleGAN weights. `stars` uses the weights
trained with PaddlePaddle. Both are converted to PyTorch and then used for
inference.

| `starrynew` | `stars` |
|---|---|
| [![starrynew results](docs/assets/starrynew_results.png)](docs/assets/starrynew_results.png) | [![stars results](docs/assets/stars_results.png)](docs/assets/stars_results.png) |

### Native PyTorch training

`circuit` was trained and inferred entirely with this PyTorch implementation.

| `circuit` |
|---|
| [![circuit results](docs/assets/circuit_results.png)](docs/assets/circuit_results.png) |

All result groups use content images from COCO `val2017`.

## Models

| Style | PyTorch weights | Source |
|---|---|---|
| `starrynew` | `starrynew.pt` | Official PaddleGAN weights |
| `stars` | `stars.pt` | Weights trained with PaddlePaddle |
| `circuit` | `circuit-*.pt` | Native PyTorch training |

Download all files from the
[`v0.1.0` release](https://github.com/Aurora-coisini/lapstyle-pytorch/releases/tag/v0.1.0).

## Installation

Required packages: `torch`, `torchvision`, `numpy`, `opencv-python-headless`,
`Pillow`, and `PyYAML`.

```bash
python -m pip install -r requirements.txt
```

Tested with PyTorch `2.8.0+cu128`, torchvision `0.23.0+cu128`, and an
RTX 4090. Detailed environment notes are in
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

## Download Weights

Download `lapstyle-pytorch-weights-v0.1.0.tar.gz` from the release and extract
it at the repository root:

```bash
tar -xzf lapstyle-pytorch-weights-v0.1.0.tar.gz
cp -R lapstyle-pytorch-weights-v0.1.0/weights/. weights/
```

Expected layout:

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

## Inference

```bash
python infer/infer.py \
  --content examples/content/000000000139.jpg \
  --style examples/style/circuit.jpg \
  --weights weights/trained/circuit/revision512/iter_30000_weight.pt \
  --vgg-weights weights/converted/vgg_normalised.pt \
  --output outputs/circuit/000000000139 \
  --device cuda
```

Or run all bundled circuit examples:

```bash
bash scripts/infer_circuit.sh
```

Each output directory contains:

```text
content.png
style.png
stylized.png
```

## Training

Place COCO `train2017` under `data/coco/train2017/`, then run:

```bash
bash scripts/train_circuit.sh
```

The three stages are:

| Stage | Resolution | Iterations |
|---|---:|---:|
| Draft128 | 128 | 30,000 |
| Revision256 | 256 | 30,000 |
| Revision512 | 512 | 30,000 |

The reference run took 8,081 seconds on one RTX 4090. See
[`docs/TRAINING.md`](docs/TRAINING.md) for details.

## Paddle-to-PyTorch Conversion

```bash
PADDLE_ROOT=/path/to/LapStyle \
PADDLE_PYTHON=/path/to/paddle/python \
PYTHON=/path/to/torch/python \
bash scripts/convert_weights.sh
```

The converter preserves numerical values while remapping parameter names and
BatchNorm buffers. See
[`docs/WEIGHT_CONVERSION.md`](docs/WEIGHT_CONVERSION.md) and
[`docs/PARAMETER_MAPPING.md`](docs/PARAMETER_MAPPING.md).

## Training Curves

| Draft128 | Revision256 | Revision512 |
|---|---|---|
| [![Draft128](docs/assets/training/draft128.png)](docs/assets/training/draft128.png) | [![Revision256](docs/assets/training/revision256.png)](docs/assets/training/revision256.png) | [![Revision512](docs/assets/training/revision512.png)](docs/assets/training/revision512.png) |

## Repository Layout

```text
lapstyle-pytorch/
├── network/            Network modules and pyramid operations
├── model/              Training model composition and losses
├── train/              Dataset, training loop, and configs
├── infer/              Standalone inference
├── weight_convert/     Paddle -> PyTorch conversion
├── scripts/            Minimal runnable scripts
├── examples/           Content, styles, and generated examples
├── docs/               Usage and technical notes
├── validation/         Compact validation metrics
├── weights/            Weight download instructions and hashes
└── data/               COCO data instructions
```

## Documentation

- [Installation](docs/INSTALLATION.md)
- [Inference](docs/INFERENCE.md)
- [Training](docs/TRAINING.md)
- [Weight conversion](docs/WEIGHT_CONVERSION.md)
- [Parameter mapping](docs/PARAMETER_MAPPING.md)
- [Reproducibility](docs/REPRODUCIBILITY.md)
- [Model card](docs/MODEL_CARD.md)
- [Architecture notes](docs/ARCHITECTURE.md)

## Citation and License

```bibtex
@inproceedings{lin2021drafting,
  title={Drafting and Revision: Laplacian Pyramid Network for Fast High-Quality Artistic Style Transfer},
  author={Lin, Tianwei and Ma, Zhuoqi and Li, Fu and He, Dongliang and Li, Xin and Ding, Errui and Wang, Nannan and Li, Jie and Gao, Xinbo},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2021}
}
```

This project is derived from PaddleGAN and is released under Apache-2.0.
See [`LICENSE`](LICENSE).
