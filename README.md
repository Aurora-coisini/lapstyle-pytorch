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

This repository reconstructs the LapStyle model from the CVPR 2021 paper
**[Drafting and Revision: Laplacian Pyramid Network for Fast High-Quality
Artistic Style Transfer](https://openaccess.thecvf.com/content/CVPR2021/html/Lin_Drafting_and_Revision_Laplacian_Pyramid_Network_for_Fast_High-Quality_Artistic_CVPR_2021_paper.html)**
using PyTorch. It is derived from the LapStyle implementation in
[PaddlePaddle/PaddleGAN](https://github.com/PaddlePaddle/PaddleGAN) at commit
`7d4c61f893fe7a094ff852e2b5a7353edbf24585`.

<p align="center">
  <img src="docs/assets/circuit_results.png" alt="LapStyle circuit results" width="900">
</p>

LapStyle is a feed-forward, fixed-style model. The generator works
progressively:

```text
128 x 128 Draft -> 256 x 256 Revision -> 512 x 512 Revision
```

## Highlights

- Encoder, DecoderNet, RevisionNet, AdaIN, Laplacian pyramid, and PatchGAN
  discriminator implemented in PyTorch.
- PaddlePaddle-to-PyTorch weight conversion tools.
- `starrynew` and `stars`: **86/86 tensors exactly equal** after conversion.
- Eight Paddle/PyTorch inference comparisons with **Gaussian SSIM >= 0.99994**.
- `circuit` trained natively in PyTorch for **3 x 30,000 iterations**.
- Final model weights distributed through GitHub Releases.

## Models

| Style | PyTorch source | Release |
|---|---|---|
| `starrynew` | Converted PaddleGAN model | `starrynew.pt` |
| `stars` | Converted Paddle-trained model | `stars.pt` |
| `circuit` | Native PyTorch training | `circuit-*.pt` |

All required weight files are in the
[`v0.1.0` release](https://github.com/Aurora-coisini/lapstyle-pytorch/releases/tag/v0.1.0).

## Installation

```bash
git clone https://github.com/Aurora-coisini/lapstyle-pytorch.git
cd lapstyle-pytorch

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The tested CUDA environment used PyTorch `2.8.0+cu128`, torchvision
`0.23.0+cu128`, OpenCV `4.10.0`, and an RTX 4090. See
[`docs/INSTALLATION.md`](docs/INSTALLATION.md) and
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for details.

## Download Weights

Download `lapstyle-pytorch-weights-v0.1.0.tar.gz` from the release page, then
extract it at the repository root:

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

Verify:

```bash
shasum -a 256 -c weights/SHA256SUMS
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

Or run all bundled examples:

```bash
bash scripts/infer_circuit.sh
```

The output directory contains `content.png`, `style.png`, and `stylized.png`.

## Training

Place COCO `train2017` under:

```text
data/coco/train2017/
```

COCO is not redistributed. Download it from
<https://cocodataset.org/#download>.

```bash
bash scripts/train_circuit.sh
```

The script trains Draft128, Revision256, and Revision512 for 30,000 iterations
each. The reference run took 8,081 seconds on one RTX 4090.

## Paddle-to-PyTorch Conversion

```bash
PADDLE_ROOT=/path/to/LapStyle \
PADDLE_PYTHON=/path/to/paddle/python \
PYTHON=/path/to/torch/python \
bash scripts/convert_weights.sh
```

The converter keeps numerical values unchanged while remapping parameter names
and BatchNorm buffers. Detailed rules are in
[`docs/WEIGHT_CONVERSION.md`](docs/WEIGHT_CONVERSION.md) and
[`docs/PARAMETER_MAPPING.md`](docs/PARAMETER_MAPPING.md).

## Validation

| Check | Result |
|---|---|
| Network groups | 5/5 aligned |
| Converted tensors | 86/86 exact for `starrynew` and `stars` |
| Cross-framework comparisons | 8/8 passed |
| Minimum SSIM | `0.99994147` |
| Maximum MAE | `0.0221` uint8 levels |
| `circuit` training | 3 x 30,000 iterations |
| `circuit` outputs | 4/4 passed validation |

Machine-readable metrics are in [`validation/`](validation/README.md).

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
├── scripts/            Inference, training, conversion helpers
├── examples/           Sample content, styles, and outputs
├── docs/               Architecture and usage documentation
├── validation/         Curated metrics and validation evidence
├── weights/            Download instructions and SHA-256
└── data/               COCO data instructions
```

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Installation](docs/INSTALLATION.md)
- [Inference](docs/INFERENCE.md)
- [Training](docs/TRAINING.md)
- [Weight conversion](docs/WEIGHT_CONVERSION.md)
- [Parameter mapping](docs/PARAMETER_MAPPING.md)
- [Reproducibility](docs/REPRODUCIBILITY.md)
- [Model card](docs/MODEL_CARD.md)

## Limitations and Future Work

- This is a fixed-style-per-model implementation.
- The public `v0.1.0` release focuses on the original 128 -> 256 -> 512
  Laplacian pyramid pipeline.
- A native 768 Revision extension and CNN/Transformer architecture studies are
  future work and are not part of the `v0.1.0` weights.
- PaddlePaddle and PyTorch results are numerically close, but not guaranteed to
  be bitwise identical because of framework kernels and floating-point order.
- Docker or automatic COCO download scripts are not included.

## Citation and Attribution

If you use this repository, please cite:

```bibtex
@inproceedings{lin2021drafting,
  title={Drafting and Revision: Laplacian Pyramid Network for Fast High-Quality Artistic Style Transfer},
  author={Lin, Tianwei and Ma, Zhuoqi and Li, Fu and He, Dongliang and Li, Xin and Ding, Errui and Wang, Nannan and Li, Jie and Gao, Xinbo},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2021}
}
```

The original implementation is from
[PaddlePaddle/PaddleGAN](https://github.com/PaddlePaddle/PaddleGAN) and is
licensed under Apache-2.0. The converted `starrynew`/`stars` weights retain the
learned values from their PaddlePaddle sources; the `circuit` model was trained
natively with this PyTorch implementation.

## License

Apache License 2.0. See [`LICENSE`](LICENSE).
