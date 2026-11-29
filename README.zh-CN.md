# LapStyle-PyTorch

这是一个面向固定风格图像迁移的 LapStyle PyTorch 重构实现，网络结构和训练流程
对齐 PaddleGAN 中的 LapStyle 参考实现。

![circuit 结果](docs/assets/circuit_results.png)

## 主要特点

- 完整 PyTorch 网络：Encoder、DecoderNet、RevisionNet、AdaIN 和
  拉普拉斯金字塔。
- PaddlePaddle 到 PyTorch 的权重转换工具。
- `starrynew`、`stars` 转换后逐张量完全相等。
- 8 组 Paddle/PyTorch 推理对比，SSIM 均不低于 `0.99994`。
- `circuit` 风格在 PyTorch 中完成三阶段训练。
- 模型权重通过 GitHub Releases 分发，不进入 Git 历史。

## 快速开始

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

从 `v0.1.0` Release 下载权重后，按
[`weights/README.md`](weights/README.md) 放入对应目录。

```bash
python infer/infer.py \
  --content examples/content/000000000139.jpg \
  --style examples/style/circuit.jpg \
  --weights weights/trained/circuit/revision512/iter_30000_weight.pt \
  --vgg-weights weights/converted/vgg_normalised.pt \
  --output outputs/circuit/000000000139 \
  --device cuda
```

## 文档

- [安装](docs/INSTALLATION.md)
- [推理](docs/INFERENCE.md)
- [三阶段训练](docs/TRAINING.md)
- [权重转换](docs/WEIGHT_CONVERSION.md)
- [复现实验](docs/REPRODUCIBILITY.md)
- [模型卡](docs/MODEL_CARD.md)
- [验证结果](validation/README.md)

## 许可

本项目沿用上游 Apache-2.0 许可。来源和署名见 [NOTICE.md](NOTICE.md)。
