# Model Card: LapStyle-PyTorch v0.1.0

## Overview

LapStyle-PyTorch is a fixed-style feed-forward artistic style-transfer model
implementing the Laplacian Pyramid Network design from the LapStyle paper.

## Released Styles

| Style | Weight source |
|---|---|
| `starrynew` | Official PaddleGAN weights converted to PyTorch |
| `stars` | Paddle-trained weights converted to PyTorch |
| `circuit` | Trained natively with this PyTorch implementation |

## Training Data

The native `circuit` training run used COCO `train2017`, containing 118,287
content images, with a single fixed `circuit` style image.

COCO images are not distributed with this repository.

## Intended Use

- Research reproduction of LapStyle.
- Artistic image stylization with fixed styles.
- Cross-framework weight conversion experiments.
- Educational study of Laplacian pyramid style transfer.

## Out-of-Scope Use

- Face manipulation without consent.
- Forgery, deception, or misrepresentation.
- Production photo editing without human review.
- Arbitrary-style transfer without retraining.

## Evaluation

- Paddle/PyTorch conversion: 86/86 exact tensors.
- Cross-framework inference: 8/8 comparisons passed.
- Minimum SSIM: `0.99994147`.
- Maximum MAE: `0.0221` uint8 levels.
- Native `circuit` training: 3 x 30,000 iterations.

## Limitations

- One weight package represents one fixed style.
- High-frequency textures can look synthetic on some content.
- The reference experiment used 512 x 512 processing.
- Results can vary with GPU kernels and PyTorch versions.
- No broad user study or production benchmark is claimed.

## Environmental Impact

The reference `circuit` run used one RTX 4090 for approximately 2 hours
15 minutes. Actual energy use depends on hardware and power settings.
