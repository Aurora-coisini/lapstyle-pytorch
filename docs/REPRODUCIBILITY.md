# Reproducibility

## Reference Hardware

```text
GPU: NVIDIA GeForce RTX 4090, 24 GB
CPU: 16 logical cores
System disk: 30 GB
Data disk: 50 GB
```

## Reference Software

```text
PaddlePaddle environment:
  Python 3.10.22
  PaddlePaddle 2.6.2
  OpenCV 4.10.0

PyTorch environment:
  Python 3.12.3
  PyTorch 2.8.0+cu128
  torchvision 0.23.0+cu128
  OpenCV 4.10.0
```

## Weight Conversion

`starrynew` and `stars` each passed 86/86 tensor equality checks.

## Cross-Framework Inference

Eight comparisons were performed:

- 2 styles;
- 4 content images per style;
- same output dimensions;
- Gaussian SSIM >= 0.99994;
- MAE <= 0.0221 uint8 levels.

## Native PyTorch Training

```text
Draft128:   30,000 iterations
Revision256: 30,000 iterations
Revision512: 30,000 iterations

Elapsed time: 8,081 seconds
```

The final weight packages and selected training curves are included in the
release process. Full raw logs and internal stage reports are retained in the
private local archive and are intentionally excluded from the public repository.
