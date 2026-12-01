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
Python 3.12.3
PyTorch 2.8.0+cu128
torchvision 0.23.0+cu128
PaddlePaddle 3.3.1 GPU
NumPy 2.3.2
OpenCV 4.10.0
```

## Weight Conversion

Single-environment conversion passed with PaddlePaddle and PyTorch in one
Python environment. VGG, `starrynew`, and `stars` all passed exact tensor
checks, and the regenerated PyTorch tensors matched the existing released
weights.

## Cross-Framework Inference

Eight comparisons passed with identical output dimensions. Minimum Gaussian
SSIM was `0.99994`; maximum MAE was `0.0221` uint8 levels.

## Native PyTorch Training

```text
Draft128:   30,000 iterations
Revision256: 30,000 iterations
Revision512: 30,000 iterations

Elapsed time: 8,081 seconds
```
