# Source and Attribution Notice

## Upstream work

This PyTorch reconstruction is derived from the LapStyle implementation in:

- PaddlePaddle/PaddleGAN
- Commit: `7d4c61f893fe7a094ff852e2b5a7353edbf24585`
- License: Apache-2.0

The upstream implementation and its associated documentation remain the work
of the PaddlePaddle Authors and the original LapStyle authors.

## PyTorch reconstruction

The PyTorch network reconstruction, training code, inference entry point,
weight-conversion utilities, documentation, and native PyTorch `circuit`
training artifacts in this repository were developed as part of a graduation
project by Jiaxi Zhong.

The converted `starrynew` and `stars` weights preserve the learned numerical
parameters from the PaddlePaddle sources. The `circuit` model was trained
natively with this repository.

## Citation

If you use this repository, cite the original LapStyle paper and acknowledge
this PyTorch implementation. See `CITATION.cff` and `README.md`.
