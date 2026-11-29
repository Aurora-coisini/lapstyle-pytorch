# Stage 0 Report

Status: environment audited and Paddle baseline frozen.

## Runtime environments

| Purpose | Python | Framework | Notes |
|---|---:|---|---|
| Paddle baseline | 3.10.22 | PaddlePaddle 2.6.2 CUDA 11.8 | Reference Paddle environment |
| PyTorch reconstruction | 3.12.3 | PyTorch 2.8.0 CUDA 12.8 | Reference PyTorch environment |

Supporting package versions are recorded in `environment.txt`.

## Hardware

- GPU: NVIDIA GeForce RTX 4090, 24,564 MiB
- Driver: 595.71.05
- CPU: 16 logical cores
- Data disk: 50 GB total, approximately 25 GB available after setup

## Frozen files

`paddle_baseline.json` and `paddle_baseline.sha256` contain 39 files:

- Paddle pretrained weights.
- All three final `stars` stage weights and checkpoints.
- Eight inference groups, with `content.png`, `style.png`, and `stylized.png`.
- Training logs and completion metadata.
- The Paddle verification record.

All 39 hashes were rechecked with `sha256sum -c` and passed.

## Data reuse

The PyTorch project does not copy the COCO dataset or style images. Its
`data/content`, `data/style`, and `data/coco/train2017` paths are linked to the
canonical Paddle project data.
