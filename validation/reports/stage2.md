# Stage 2 Report

Status: weight conversion and cross-framework inference comparison passed.

## Converted weights

| Weight | Source | PyTorch output | Source SHA-256 | PyTorch SHA-256 |
|---|---|---|---|---|
| VGG normalised | `vgg_normalised.pdparams` | `vgg_normalised.pt` | `0d37b571...440298` | `8fcdca21...303` |
| `starrynew` | `lapstyle_starrynew.pdparams` | `starrynew.pt` | `a45922d2...ebd75` | `3cbbab32...a897` |
| `stars` | `revision512/iter_30000_weight.pdparams` | `stars.pt` | `57b5cd25...3fe7a` | `fbfa04b2...9de6` |

For `starrynew` and `stars`, all 86 source tensors were copied into the target
state dictionaries with exact numerical equality.

The VGG source contains 34 tensors, while the official Paddle Encoder exposes
28 used tensors. Six trailing VGG tensors (`45.*`, `48.*`, `51.*`) are not part
of the Paddle LapStyle Encoder state and are explicitly listed in
`conversion/vgg_normalised_conversion.json`; they were not silently dropped.

## Inference comparison

The PyTorch outputs use the official preprocessing and 128 -> 256 -> 512
inference order. All output dimensions match.

| Style/content | MAE (uint8 levels) | PSNR (dB) | Gaussian SSIM | Max difference | Result |
|---|---:|---:|---:|---:|---|
| `starrynew/000000000139` | 0.0221 | 64.681 | 0.99994147 | 1 | PASS |
| `starrynew/000000000285` | 0.0131 | 66.967 | 0.99996787 | 2 | PASS |
| `starrynew/000000000632` | 0.0159 | 66.116 | 0.99996281 | 2 | PASS |
| `starrynew/000000000724` | 0.0156 | 66.198 | 0.99996167 | 1 | PASS |
| `stars/000000000139` | 0.0069 | 69.763 | 0.99994344 | 1 | PASS |
| `stars/000000000285` | 0.0048 | 71.315 | 0.99996436 | 2 | PASS |
| `stars/000000000632` | 0.0055 | 70.753 | 0.99995822 | 1 | PASS |
| `stars/000000000724` | 0.0059 | 70.439 | 0.99995875 | 1 | PASS |

All `content.png` and `style.png` files are byte-identical to the Paddle
reference outputs. Final stylized images differ only at the level expected
from PyTorch/Paddle floating-point and convolution kernels.

Acceptance thresholds:

```text
same output dimensions: PASS for all images
Gaussian SSIM >= 0.999:  PASS for all images
MAE <= 1 uint8 level:    PASS for all images
```

The machine-readable report is
`verification/stage2_weight_conversion/inference_comparison.json`.
