# Stage 1 Report

Status: PyTorch network structure and parameter-shape alignment passed.

## Source metadata

The checker read the real PaddlePaddle checkpoint:

```text
weights/pretrained/lapstyle_starrynew.pdparams
```

It exported 86 tensors across all five network groups.

## State-dict alignment

| Network | Paddle tensors | PyTorch tensors | Missing | Extra | Shape mismatch | Result |
|---|---:|---:|---:|---:|---:|---|
| `net_enc` | 28 | 28 | 0 | 0 | 0 | PASS |
| `net_dec` | 20 | 20 | 0 | 0 | 0 | PASS |
| `net_rev` | 12 | 12 | 0 | 0 | 0 | PASS |
| `net_rev_2` | 12 | 12 | 0 | 0 | 0 | PASS |
| `netD` | 14 | 14 | 0 | 0 | 0 | PASS |

BatchNorm conversion rules are explicit:

```text
Paddle ._mean      -> PyTorch .running_mean
Paddle ._variance  -> PyTorch .running_var
PyTorch .num_batches_tracked is framework-only and is not present in Paddle.
```

## Forward-shape checks

Executed on an NVIDIA RTX 4090:

```text
Encoder input:                 [1, 3, 128, 128]
Draft output:                  [1, 3, 128, 128]
Revision input:                [1, 6, 256, 256]
Revision residual output:      [1, 3, 256, 256]
Discriminator input:           [1, 3, 256, 256]
Discriminator output:          [1, 1, 256, 256]
```

All expected forward shapes passed.

## Scope boundary

Stage 1 verifies names, shapes, and forward dimensions. It does not yet verify
numerical parameter values or image-level output parity. Those checks require
the Stage 2 converter.
