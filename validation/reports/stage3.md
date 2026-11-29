# Stage 3 Report

Status: training implementation, fixed-input parity, smoke training, weight
loading, and checkpoint resume all passed.

## Fixed-input parity

The same deterministic tensors and the same source weights were passed to the
Paddle and PyTorch implementations. Each stage performed one real optimizer
update before gradients were collected.

| Stage | Max non-GAN loss error | Max GAN loss error | Max feature relative L2 | Generator gradient relative L2 | Generator gradient cosine | Result |
|---|---:|---:|---:|---:|---:|---|
| Draft128 | `9.739e-4` | n/a | `3.745e-4` | `3.082e-3` | `0.99999525` | PASS |
| Revision256 | `2.316e-4` | `2.247e-4` | `3.870e-4` | `2.186e-3` | `0.99999762` | PASS |
| Revision512 | `1.928e-4` | `1.016e-3` | `4.002e-4` | `4.007e-3` | `0.99999229` | PASS |

Revision discriminator gradients also passed:

```text
Revision256: relative L2 = 3.805e-5, cosine = 1.00000000
Revision512: relative L2 = 6.172e-4, cosine = 0.99999985
```

The larger GAN loss tolerance (`5e-3`) is limited to BCE/GAN loss terms. GAN
logits are near zero, so small convolution differences are amplified by the
logarithmic BCE calculation. Non-GAN losses, features, total losses, and
gradient directions use stricter thresholds.

## Smoke training

All three stages completed two optimizer iterations with batch size 1:

```text
Draft128:    loss 77.3170 -> 59.5325
Revision256: loss 20.7191 -> 19.6413
Revision512: loss 12.2479 -> 14.2895
```

The two-step losses are only a pipeline check; they are not convergence
evidence. Each stage saved:

```text
iter_2_weight.pt
iter_2_checkpoint.pt
```

## Save and recovery checks

- The Revision512 smoke weight was loaded by `infer/infer.py` and generated a
  valid three-file inference result.
- The Draft checkpoint resumed at iteration 2 and completed iteration 3.
- Optimizer and scheduler states loaded successfully.

## Scope boundary

No full circuit training was started. The next compute-heavy step is Stage 4:
train Draft128, Revision256, and Revision512 for 30,000 iterations each using
the PyTorch implementation.
